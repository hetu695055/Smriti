"""Train SMRITI dual-head (binary + multi-class) video anomaly classifier."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from smriti.data.dataset import UcfClipDataset
from smriti.models.video_classifier import DualHeadVideoClassifier
from smriti.utils import REPO_ROOT, Taxonomy, load_yaml, set_seed


def _subsample_manifest(csv_path: Path, max_per_class: int | None, out_csv: Path, seed: int) -> Path:
    if not max_per_class:
        return csv_path
    df = pd.read_csv(csv_path)
    parts = [g.sample(n=min(len(g), max_per_class), random_state=seed) for _, g in df.groupby("class_id")]
    sub = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_csv, index=False)
    return out_csv


def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    all_bin_y, all_bin_p = [], []
    all_cls_y, all_cls_p = [], []

    with torch.no_grad():
        for batch in loader:
            x = batch["pixel_values"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out = model(x)
            bp = torch.sigmoid(out["binary_logit"]).detach().cpu().numpy()
            cp = out["class_logits"].argmax(dim=-1).detach().cpu().numpy()
            all_bin_p.extend(bp.tolist())
            all_bin_y.extend(batch["binary_label"].numpy().tolist())
            all_cls_p.extend(cp.tolist())
            all_cls_y.extend(batch["class_label"].numpy().tolist())

    bin_y = np.array(all_bin_y, dtype=int)
    bin_p = np.array(all_bin_p, dtype=np.float32)
    bin_pred = (bin_p >= 0.5).astype(int)
    cls_y = np.array(all_cls_y, dtype=int)
    cls_pred = np.array(all_cls_p, dtype=int)

    auc = float(roc_auc_score(bin_y, bin_p)) if len(np.unique(bin_y)) > 1 else 0.5
    return {
        "binary_acc": round(float(accuracy_score(bin_y, bin_pred)), 4),
        "binary_f1": round(float(f1_score(bin_y, bin_pred, zero_division=0)), 4),
        "binary_auc": round(auc, 4),
        "multiclass_acc": round(float(accuracy_score(cls_y, cls_pred)), 4),
        "multiclass_macro_f1": round(float(f1_score(cls_y, cls_pred, average="macro", zero_division=0)), 4),
    }


def train_video_model(
    config_path: str | Path = "configs/train_video.yaml",
    backbone_override: str | None = None,
    epochs_override: int | None = None,
    max_train_per_class: int | None = None,
    max_val_per_class: int | None = None,
    output_dir_override: str | Path | None = None,
    train_csv_override: str | Path | None = None,
    resume_weights: str | Path | None = None,
) -> dict[str, Any]:
    cfg = load_yaml(config_path)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    dcfg = cfg["data"]
    mcfg = cfg["model"]
    tcfg = cfg["training"]
    acfg = cfg.get("augmentation", {})

    backbone = backbone_override or mcfg["backbone"]
    epochs = int(epochs_override or tcfg["epochs"])
    max_tr = max_train_per_class if max_train_per_class is not None else tcfg.get("max_train_clips_per_class")
    max_va = max_val_per_class if max_val_per_class is not None else tcfg.get("max_val_clips_per_class")

    out_dir = Path(output_dir_override or tcfg["output_dir"])
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    splits_dir = REPO_ROOT / dcfg["splits_dir"]
    base_train_csv = Path(train_csv_override) if train_csv_override else (splits_dir / "train_clips.csv")
    if not base_train_csv.is_absolute():
        base_train_csv = REPO_ROOT / base_train_csv
    train_csv = _subsample_manifest(base_train_csv, max_tr, out_dir / "train_sub.csv", seed)
    val_csv = _subsample_manifest(splits_dir / "val_clips.csv", max_va, out_dir / "val_sub.csv", seed)

    taxonomy = Taxonomy("configs/labels.yaml")
    num_classes = taxonomy.num_classes

    train_ds = UcfClipDataset(
        train_csv,
        image_size=int(dcfg["image_size"]),
        num_frames=int(dcfg["num_frames"]),
        augment=True,
        aug_cfg=acfg,
    )
    val_ds = UcfClipDataset(
        val_csv,
        image_size=int(dcfg["image_size"]),
        num_frames=int(dcfg["num_frames"]),
        augment=False,
    )

    # Balanced binary + smoothed multi-class sampling:
    # 50% normal clips, 50% abnormal clips (stratified across crime classes via count^-0.75)
    is_abn = train_ds.df["is_abnormal"].values
    cls_ids = train_ds.df["class_id"].values
    n_norm = max(1, int((is_abn == 0).sum()))
    abn_counts = train_ds.df[train_ds.df["is_abnormal"] == 1]["class_id"].value_counts().to_dict()
    abn_raw_w = {cid: 1.0 / (max(1, cnt) ** 0.75) for cid, cnt in abn_counts.items()}
    abn_total_w = sum(abn_raw_w[int(cid)] for cid, ab in zip(cls_ids, is_abn) if ab == 1) or 1.0

    sample_weights = []
    for cid, ab in zip(cls_ids, is_abn):
        if ab == 0:
            sample_weights.append(0.5 / n_norm)
        else:
            sample_weights.append(0.5 * (abn_raw_w[int(cid)] / abn_total_w))

    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    batch_size = int(tcfg["batch_size"])
    num_workers = int(tcfg.get("num_workers", 2))
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {backbone} on {device} (train clips={len(train_ds)}, val clips={len(val_ds)})")

    try:
        model = DualHeadVideoClassifier(
            backbone_name=backbone,
            pretrained_id=mcfg.get("pretrained_id", "MCG-NJU/videomae-base-finetuned-kinetics"),
            num_classes=num_classes,
            dropout=float(mcfg.get("dropout", 0.3)),
            gradient_checkpointing=bool(mcfg.get("gradient_checkpointing", True)),
            pretrained=True,
        )
    except Exception as exc:
        fb = mcfg.get("fallback_backbone", "r3d_18")
        print(f"Failed to load {backbone} ({exc}); falling back to {fb}")
        backbone = fb
        model = DualHeadVideoClassifier(
            backbone_name=backbone,
            num_classes=num_classes,
            dropout=float(mcfg.get("dropout", 0.3)),
            pretrained=True,
        )

    model.to(device)
    if resume_weights and Path(resume_weights).exists():
        ckpt = torch.load(resume_weights, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        print(f"Resumed weights from {resume_weights}")
    param_groups = model.parameter_groups(float(tcfg["lr_backbone"]), float(tcfg["lr_head"]))
    optimizer = torch.optim.AdamW(param_groups, weight_decay=float(tcfg.get("weight_decay", 0.05)))

    grad_accum = max(1, int(tcfg.get("grad_accum_steps", 1)))
    total_steps = max(1, (len(train_loader) // grad_accum) * epochs)
    warmup_steps = int(total_steps * float(tcfg.get("warmup_ratio", 0.1)))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(tcfg.get("fp16", True)) and device.type == "cuda")

    bce_loss = nn.BCEWithLogitsLoss()
    ce_loss = nn.CrossEntropyLoss(label_smoothing=float(tcfg.get("label_smoothing", 0.1)))
    bin_w = float(tcfg.get("binary_loss_weight", 1.0))
    cls_w = float(tcfg.get("multiclass_loss_weight", 1.0))
    patience = int(tcfg.get("early_stopping_patience", 4))

    history: list[dict[str, Any]] = []
    best_score = -1.0
    no_improve = 0
    best_metrics: dict[str, Any] = {}

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader, start=1):
            x = batch["pixel_values"].to(device, non_blocking=True)
            y_bin = batch["binary_label"].to(device, non_blocking=True)
            y_cls = batch["class_label"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                out = model(x)
                loss_b = bce_loss(out["binary_logit"], y_bin)
                loss_c = ce_loss(out["class_logits"], y_cls)
                loss = (bin_w * loss_b + cls_w * loss_c) / grad_accum

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * grad_accum

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        val_metrics = _evaluate_loader(model, val_loader, device)
        elapsed = round(time.perf_counter() - t0, 1)
        row = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, len(train_loader)), 4),
            "elapsed_sec": elapsed,
            **val_metrics,
        }
        history.append(row)
        print(f"Epoch {epoch}/{epochs}: {row}", flush=True)

        # Composite score balancing binary ROC-AUC/F1 and multiclass macro-F1
        score = 0.6 * val_metrics["binary_auc"] + 0.4 * val_metrics["multiclass_macro_f1"]
        ckpt_payload = {
            "epoch": epoch,
            "backbone": backbone,
            "model_config": {
                "backbone": backbone,
                "pretrained_id": mcfg.get("pretrained_id", ""),
                "num_classes": num_classes,
                "dropout": float(mcfg.get("dropout", 0.3)),
            },
            "model_state_dict": model.state_dict(),
            "val_metrics": val_metrics,
            "seed": seed,
        }
        torch.save(ckpt_payload, out_dir / "last.pt")

        if score > best_score:
            best_score = score
            best_metrics = row
            no_improve = 0
            torch.save(ckpt_payload, out_dir / "best.pt")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    (out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {"backbone": backbone, "best_val": best_metrics, "history": history, "checkpoint": str(out_dir / "best.pt")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/train_video.yaml"))
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-train-per-class", type=int, default=None)
    parser.add_argument("--max-val-per-class", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--train-csv", type=Path, default=None)
    parser.add_argument("--resume-weights", type=Path, default=None)
    args = parser.parse_args()
    train_video_model(
        config_path=args.config,
        backbone_override=args.backbone,
        epochs_override=args.epochs,
        max_train_per_class=args.max_train_per_class,
        max_val_per_class=args.max_val_per_class,
        output_dir_override=args.output_dir,
        train_csv_override=args.train_csv,
        resume_weights=args.resume_weights,
    )


if __name__ == "__main__":
    main()
