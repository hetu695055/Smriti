"""Evaluate trained video classifier on held-out val/test splits with honest metrics & plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from smriti.data.dataset import UcfClipDataset
from smriti.models.video_classifier import DualHeadVideoClassifier
from smriti.utils import REPO_ROOT, Taxonomy, load_yaml


def calibrate_threshold_on_val(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select binary threshold maximizing F1 on validation split (never called on test)."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.30, 0.85, 23):
        f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return round(best_t, 3)


@torch.no_grad()
def predict_split(model: DualHeadVideoClassifier, manifest_csv: Path, device: torch.device, batch_size: int = 8) -> dict[str, Any]:
    ds = UcfClipDataset(manifest_csv, image_size=224, num_frames=16, augment=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    model.eval()

    bin_probs, bin_labels, cls_probs, cls_labels, video_ids = [], [], [], [], []
    for batch in loader:
        x = batch["pixel_values"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            out = model(x)
        bp = torch.sigmoid(out["binary_logit"]).detach().cpu().numpy()
        cp = torch.softmax(out["class_logits"], dim=-1).detach().cpu().numpy()
        bin_probs.extend(bp.tolist())
        cls_probs.extend(cp.tolist())
        bin_labels.extend(batch["binary_label"].numpy().tolist())
        cls_labels.extend(batch["class_label"].numpy().tolist())
        video_ids.extend(batch["video_id"])

    return {
        "bin_y": np.array(bin_labels, dtype=int),
        "bin_p": np.array(bin_probs, dtype=np.float32),
        "cls_y": np.array(cls_labels, dtype=int),
        "cls_p": np.array(cls_probs, dtype=np.float32),
        "video_ids": video_ids,
    }


def evaluate_checkpoint(
    checkpoint_path: str | Path = "checkpoints/video_classifier/best.pt",
    splits_dir: str | Path = "data/splits",
    output_dir: str | Path = "docs/eval_artifacts",
    clip_seconds: float = 4.0,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_p = Path(checkpoint_path)
    if not ckpt_p.is_absolute():
        ckpt_p = REPO_ROOT / ckpt_p
    model, ckpt_meta = DualHeadVideoClassifier.from_checkpoint(ckpt_p, map_location=device)
    model.to(device)

    sdir = Path(splits_dir)
    if not sdir.is_absolute():
        sdir = REPO_ROOT / sdir
    odir = Path(output_dir)
    if not odir.is_absolute():
        odir = REPO_ROOT / odir
    odir.mkdir(parents=True, exist_ok=True)

    taxonomy = Taxonomy("configs/labels.yaml")
    val_pred = predict_split(model, sdir / "val_clips.csv", device)
    thresh = calibrate_threshold_on_val(val_pred["bin_y"], val_pred["bin_p"])

    test_pred = predict_split(model, sdir / "test_clips.csv", device)
    bin_y = test_pred["bin_y"]
    bin_p = test_pred["bin_p"]
    bin_hat = (bin_p >= thresh).astype(int)

    # Normal footage false positives per hour (each normal clip ~ clip_seconds)
    normal_mask = bin_y == 0
    normal_clips = int(normal_mask.sum())
    normal_hours = max(1e-6, (normal_clips * clip_seconds) / 3600.0)
    fp_count = int(((bin_hat == 1) & normal_mask).sum())
    fp_per_hour = round(fp_count / normal_hours, 2)

    # Video-level binary aggregation (mean of top-k window scores per video)
    df_vid = pd.DataFrame({"video_id": test_pred["video_ids"], "y": bin_y, "p": bin_p})
    vid_agg = df_vid.groupby("video_id").agg(
        y=("y", "max"),
        p=("p", lambda s: float(np.mean(np.sort(s.values)[-min(3, len(s)):]))),
    )
    vid_hat = (vid_agg["p"].values >= thresh).astype(int)

    # Multi-class metrics
    cls_y = test_pred["cls_y"]
    cls_hat = test_pred["cls_p"].argmax(axis=-1)
    present_ids = sorted(set(cls_y.tolist()) | set(cls_hat.tolist()))
    present_names = [taxonomy.by_id[i].name for i in present_ids]
    cls_rep = classification_report(
        cls_y,
        cls_hat,
        labels=present_ids,
        target_names=present_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(cls_y, cls_hat, labels=present_ids)

    # Save plots
    _save_roc_pr_plots(bin_y, bin_p, odir)
    _save_confusion_matrix(cm, present_names, odir / "confusion_matrix.png")

    metrics = {
        "checkpoint": str(ckpt_p),
        "backbone": ckpt_meta.get("backbone"),
        "calibrated_val_threshold": thresh,
        "clip_level_binary": {
            "accuracy": round(float(accuracy_score(bin_y, bin_hat)), 4),
            "precision": round(float(precision_score(bin_y, bin_hat, zero_division=0)), 4),
            "recall": round(float(recall_score(bin_y, bin_hat, zero_division=0)), 4),
            "f1": round(float(f1_score(bin_y, bin_hat, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(bin_y, bin_p)), 4) if len(np.unique(bin_y)) > 1 else None,
            "pr_auc": round(float(average_precision_score(bin_y, bin_p)), 4) if len(np.unique(bin_y)) > 1 else None,
            "normal_clips": normal_clips,
            "normal_hours": round(normal_hours, 3),
            "false_positives": fp_count,
            "false_positives_per_hour": fp_per_hour,
        },
        "video_level_binary": {
            "num_videos": int(len(vid_agg)),
            "accuracy": round(float(accuracy_score(vid_agg["y"].values, vid_hat)), 4),
            "precision": round(float(precision_score(vid_agg["y"].values, vid_hat, zero_division=0)), 4),
            "recall": round(float(recall_score(vid_agg["y"].values, vid_hat, zero_division=0)), 4),
            "f1": round(float(f1_score(vid_agg["y"].values, vid_hat, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(vid_agg["y"].values, vid_agg["p"].values)), 4) if len(np.unique(vid_agg["y"].values)) > 1 else None,
        },
        "multiclass_clip_level": {
            "accuracy": round(float(accuracy_score(cls_y, cls_hat)), 4),
            "macro_f1": round(float(f1_score(cls_y, cls_hat, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(cls_y, cls_hat, average="weighted", zero_division=0)), 4),
            "per_class": cls_rep,
            "confusion_matrix_labels": present_names,
            "confusion_matrix": cm.tolist(),
        },
        "temporal_localization_test_videos": evaluate_temporal_localization(ckpt_p, sdir / "test_videos.csv", max_videos=20),
    }
    (odir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


def _interval_iou(pred_spans: list[tuple[float, float]], gt_spans: list[tuple[float, float]]) -> float:
    """Compute union-over-union temporal IoU between predicted event intervals and ground-truth spans."""
    if not pred_spans and not gt_spans:
        return 1.0
    if not pred_spans or not gt_spans:
        return 0.0
    # Discretize at 0.5s resolution up to max end
    max_t = max(max(e for _, e in pred_spans), max(e for _, e in gt_spans))
    n = max(1, int(np.ceil(max_t * 2)) + 1)
    p_mask = np.zeros(n, dtype=bool)
    g_mask = np.zeros(n, dtype=bool)
    for s, e in pred_spans:
        p_mask[max(0, int(s * 2)) : min(n, int(np.ceil(e * 2)))] = True
    for s, e in gt_spans:
        g_mask[max(0, int(s * 2)) : min(n, int(np.ceil(e * 2)))] = True
    inter = int((p_mask & g_mask).sum())
    union = int((p_mask | g_mask).sum())
    return float(inter / union) if union > 0 else 0.0


def evaluate_temporal_localization(
    checkpoint_path: str | Path,
    test_videos_csv: str | Path = "data/splits/test_videos.csv",
    max_videos: int = 20,
) -> dict[str, Any]:
    """Run sliding-window inference on full untrimmed test videos to measure temporal IoU and FP/hour."""
    from smriti.infer.pipeline import InferencePipeline

    df = pd.read_csv(test_videos_csv)
    if len(df) > max_videos:
        # Take balanced sample of normal and abnormal test videos
        norm = df[df["is_abnormal"] == 0].head(max_videos // 2)
        abn = df[df["is_abnormal"] == 1].head(max_videos - len(norm))
        df = pd.concat([norm, abn], ignore_index=True)

    cfg = load_yaml("configs/infer.yaml")
    pipe = InferencePipeline.__new__(InferencePipeline)
    pipe.cfg = cfg
    pipe.taxonomy = Taxonomy("configs/labels.yaml")
    pipe.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_p = Path(checkpoint_path)
    if not ckpt_p.is_absolute():
        ckpt_p = REPO_ROOT / ckpt_p
    pipe.model, _ = DualHeadVideoClassifier.from_checkpoint(ckpt_p, map_location=pipe.device)
    pipe.model.to(pipe.device).eval()
    pipe.model_loaded_from = str(ckpt_p)
    from smriti.models.yolo_specialists import YoloSpecialistEnsemble

    pipe.specialists = YoloSpecialistEnsemble(enabled=False)

    ious: list[float] = []
    normal_sec = 0.0
    normal_fp_events = 0
    tmp_out = REPO_ROOT / "data" / "processed" / "_tmp_eval_loc"

    for row in df.itertuples():
        summary = pipe.analyze_video(row.video_path, tmp_out / str(row.video_id), extract_clips=False)
        pred_spans = [(float(e["start"]), float(e["end"])) for e in summary["events"]]
        fps = max(1.0, float(row.fps))
        gt_frames = json.loads(row.spans_json)
        gt_spans = [(s / fps, e / fps) for s, e in gt_frames]
        if int(row.is_abnormal) == 1 and gt_spans:
            ious.append(_interval_iou(pred_spans, gt_spans))
        else:
            normal_sec += float(summary["video"]["duration"])
            normal_fp_events += len(pred_spans)

    return {
        "evaluated_videos": int(len(df)),
        "mean_temporal_iou": round(float(np.mean(ious)), 4) if ious else None,
        "abnormal_videos_checked": len(ious),
        "normal_hours_checked": round(normal_sec / 3600.0, 4),
        "normal_fp_events": normal_fp_events,
        "normal_fp_per_hour": round(normal_fp_events / max(normal_sec / 3600.0, 1e-4), 2),
    }


def _save_roc_pr_plots(y_true: np.ndarray, y_prob: np.ndarray, out_dir: Path) -> None:
    if len(np.unique(y_true)) < 2:
        return
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(fpr, tpr, label=f"AUC={roc_auc_score(y_true, y_prob):.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set_title("Binary ROC Curve (Normal vs Abnormal)")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[0].legend()

    axes[1].plot(rec, prec, label=f"AP={average_precision_score(y_true, y_prob):.3f}")
    axes[1].set_title("Binary Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_dir / "roc_pr_curves.png", dpi=150)
    plt.close(fig)


def _save_confusion_matrix(cm: np.ndarray, labels: list[str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels=labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Multi-Class Confusion Matrix (Test Split)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/video_classifier/best.pt"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--output-dir", type=Path, default=Path("docs/eval_artifacts"))
    args = parser.parse_args()
    evaluate_checkpoint(args.checkpoint, args.splits_dir, args.output_dir)


if __name__ == "__main__":
    main()
