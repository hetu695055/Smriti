"""Pseudo-label weakly-labeled UCF-Crime training videos using a trained baseline model
(multiple-instance top-k high-confidence window mining).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from smriti.data.prepare_ucf import _extract_clip_npz
from smriti.infer.pipeline import preprocess_windows_batch
from smriti.models.video_classifier import DualHeadVideoClassifier
from smriti.utils import REPO_ROOT


@torch.no_grad()
def mine_weak_videos(
    checkpoint_path: Path = Path("checkpoints/video_classifier/best.pt"),
    weak_csv: Path = Path("data/splits/train_weak_videos.csv"),
    strong_train_csv: Path = Path("data/splits/train_clips.csv"),
    out_csv: Path = Path("data/splits/train_combined_clips.csv"),
    cache_dir: Path = Path("data/processed/clips/train_weak"),
    max_videos: int = 240,
    top_k_per_video: int = 3,
    abn_conf_thresh: float = 0.55,
    norm_conf_thresh: float = 0.20,
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = DualHeadVideoClassifier.from_checkpoint(checkpoint_path, map_location=device)
    model.to(device).eval()

    df_weak = pd.read_csv(weak_csv)
    if len(df_weak) > max_videos:
        # Stratified sample across weak classes
        parts = [
            g.sample(n=max(1, int(round(max_videos * len(g) / len(df_weak)))), random_state=42)
            for _, g in df_weak.groupby("class_id")
        ]
        df_weak = pd.concat(parts, ignore_index=True)

    cache_dir = REPO_ROOT / cache_dir if not cache_dir.is_absolute() else cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    mined_rows: list[dict] = []

    for row in tqdm(df_weak.itertuples(), total=len(df_weak), desc="Mining weak videos"):
        total_f = int(row.total_frames)
        fps = max(1.0, float(row.fps))
        win_len = max(16, int(round(4.0 * fps)))
        if total_f < win_len:
            continue

        # Sample up to 6 candidate windows across the video
        starts = np.linspace(0, total_f - win_len, num=min(6, max(2, total_f // win_len)), dtype=int)
        cap = cv2.VideoCapture(str(row.video_path))
        if not cap.isOpened():
            continue

        windows_rgb: list[list[np.ndarray]] = []
        valid_spans: list[tuple[int, int]] = []
        for st in starts:
            en = int(st) + win_len - 1
            idxs = np.linspace(int(st), en, num=16, dtype=int)
            frames = []
            for idx in idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, fr = cap.read()
                if ok and fr is not None:
                    fr = cv2.resize(fr, (224, 224), interpolation=cv2.INTER_AREA)
                    frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            if len(frames) == 16:
                windows_rgb.append(frames)
                valid_spans.append((int(st), en))

        if not windows_rgb:
            cap.release()
            continue

        x = preprocess_windows_batch(windows_rgb).to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            out = model(x)
        scores = torch.sigmoid(out["binary_logit"]).detach().cpu().numpy()

        # Keep top-k confident abnormal windows (MIL assumption: at least one window has the crime)
        ranked_abn = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)
        kept = 0
        for idx in ranked_abn:
            if float(scores[idx]) < abn_conf_thresh or kept >= top_k_per_video:
                break
            st_f, en_f = valid_spans[idx]
            npz_p = cache_dir / f"{row.video_id}_w{idx:02d}.npz"
            if npz_p.exists() or _extract_clip_npz(cap, st_f, en_f, npz_p):
                mined_rows.append(
                    {
                        "split": "train",
                        "video_id": row.video_id,
                        "raw_folder": row.raw_folder,
                        "class_id": int(row.class_id),
                        "class_name": row.class_name,
                        "is_abnormal": 1,
                        "source_type": "npz",
                        "npz_path": str(npz_p),
                        "video_path": row.video_path,
                        "start_frame": st_f,
                        "end_frame": en_f,
                    }
                )
                kept += 1

        # Also keep 1 very low-scoring normal background clip per video to reduce false positives
        min_idx = int(np.argmin(scores))
        if float(scores[min_idx]) <= norm_conf_thresh:
            st_f, en_f = valid_spans[min_idx]
            npz_p = cache_dir / f"{row.video_id}_norm{min_idx:02d}.npz"
            if npz_p.exists() or _extract_clip_npz(cap, st_f, en_f, npz_p):
                mined_rows.append(
                    {
                        "split": "train",
                        "video_id": row.video_id,
                        "raw_folder": "weak_background_normal",
                        "class_id": 0,
                        "class_name": "normal",
                        "is_abnormal": 0,
                        "source_type": "npz",
                        "npz_path": str(npz_p),
                        "video_path": row.video_path,
                        "start_frame": st_f,
                        "end_frame": en_f,
                    }
                )

        cap.release()

    df_strong = pd.read_csv(strong_train_csv)
    df_mined = pd.DataFrame(mined_rows)
    df_comb = pd.concat([df_strong, df_mined], ignore_index=True) if len(df_mined) else df_strong
    out_p = REPO_ROOT / out_csv if not out_csv.is_absolute() else out_csv
    df_comb.to_csv(out_p, index=False)
    print(f"Saved combined train manifest: {len(df_strong)} strong + {len(df_mined)} MIL-mined = {len(df_comb)} clips -> {out_p}")
    return out_p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/video_classifier/best.pt"))
    parser.add_argument("--max-videos", type=int, default=300)
    args = parser.parse_args()
    mine_weak_videos(checkpoint_path=args.checkpoint, max_videos=args.max_videos)


if __name__ == "__main__":
    main()
