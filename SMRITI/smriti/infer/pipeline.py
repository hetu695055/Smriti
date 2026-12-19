"""End-to-end streaming inference pipeline for videos of any length."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch

from smriti.infer.events import WindowPrediction, build_events
from smriti.infer.windowing import extract_keyframes, probe_video, stream_windows_and_motion
from smriti.models.fusion import fuse_window_scores
from smriti.models.video_classifier import DualHeadVideoClassifier
from smriti.models.yolo_specialists import YoloSpecialistEnsemble
from smriti.utils import REPO_ROOT, Taxonomy, get_ffmpeg_exe, load_yaml

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 1, 3)


def preprocess_windows_batch(windows_rgb: list[list[np.ndarray]]) -> torch.Tensor:
    """Convert list of [T x (H, W, 3) uint8 RGB] into (B, T, C, H, W) normalized tensor."""
    arr = np.stack([np.stack(frames, axis=0) for frames in windows_rgb], axis=0).astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    # (B, T, H, W, C) -> (B, T, C, H, W)
    arr = np.transpose(arr, (0, 1, 4, 2, 3))
    return torch.from_numpy(arr)


def cut_event_thumbnail_and_clip(
    video_path: Path,
    out_dir: Path,
    event_dict: dict[str, Any],
    video_duration: float,
    padding_sec: float = 2.0,
) -> None:
    """Save thumbnail JPEG and playable MP4 clip for a detected event."""
    thumbs_dir = out_dir / "thumbs"
    clips_dir = out_dir / "clips"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    clips_dir.mkdir(parents=True, exist_ok=True)

    eid = event_dict["id"]
    start = float(event_dict["start"])
    end = float(event_dict["end"])
    mid = 0.5 * (start + end)

    # Thumbnail via OpenCV at midpoint
    thumb_path = out_dir / event_dict["thumbnail"]
    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_POS_MSEC, mid * 1000.0)
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
            ok, frame = cap.read()
        if ok:
            cv2.imwrite(str(thumb_path), frame)
        cap.release()

    # Clip via FFmpeg with 2 s safety padding
    clip_path = out_dir / event_dict["clip"]
    clip_start = max(0.0, start - padding_sec)
    clip_end = min(video_duration, end + padding_sec)
    dur = max(0.5, clip_end - clip_start)
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-y",
        "-ss",
        f"{clip_start:.3f}",
        "-i",
        str(video_path),
        "-t",
        f"{dur:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-movflags",
        "+faststart",
        "-an",
        str(clip_path),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


class InferencePipeline:
    """Loads trained video classifier + specialist detectors and analyzes any-length video."""

    def __init__(self, config_path: str | Path = "configs/infer.yaml", labels_path: str | Path = "configs/labels.yaml") -> None:
        self.cfg = load_yaml(config_path)
        self.taxonomy = Taxonomy(labels_path)
        mcfg = self.cfg["model"]
        dev_str = mcfg.get("device", "auto")
        if dev_str == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(dev_str)

        ckpt_path = Path(mcfg["checkpoint_path"])
        if not ckpt_path.is_absolute():
            ckpt_path = REPO_ROOT / ckpt_path

        if ckpt_path.exists():
            self.model, self.ckpt_meta = DualHeadVideoClassifier.from_checkpoint(ckpt_path, map_location=self.device)
            self.model_loaded_from = str(ckpt_path)
        else:
            # Allow initialization before training completes (useful for API/tests)
            self.model = DualHeadVideoClassifier(
                backbone_name=mcfg.get("backbone", "r3d_18"),
                pretrained_id=mcfg.get("pretrained_id", "MCG-NJU/videomae-base-finetuned-kinetics"),
                num_classes=self.taxonomy.num_classes,
                pretrained=False,
            )
            self.ckpt_meta = {}
            self.model_loaded_from = "untrained_fallback"

        self.model.to(self.device)
        self.model.eval()

        scfg = self.cfg.get("specialists", {})
        self.specialists = YoloSpecialistEnsemble(
            fire_weights=REPO_ROOT / scfg["fire_yolo_weights"] if scfg.get("fire_yolo_weights") else None,
            weapon_weights=REPO_ROOT / scfg["weapon_yolo_weights"] if scfg.get("weapon_yolo_weights") else None,
            conf_threshold=float(scfg.get("yolo_conf_threshold", 0.35)),
            consecutive_n=int(scfg.get("consecutive_hits_n", 4)),
            consecutive_m=int(scfg.get("consecutive_window_m", 8)),
            device=str(self.device),
            enabled=bool(scfg.get("enabled", True)),
        )

    @torch.no_grad()
    def analyze_video(
        self,
        video_path: str | Path,
        output_dir: str | Path,
        progress_cb: Callable[[float, float | None, str], None] | None = None,
        extract_clips: bool = True,
    ) -> dict[str, Any]:
        video_path = Path(video_path)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        meta = probe_video(video_path)
        if progress_cb:
            progress_cb(5.0, None, "probing_keyframes")

        keyframes = extract_keyframes(video_path, duration=meta.duration)
        (out_dir / "keyframes.json").write_text(json.dumps(keyframes, indent=2), encoding="utf-8")

        wcfg = self.cfg["windowing"]
        mcfg = self.cfg["model"]
        img_size = int(mcfg.get("image_size", 224))
        num_frames = int(mcfg.get("num_frames", 16))
        win_sec = float(wcfg.get("window_seconds", 4.0))
        stride_sec = float(wcfg.get("stride_seconds", 1.0))
        batch_size = int(wcfg.get("batch_size", 8))
        motion_w = int(self.cfg.get("motion", {}).get("downscale_width", 160))

        win_iter, motion_by_sec, _ = stream_windows_and_motion(
            video_path,
            window_seconds=win_sec,
            stride_seconds=stride_sec,
            num_frames=num_frames,
            target_size=(img_size, img_size),
            motion_width=motion_w,
        )

        class_names = [c.name for c in self.taxonomy.classes]
        predictions: list[WindowPrediction] = []
        batch_windows = []
        est_total_windows = max(1, int(np.ceil(max(0.1, meta.duration - win_sec) / stride_sec)) + 1)

        def _flush_batch(items) -> None:
            if not items:
                return
            x = preprocess_windows_batch([w.frames_rgb for w in items]).to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
                out = self.model(x)
            bin_probs = torch.sigmoid(out["binary_logit"]).detach().cpu().numpy()
            cls_probs = torch.softmax(out["class_logits"], dim=-1).detach().cpu().numpy()

            for idx, w in enumerate(items):
                spec = self.specialists.detect_window(w.frames_rgb)
                fused_bin, fused_cls = fuse_window_scores(
                    float(bin_probs[idx]),
                    cls_probs[idx],
                    class_names,
                    spec,
                )
                predictions.append(
                    WindowPrediction(
                        start=w.start,
                        end=w.end,
                        center=w.center,
                        binary_score=fused_bin,
                        class_probs=[round(float(p), 5) for p in fused_cls],
                    )
                )

        for win in win_iter:
            batch_windows.append(win)
            if len(batch_windows) >= batch_size:
                _flush_batch(batch_windows)
                batch_windows.clear()
                if progress_cb:
                    frac = min(0.95, len(predictions) / est_total_windows)
                    elapsed = time.perf_counter() - t0
                    eta = (elapsed / max(frac, 1e-4)) * (1.0 - frac)
                    progress_cb(round(10.0 + 75.0 * frac, 1), round(eta, 1), "inferring_windows")

        _flush_batch(batch_windows)

        ecfg = self.cfg["events"]
        events, sec_scores = build_events(
            predictions=predictions,
            taxonomy=self.taxonomy,
            video_duration=meta.duration,
            smooth_kernel=int(ecfg.get("smooth_kernel", 5)),
            t_high=float(ecfg.get("t_high", 0.58)),
            t_low=float(ecfg.get("t_low", 0.38)),
            min_gap_seconds=float(ecfg.get("min_gap_seconds", 2.0)),
            merge_gap_seconds=float(ecfg.get("merge_gap_seconds", 3.0)),
            min_event_seconds=float(ecfg.get("min_event_seconds", 2.0)),
        )

        event_dicts = [e.to_dict() for e in events]
        if extract_clips and event_dicts:
            if progress_cb:
                progress_cb(88.0, None, "extracting_clips")
            pad_sec = float(ecfg.get("clip_padding_seconds", 2.0))
            for ed in event_dicts:
                cut_event_thumbnail_and_clip(video_path, out_dir, ed, meta.duration, padding_sec=pad_sec)

        (out_dir / "events.json").write_text(json.dumps(event_dicts, indent=2), encoding="utf-8")
        (out_dir / "scores.json").write_text(json.dumps(sec_scores, indent=2), encoding="utf-8")
        motion_clean = {int(k): round(float(v), 5) for k, v in sorted(motion_by_sec.items())}
        (out_dir / "motion.json").write_text(json.dumps(motion_clean, indent=2), encoding="utf-8")

        elapsed_total = time.perf_counter() - t0
        abnormal_dur = round(sum(e["end"] - e["start"] for e in event_dicts), 2)
        summary = {
            "video": {
                "path": str(video_path),
                "duration": round(meta.duration, 2),
                "duration_hms": self.taxonomy.format_hms(meta.duration),
                "fps": round(meta.fps, 2),
                "width": meta.width,
                "height": meta.height,
                "codec": meta.codec,
                "size_bytes": meta.size_bytes,
            },
            "model_checkpoint": self.model_loaded_from,
            "num_windows": len(predictions),
            "num_events": len(event_dicts),
            "abnormal_duration_sec": abnormal_dur,
            "abnormal_pct": round((abnormal_dur / max(meta.duration, 1e-6)) * 100.0, 2),
            "processing_seconds": round(elapsed_total, 2),
            "realtime_factor": round(meta.duration / max(elapsed_total, 1e-6), 2),
            "events": event_dicts,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if progress_cb:
            progress_cb(100.0, 0.0, "completed")
        return summary
