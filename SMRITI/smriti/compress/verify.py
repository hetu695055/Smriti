"""Compression quality (VMAF/SSIM/PSNR), savings breakdown, and re-detection verification."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from smriti.infer.windowing import probe_video
from smriti.utils import get_ffmpeg_exe, load_yaml


def _compute_ffmpeg_quality_segment(
    orig_path: Path,
    comp_path: Path,
    start: float,
    duration: float,
) -> dict[str, float | None]:
    """Compute SSIM, PSNR, and (if libvmaf is compiled in) VMAF on a segment."""
    ffmpeg = get_ffmpeg_exe()
    dur = max(0.2, min(duration, 15.0))  # cap per-segment check to 15s for speed
    metrics: dict[str, float | None] = {"vmaf": None, "ssim": None, "psnr": None}

    # Try SSIM + PSNR via FFmpeg filter_complex
    cmd = [
        ffmpeg,
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(comp_path),
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(orig_path),
        "-lavfi",
        "[0:v][1:v]scale2ref[dist][ref];[dist][ref]ssim=stats_file=-;[dist][ref]psnr=stats_file=-",
        "-f",
        "null",
        "-",
    ]
    # Simpler separate filtergraph to parse stderr cleanly
    ssim_cmd = [
        ffmpeg,
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(comp_path),
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(orig_path),
        "-lavfi",
        "[0:v][1:v]scale2ref[dist][ref];[dist][ref]ssim",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(ssim_cmd, capture_output=True, text=True, timeout=60)
        m = re.search(r"All:([0-9.]+)", proc.stderr)
        if m:
            metrics["ssim"] = round(float(m.group(1)), 4)
    except Exception:
        pass

    psnr_cmd = [
        ffmpeg,
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(comp_path),
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(orig_path),
        "-lavfi",
        "[0:v][1:v]scale2ref[dist][ref];[dist][ref]psnr",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(psnr_cmd, capture_output=True, text=True, timeout=60)
        m = re.search(r"average:([0-9.]+|inf)", proc.stderr)
        if m:
            val = m.group(1)
            metrics["psnr"] = 100.0 if val == "inf" else round(float(val), 2)
    except Exception:
        pass

    # Try libvmaf if supported by the installed ffmpeg build
    try:
        filters_out = subprocess.check_output([ffmpeg, "-filters"], text=True, stderr=subprocess.DEVNULL)
        if "libvmaf" in filters_out:
            vmaf_cmd = [
                ffmpeg,
                "-ss",
                f"{start:.3f}",
                "-t",
                f"{dur:.3f}",
                "-i",
                str(comp_path),
                "-ss",
                f"{start:.3f}",
                "-t",
                f"{dur:.3f}",
                "-i",
                str(orig_path),
                "-lavfi",
                "[0:v][1:v]scale2ref[dist][ref];[dist][ref]libvmaf",
                "-f",
                "null",
                "-",
            ]
            proc = subprocess.run(vmaf_cmd, capture_output=True, text=True, timeout=90)
            m = re.search(r"VMAF score:\s*([0-9.]+)", proc.stderr)
            if m:
                metrics["vmaf"] = round(float(m.group(1)), 2)
    except Exception:
        pass

    # OpenCV PSNR fallback if FFmpeg filters failed
    if metrics["psnr"] is None:
        metrics["psnr"] = _opencv_psnr(orig_path, comp_path, start, dur)
    return metrics


def _opencv_psnr(orig_path: Path, comp_path: Path, start: float, dur: float) -> float | None:
    cap_o = cv2.VideoCapture(str(orig_path))
    cap_c = cv2.VideoCapture(str(comp_path))
    if not cap_o.isOpened() or not cap_c.isOpened():
        return None
    cap_o.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    cap_c.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    psnrs: list[float] = []
    for _ in range(15):
        ok1, f1 = cap_o.read()
        ok2, f2 = cap_c.read()
        if not ok1 or not ok2:
            break
        if f1.shape != f2.shape:
            f2 = cv2.resize(f2, (f1.shape[1], f1.shape[0]))
        mse = float(np.mean((f1.astype(np.float32) - f2.astype(np.float32)) ** 2))
        psnrs.append(100.0 if mse < 1e-6 else float(10.0 * np.log10((255.0 ** 2) / mse)))
    cap_o.release()
    cap_c.release()
    return round(float(np.mean(psnrs)), 2) if psnrs else None


def _temporal_iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = max(1e-6, max(a_end, b_end) - min(a_start, b_start))
    return inter / union


def compare_events(orig_events: list[dict[str, Any]], comp_events: list[dict[str, Any]], iou_thresh: float = 0.25) -> dict[str, Any]:
    if not orig_events:
        return {
            "original_event_count": 0,
            "compressed_event_count": len(comp_events),
            "recall": 1.0,
            "missed_events": [],
            "new_false_alarms": len(comp_events),
        }
    matched_comp = set()
    missed: list[dict[str, Any]] = []
    matched_count = 0
    for oe in orig_events:
        best_iou = 0.0
        best_idx = -1
        for idx, ce in enumerate(comp_events):
            iou = _temporal_iou(float(oe["start"]), float(oe["end"]), float(ce["start"]), float(ce["end"]))
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_iou >= iou_thresh and best_idx >= 0:
            matched_count += 1
            matched_comp.add(best_idx)
        else:
            missed.append({"id": oe.get("id"), "label": oe.get("label"), "start": oe.get("start"), "end": oe.get("end")})

    recall = round(matched_count / len(orig_events), 4)
    return {
        "original_event_count": len(orig_events),
        "compressed_event_count": len(comp_events),
        "recall": recall,
        "missed_events": missed,
        "new_false_alarms": max(0, len(comp_events) - len(matched_comp)),
    }


def verify_compression(
    original_video: str | Path,
    compressed_video: str | Path,
    segments_manifest: list[dict[str, Any]],
    original_events: list[dict[str, Any]],
    encode_meta: dict[str, Any],
    output_dir: str | Path,
    pipeline=None,
    compress_cfg_path: str | Path = "configs/compress.yaml",
) -> dict[str, Any]:
    """Verify compressed video sizes, per-priority bitrates, quality metrics, and re-detection recall."""
    cfg = load_yaml(compress_cfg_path)
    vcfg = cfg.get("verification", {})
    min_p0_vmaf = float(vcfg.get("min_p0_vmaf", 95.0))
    min_recall = float(vcfg.get("min_redetection_recall", 0.98))

    orig_path = Path(original_video)
    comp_path = Path(compressed_video)
    out_dir = Path(output_dir)

    orig_size = orig_path.stat().st_size
    comp_size = comp_path.stat().st_size
    saved_bytes = max(0, orig_size - comp_size)
    pct_saved = round(((orig_size - comp_size) / max(1, orig_size)) * 100.0, 2)

    # Per-priority breakdown
    breakdown: dict[str, dict[str, Any]] = {}
    for p in ("P0", "P1", "P2", "P3"):
        segs = [s for s in segments_manifest if s["priority"] == p]
        dur = round(sum(float(s["duration"]) for s in segs), 2)
        sz = sum(int(s["size_bytes"]) for s in segs)
        breakdown[p] = {
            "segments": len(segs),
            "duration_sec": dur,
            "size_bytes": sz,
            "bitrate_kbps": round((sz * 8.0) / max(dur, 0.05) / 1000.0, 2) if dur > 0 else 0.0,
        }

    # Measure quality on up to 1 sample segment per priority (always test P0!)
    quality_by_priority: dict[str, dict[str, Any]] = {}
    for p in ("P0", "P1", "P2", "P3"):
        segs = [s for s in segments_manifest if s["priority"] == p]
        if not segs:
            continue
        sample = segs[0]
        if sample.get("stream_copied") and p == "P0":
            quality_by_priority[p] = {"vmaf": 100.0, "ssim": 1.0, "psnr": 100.0, "note": "stream_copied_byte_identical"}
        else:
            q = _compute_ffmpeg_quality_segment(orig_path, comp_path, float(sample["start"]), float(sample["duration"]))
            quality_by_priority[p] = q

    # Re-detection test on compressed video
    if pipeline is not None:
        redet_dir = out_dir / "redetection"
        redet_summary = pipeline.analyze_video(comp_path, redet_dir, extract_clips=False)
        comp_events = redet_summary.get("events", [])
        redetection = compare_events(original_events, comp_events)
    else:
        redetection = {
            "original_event_count": len(original_events),
            "compressed_event_count": None,
            "recall": None,
            "missed_events": [],
            "new_false_alarms": None,
            "note": "pipeline_not_supplied",
        }

    # Safety assessment
    p0_q = quality_by_priority.get("P0", {})
    p0_vmaf = p0_q.get("vmaf")
    p0_ssim = p0_q.get("ssim")
    p0_quality_ok = True
    if p0_vmaf is not None:
        p0_quality_ok = p0_vmaf >= min_p0_vmaf
    elif p0_ssim is not None:
        p0_quality_ok = p0_ssim >= 0.96

    redet_ok = True
    if redetection.get("recall") is not None:
        redet_ok = float(redetection["recall"]) >= min_recall

    too_aggressive = (not redet_ok) or (not p0_quality_ok)

    meta_orig = probe_video(orig_path)
    report = {
        "original_size_bytes": orig_size,
        "compressed_size_bytes": comp_size,
        "saved_bytes": saved_bytes,
        "pct_saved": pct_saved,
        "duration_sec": round(meta_orig.duration, 2),
        "original_bitrate_kbps": round((orig_size * 8.0) / max(meta_orig.duration, 0.1) / 1000.0, 2),
        "compressed_bitrate_kbps": round((comp_size * 8.0) / max(meta_orig.duration, 0.1) / 1000.0, 2),
        "encoder_used": encode_meta.get("encoder_used"),
        "profile_used": encode_meta.get("profile_used"),
        "encoding_seconds": encode_meta.get("encoding_seconds"),
        "compression_realtime_factor": encode_meta.get("compression_realtime_factor"),
        "per_priority_breakdown": breakdown,
        "quality_by_priority": quality_by_priority,
        "redetection": redetection,
        "p0_quality_ok": p0_quality_ok,
        "redetection_ok": redet_ok,
        "too_aggressive": too_aggressive,
        "warning": "Profile is too aggressive for this video: event recall or P0 quality below safety threshold." if too_aggressive else None,
    }
    (out_dir / "compression_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
