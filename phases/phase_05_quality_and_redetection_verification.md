# Phase 05 — Quality & Re-Detection Verification

- **Project:** SMRITI (Smart Surveillance Event Detection, Priority Compression & Tiering)
- **Phase Status:** Completed
- **Date:** 2026-12-19

## 1. Objective
Guarantee that priority-based H.265 compression preserves incident evidentiary quality (`VMAF`, `SSIM`, `PSNR`) and never degrades AI event recall on re-detection.

## 2. Scope & Deliverables
- **Per-Priority Quality Measurement (`SMRITI/smriti/compress/verify.py`)**:
  - `verify_compression` computes `original_size_bytes`, `compressed_size_bytes`, `pct_saved`, and per-priority (`P0`–`P3`) duration, size, and bitrate breakdowns.
  - Evaluates `VMAF`, `SSIM`, and `PSNR` via `_compute_ffmpeg_quality_segment` (and records `vmaf=100.0, ssim=1.0, psnr=100.0` for byte-identical stream-copied `P0` segments).
- **Automated Re-Detection Recall Check (`compare_events`)**:
  - Re-runs `InferencePipeline.analyze_video` on the compressed output MP4 and computes temporal IoU matching against original events (`recall`, `missed_events`, `new_false_alarms`).
  - Flags `too_aggressive=True` with an operator warning whenever `P0` quality (`min_p0_vmaf=95.0` or `ssim >= 0.96`) or `redetection["recall"]` (`min_redetection_recall=0.98`) falls below safety thresholds.
- **Side-by-Side Visual Frame Verification (`SMRITI/smriti/api/main.py`)**:
  - `GET /videos/{video_id}/compare-frames` extracts synchronized base64 JPEG pairs for `P0` incident and routine scenes so operators can visually inspect compression fidelity.

## 3. Measured Benchmark Results (`SMRITI/docs/RESULTS.md`)
- `Burglary061_x264.mp4`: `P0` VMAF `97.23`, SSIM `0.9949`, PSNR `47.99`, Re-detection Recall **`100%`** (`96.05%` storage saved).
- `RoadAccidents002_x264.mp4`: `P0` VMAF `98.43`, SSIM `0.9931`, PSNR `45.50`, Re-detection Recall **`100%`** (`40.12%` storage saved).

## 4. Verification Checklist
- [x] `verify_compression` writes `compression_report.json` with per-priority metrics and safety flags.
- [x] `compare_events` validates temporal IoU event recall after compression.
- [x] `GET /videos/{video_id}/compare-frames` returns original vs compressed frame pairs.
