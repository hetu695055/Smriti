# SMRITI — Smart Surveillance Event Detection, Priority Compression & Tiering

> **Prototype for SEVA First Innovation Challenge 2026 (PS000022)**
> **Notice:** AI detection is **assistive only**. Every alert must be reviewed by a human operator before any action is taken.

## 1. What SMRITI Does ("Detect → Compress → Search")

1. **Analyse on Original Quality First**: Streams uploaded CCTV video of any length using sliding 4-second windows (`16` sampled frames, `1s` stride) with constant memory footprint.
2. **Dual-Level Detection**:
   - **Dual-Head Video Classifier** (`VideoMAE-base` Kinetics-pretrained, compared with `R3D-18`) predicting both **binary normal vs abnormal** and **8 unified event classes** (`normal`, `fight`, `robbery_theft`, `weapon_shooting`, `fire_explosion`, `accident`, `stampede_crowd`, `vandalism_arrest`).
   - **YOLOv8 Specialist Hooks** (`smriti/models/yolo_specialists.py`) for fire/smoke and weapons with `N`-of-`M` consecutive-frame gating and cross-modal score fusion (`smriti/models/fusion.py`).
3. **Temporal Smoothing & Event Building**: Median smoothing + hysteresis thresholding (`T_high`, `T_low`) merges detections into clean timestamped events (`start → end`, label, keywords, confidence, thumbnail, and padded playable `.mp4` clip).
4. **Priority-Based Smart Compression (H.265)**:
   - **P0 (Incident ±5s safety margin)**: Untouched stream-copied evidence clip (`SHA-256` hashed) + near-lossless H.265 (`CRF 14–18`), verified with SSIM/PSNR/VMAF and **automated re-detection recall check**.
   - **P1 (Uncertain / Neighbor / Analysis-Fallback)**: Medium-high quality H.265 (`CRF 22–26`).
   - **P2 (Routine Active Motion)**: Moderate H.265 (`CRF 28–33`).
   - **P3 (Routine Idle)**: Aggressive H.265 + lower fps/resolution (`CRF 32–40`).
   - **Never deletes footage** — only scales bitrate/quality by priority while preserving exact timestamps.
5. **HOT / WARM / COLD Storage Tiering & Global Search**: Policy-driven folder simulation (`storage/hot`, `storage/warm`, `storage/cold`) backed by SQLite so keyword search works across all tiers (with explicit retrieval delay notices for `COLD` archive items).

## 2. Project Structure

```
configs/          # labels.yaml, train_video.yaml, infer.yaml, compress.yaml, tiering.yaml
docs/             # DATASETS.md, RESULTS.md, eval_artifacts/
smriti/
  data/           # download_ucf.py, prepare_ucf.py, dataset.py, augmentations.py
  models/         # video_classifier.py, yolo_specialists.py, fusion.py
  train/          # train_video.py, pseudo_label_weak.py, eval_video.py, train_yolo_*.py
  infer/          # windowing.py, events.py, pipeline.py
  compress/       # priority_map.py, encoder.py, verify.py, tiering.py
  api/            # main.py (FastAPI), jobs.py, db.py
web/              # Interactive HTML5 Player + Timeline + Compression + Tiering UI
scripts/          # run_compression_bench.py, savings_calc.py, export_onnx.py
tests/            # Unit & end-to-end FastAPI integration tests
```

## 3. Setup & Quickstart

```bash
# 1. Install dependencies (PyTorch CUDA recommended)
make setup

# 2. Run unit + integration tests
make test

# 3. Download & prepare UCF-Crime dataset (video-level splits + dhash leakage check)
python -m smriti.data.download_ucf
python -m smriti.data.prepare_ucf

# 4. Train / evaluate video classifier
python -m smriti.train.train_video --config configs/train_video.yaml
python -m smriti.train.eval_video --checkpoint checkpoints/video_classifier/best.pt

# 5. Export ONNX for Jetson Orin Nano / TensorRT deployment
python scripts/export_onnx.py --checkpoint checkpoints/video_classifier/best.pt

# 6. Start FastAPI + Web UI
python -m uvicorn smriti.api.main:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

## 4. Demo Script (5-Minute Walkthrough)

1. **Upload**: Upload a test CCTV video in the left sidebar and watch live upload + sliding-window analysis progress & ETA.
2. **Review Timeline**: Inspect the summary card (`N incidents found in H:MM:SS. Abnormal time: X%`) and click colored markers on the timeline to seek the HTML5 player directly to each incident.
3. **Search & Filter**: Filter by confidence or search `"fire"`, `"fight"`, `"robbery"` across all processed videos and storage tiers.
4. **Smart Compression**: Switch to the **Smart Compression & Tiers** tab, select `Balanced Profile`, and click **Run Smart Compression**. Inspect the before/after size bars, `% saved`, per-priority VMAF/SSIM/PSNR table, side-by-side incident vs routine frames, and the automated re-detection recall verification badge.
5. **Storage Tiering**: Enter a simulated age (e.g., `45` days) and click **Run Tiering Policy** to observe routine footage migrating from `HOT` → `COLD` while incident search remains active with a `COLD` retrieval notice.

## 5. Ethics, Privacy & Limitations

- **Assistive Detection Only**: Alerts require human operator confirmation; automated enforcement must never trigger without review.
- **Domain Shift**: Public datasets (UCF-Crime) are research benchmarks largely outside India. Accuracy under Ahmedabad conditions (nighttime lighting, monsoon rain, dust, dense junctions, camera angles) will differ and requires pilot fine-tuning with ICCC footage.
- **No Biometric Tracking**: Face recognition and cross-camera person/vehicle re-identification are intentionally excluded for privacy compliance.
- **Evidence Integrity**: P0 incident segments (±5s) are preserved untouched via stream copy (`SHA-256` hashed) and never re-compressed destructively. Retention days in `configs/tiering.yaml` are placeholders pending ICCC/legal policy.
- **Dataset Licences**: UCF-Crime and related benchmarks are non-commercial academic datasets (see `docs/DATASETS.md`). Production deployment requires licensed or authority-owned footage.
- **Known Weak Spots**: Rare classes (`stampede_crowd` absent from UCF-Crime, `accident` small sample size), small distant weapons without dedicated YOLO weights, and multi-class confusion across visually overlapping crimes (`burglary` vs `robbery` vs `stealing`).
