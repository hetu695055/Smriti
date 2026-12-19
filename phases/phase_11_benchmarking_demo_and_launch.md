# Phase 11 — Compression Benchmarking, Demo Seeding & One-Click Launch

- **Project:** SMRITI (Smart Surveillance Event Detection, Priority Compression & Tiering)
- **Phase Status:** Completed
- **Date:** 2026-12-19

## 1. Objective
Automate reproducible end-to-end compression benchmarking across held-out surveillance videos, pre-seed demo footage into SQLite/HOT storage for instant UI exploration, and provide one-click Windows startup scripts.

## 2. Scope & Deliverables
- **Automated Compression Benchmark (`SMRITI/scripts/run_compression_bench.py`)**:
  - `run_compression_benchmark` selects `5` representative held-out scenarios from `data/splits/test_videos.csv` (long normal-only, single-incident, multi-incident, short busy accident, and pre-encoded HEVC input via `_transcode_hevc_copy`).
  - Runs `InferencePipeline`, `build_priority_map`, `compress_video_by_priority`, and `verify_compression` end-to-end, persisting outputs under `data/processed/compression_bench`.
- **Demo Database Seeding (`SMRITI/scripts/seed_demo_videos.py`)**:
  - `seed_demo_videos` populates `storage/hot` and `data/smriti.db` with `demo_burglary`, `demo_accident`, and `demo_normal` (including `events.json`, `scores.json`, `motion.json`, `keyframes.json`, `summary.json`, thumbnails, clips, and compression reports) when the database is empty.
- **One-Click Launchers & Build Targets (`SMRITI/start_smriti.bat`, `SMRITI/start_smriti.ps1`, `SMRITI/Makefile`)**:
  - Launches `uvicorn smriti.api.main:app --host 127.0.0.1 --port 8000` for immediate operator review.

## 3. Verification Checklist
- [x] `run_compression_benchmark` executed across 5 held-out test videos with `100%` re-detection recall.
- [x] `seed_demo_videos` safely skips seeding if `SmritiDB.list_videos()` is already populated.
- [x] `start_smriti.bat` and `start_smriti.ps1` provide repeatable local server startup.
