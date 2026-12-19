# Phase 01 — Project Architecture & Video Ingestion Pipeline

- **Project:** SMRITI (Smart Surveillance Event Detection, Priority Compression & Tiering)
- **Phase Status:** Completed
- **Date:** 2026-12-19

## 1. Objective
Establish the end-to-end SMRITI project structure, configuration taxonomy, streaming video ingestion, and sliding-window frame sampling pipeline so CCTV footage of any duration can be analysed on original quality before compression.

## 2. Scope & Deliverables
- **Unified Event Taxonomy (`SMRITI/configs/labels.yaml`)**: Defines 8 unified classes (`normal`, `fight`, `robbery_theft`, `weapon_shooting`, `fire_explosion`, `accident`, `stampede_crowd`, `vandalism_arrest`) with search keywords and display colors.
- **Streaming Video Ingestion (`SMRITI/smriti/infer/windowing.py`)**: Reads uploaded `.mp4`, `.avi`, `.mkv`, `.mov`, `.webm`, and `.m4v` files in sliding 4-second windows (`16` sampled frames, `1s` stride) with constant memory footprint and motion/keyframe extraction.
- **FastAPI Upload & Job Queue (`SMRITI/smriti/api/main.py`, `SMRITI/smriti/api/jobs.py`, `SMRITI/smriti/api/db.py`)**: Streams multi-GB uploads to `storage/hot/<video_id>/original.<ext>` in 1 MB chunks, persists metadata in SQLite, and tracks background job progress/ETA.

## 3. Verification Checklist
- [x] `SMRITI/configs/labels.yaml` defines all 8 classes and keyword mappings.
- [x] `POST /videos` streams uploads to `HOT` storage and queues background analysis.
- [x] `pytest tests/test_config_and_utils.py tests/test_events_and_priority.py -q` passes (`6 passed`).
