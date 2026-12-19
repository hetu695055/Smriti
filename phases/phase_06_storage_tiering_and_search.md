# Phase 06 — HOT/WARM/COLD Storage Tiering & Global Search

- **Project:** SMRITI (Smart Surveillance Event Detection, Priority Compression & Tiering)
- **Phase Status:** Completed
- **Date:** 2026-12-19

## 1. Objective
Implement policy-driven lifecycle tiering (`HOT` → `WARM` → `COLD`) that reduces long-term storage footprint while keeping all detected incidents searchable across every tier.

## 2. Scope & Deliverables
- **Lifecycle Tier Manager (`SMRITI/smriti/compress/tiering.py`)**:
  - `StorageTierManager` manages `storage/hot`, `storage/warm`, and `storage/cold` directories configured via `SMRITI/configs/tiering.yaml`.
  - Default prototype retention thresholds (placeholders pending ICCC/legal policy): `hot_max_hours_routine=72`, `warm_max_days_routine=30`, `cold_incident_retention_days=365`, `cold_routine_retention_days=90`.
  - `move_video_to_tier` relocates video folders across tiers without altering `P0` evidence files, and optionally re-compresses routine-only `compressed.mp4` (`recompress_routine_crf=40`) when archiving to `COLD`.
- **SQLite Global Search & Tiering API (`SMRITI/smriti/api/main.py`, `SMRITI/smriti/api/db.py`)**:
  - `GET /search?q=...` queries indexed events across `HOT`, `WARM`, and `COLD` tiers and attaches `retrieval_note` (`"Stored in COLD archive; retrieval may take longer"`) for archived `COLD` hits.
  - `GET /storage/tiers` returns per-tier video counts and storage sizes; `POST /storage/run-tiering?simulated_age_days=...` executes lifecycle transitions and updates SQLite paths.

## 3. Verification Checklist
- [x] `StorageTierManager` initializes `storage/hot`, `storage/warm`, and `storage/cold` cleanly.
- [x] `POST /storage/run-tiering` migrates eligible videos by simulated age while updating DB paths.
- [x] `GET /search` returns matching events across all tiers with explicit `COLD` retrieval notices.
