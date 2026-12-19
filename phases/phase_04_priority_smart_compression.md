# Phase 04 — Priority-Based Smart Compression (H.265)

- **Project:** SMRITI (Smart Surveillance Event Detection, Priority Compression & Tiering)
- **Phase Status:** Completed
- **Date:** 2026-12-19

## 1. Objective
Scale video bitrate and frame rate dynamically by scene priority (`P0`–`P3`) without deleting any footage, while preserving untouched `SHA-256`-hashed `P0` incident evidence clips.

## 2. Scope & Deliverables
- **Gap-Free Priority Map (`SMRITI/smriti/compress/priority_map.py`)**:
  - `build_priority_map` assigns every second of `[0, duration]` to `P0` (detected incident ±`5.0s` safety margin), `P1` (elevated score `>= 0.28`, `4.0s` neighbor halo, or missing-analysis safety fallback), `P2` (routine active motion `>= 0.035`), or `P3` (routine idle).
  - Keyframe snapping (`_snap_to_keyframe_left` / `_snap_to_keyframe_right`) expands higher-priority segments and never shrinks `P0`.
- **Per-Segment H.265 Encoder & Evidence Preservation (`SMRITI/smriti/compress/encoder.py`)**:
  - `compress_video_by_priority` supports `safe`, `balanced`, and `aggressive` profiles defined in `SMRITI/configs/compress.yaml` using `libx265` (CPU) or `hevc_nvenc` (GPU).
  - For every `P0` segment, writes an untouched stream-copied clip (`p0_evidence/evidence_*.mp4`) with `sha256_file` verification before concatenating segments into the output MP4.

## 3. Measured Savings (`SMRITI/docs/RESULTS.md`)
- Tested end-to-end with the `balanced` H.265 profile on `5` held-out UCF-Crime test videos:
  - `Normal_Videos_634_x264.mp4`: `110.95 MB` → `1.05 MB` (**`99.06%` saved**)
  - `Burglary061_x264.mp4`: `40.67 MB` → `1.61 MB` (**`96.05%` saved**)
  - `RoadAccidents002_x264.mp4`: `2.78 MB` → `1.67 MB` (**`40.12%` saved**)

## 4. Verification Checklist
- [x] `build_priority_map` produces contiguous segments with no gaps and respects `P0` safety margins.
- [x] `compress_video_by_priority` preserves `SHA-256`-hashed `P0` evidence clips via stream copy.
- [x] `safe`, `balanced`, and `aggressive` profiles load cleanly from `SMRITI/configs/compress.yaml`.
