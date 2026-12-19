# Phase 03 — Temporal Smoothing, Hysteresis & Event Builder

- **Project:** SMRITI (Smart Surveillance Event Detection, Priority Compression & Tiering)
- **Phase Status:** Completed
- **Date:** 2026-12-19

## 1. Objective
Transform noisy per-window anomaly probabilities into clean, operator-ready timestamped incidents with thumbnails, keywords, confidence scores, and playable `.mp4` evidence clips.

## 2. Scope & Deliverables
- **Median Score Smoothing (`SMRITI/smriti/infer/events.py`)**:
  - `median_smooth(scores, kernel_size=5)` applies edge-padded median filtering across sliding-window binary scores to suppress single-window false spikes.
- **Hysteresis State Machine & Interval Merging (`build_events`)**:
  - Activates an event when smoothed score reaches `t_high=0.58` and closes only after staying below `t_low=0.38` for `min_gap_seconds=2.0`.
  - Merges adjacent spans within `merge_gap_seconds=3.0` and discards sub-threshold blips shorter than `min_event_seconds=2.0`.
  - Emits `DetectedEvent` records (`id`, `start`, `end`, `start_hms`, `end_hms`, `label`, `keywords`, `confidence`, `secondary_labels`, `thumbnail`, `clip`) plus per-second anomaly scores (`scores.json`).
- **Evidence Clip & Thumbnail Extraction (`SMRITI/smriti/infer/pipeline.py`)**:
  - `cut_event_thumbnail_and_clip` captures a midpoint JPEG thumbnail via OpenCV and cuts a padded H.264 `.mp4` clip (`+faststart`, `padding_sec=2.0`) via FFmpeg for instant browser playback.

## 3. Measured Impact (`SMRITI/docs/RESULTS.md`)
- Smoothed event false positives on held-out normal footage dropped from `120.36` FP/hr (raw unsmoothed clip level) to `8.46` FP/hr (`3` FP events across `0.3545` normal hours), with mean temporal IoU `0.4130` on untrimmed abnormal test videos.

## 4. Verification Checklist
- [x] `median_smooth` and `build_events` hysteresis & merging logic verified in `tests/test_events_and_priority.py`.
- [x] `cut_event_thumbnail_and_clip` outputs browser-ready `+faststart` MP4 clips and JPEG thumbnails.
- [x] Per-second anomaly scores exported for downstream priority mapping.
