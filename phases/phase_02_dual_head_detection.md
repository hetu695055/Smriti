# Phase 02 — Dual-Head VideoMAE & YOLOv8 Specialist Detection

- **Project:** SMRITI (Smart Surveillance Event Detection, Priority Compression & Tiering)
- **Phase Status:** Completed
- **Date:** 2026-12-19

## 1. Objective
Combine spatio-temporal video classification with frame-level object specialist hooks and cross-modal score fusion so each sliding window outputs calibrated binary anomaly and 8-class event probabilities.

## 2. Scope & Deliverables
- **Dual-Head Video Classifier (`SMRITI/smriti/models/video_classifier.py`)**:
  - `DualHeadVideoClassifier` supports `videomae` (`MCG-NJU/videomae-base-finetuned-kinetics`) as well as `r3d_18` and `mc3_18` backbones.
  - Produces both `binary_logit` (normal vs abnormal) and `class_logits` (8 unified classes) from `LayerNorm`-normalized pooled features.
  - Exposes `parameter_groups(lr_backbone, lr_head)` for differential learning rates during Stage 1/Stage 2 training.
- **YOLOv8 Specialist Ensemble (`SMRITI/smriti/models/yolo_specialists.py`)**:
  - `YoloSpecialistEnsemble` runs optional fire/smoke (`fire_weights`) and weapon (`weapon_weights` or local `yolov8n.pt` COCO proxy fallback) detectors with `N`-of-`M` consecutive-frame gating (`consecutive_n=4`, `consecutive_m=8`, `conf_threshold=0.35`).
- **Cross-Modal Score Fusion (`SMRITI/smriti/models/fusion.py`)**:
  - `fuse_window_scores` merges video classifier probabilities with gated specialist detections and boosts `weapon_shooting` when `fight` and weapon detections co-occur.

## 3. Measured Benchmark Context (`SMRITI/docs/RESULTS.md`)
- Held-out test evaluation (`48` videos / `478` clips) using `VideoMAE-base` Stage 2 (`checkpoints/video_classifier/best.pt`):
  - Clip-level Binary ROC-AUC: `0.8532` (Accuracy `77.41%`, F1 `0.6115`)
  - Video-level Binary ROC-AUC: `0.8264` (Precision `89.29%`, Recall `71.43%`, F1 `0.7937`)

## 4. Verification Checklist
- [x] `DualHeadVideoClassifier` verified across `videomae` and `r3d_18` checkpoints.
- [x] `YoloSpecialistEnsemble` implements `N`-of-`M` gating with graceful offline/no-weights fallback.
- [x] `fuse_window_scores` normalizes fused class probabilities and clips binary anomaly scores to `[0, 1]`.
