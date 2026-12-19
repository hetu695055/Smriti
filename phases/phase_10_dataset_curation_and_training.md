# Phase 10 — Dataset Curation, Leakage Checks & Dual-Stage Training

- **Project:** SMRITI (Smart Surveillance Event Detection, Priority Compression & Tiering)
- **Phase Status:** Completed
- **Date:** 2026-12-19

## 1. Objective
Ensure leak-free dataset splitting, transparent dataset licensing, and reproducible two-stage training (supervised strong splits + MIL weak pseudo-labeling) for the dual-head video classifier.

## 2. Scope & Deliverables
- **Dataset Registry & Licence Governance (`SMRITI/docs/DATASETS.md`)**:
  - Documents verified sources and academic/non-commercial licence terms for **UCF-Crime** (primary training/eval dataset), **XD-Violence**, **CCTV-Fights**, **RWF-2000**, **ShanghaiTech / Avenue / UCSD**, and specialist object datasets (**D-Fire**, **FASDD**, **Granada/Olmos Weapon Dataset**).
- **Video-Level Stratified Splits & Leakage Verification (`SMRITI/smriti/data/prepare_ucf.py`, `SMRITI/docs/RESULTS.md`)**:
  - Filters `1,399` raw UCF-Crime MP4s down to `1,000` canonical unique MP4s (excluding `Augmented_*` and duplicate folders).
  - Splits strictly by source video ID (`seed=42`) into `train_strong` (`113` videos / `1,087` clips), `train_weak` (`810` videos, `485` high-confidence MIL clips mined from `240` videos), `val` (`29` videos / `293` clips), and untouched `test` (`48` videos / `478` clips).
  - Verifies `0` overlapping video IDs (`zero_video_id_overlap: true`) and `0` cross-split perceptual-hash (`dhash <= 2`) near-duplicates.
- **Two-Stage Training & Evaluation (`SMRITI/smriti/train/train_video.py`, `pseudo_label_weak.py`, `eval_video.py`)**:
  - `train_video_model` trains `DualHeadVideoClassifier` with CUDA AMP (`torch.amp.autocast`), `WeightedRandomSampler`, and differential backbone/head learning rates (`SMRITI/configs/train_video.yaml`).
  - Evaluates binary ROC-AUC, accuracy, F1, and 8-class macro-F1 on validation and held-out test splits.

## 3. Verification Checklist
- [x] `data/splits/leakage_report.json` confirms zero video-ID overlap and zero `dhash <= 2` duplicates.
- [x] `R3D-18` baseline (`0.7494` val AUC) and `VideoMAE-base` Stage 1 (`0.7847` val AUC) & Stage 2 MIL (`0.7851` peak val AUC, `0.8532` test clip AUC) checkpoints saved.
- [x] Dataset licences and non-commercial research constraints documented in `SMRITI/docs/DATASETS.md`.
