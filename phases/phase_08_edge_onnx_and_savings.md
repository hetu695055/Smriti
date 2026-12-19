# Phase 08 — Edge ONNX Export & City-Scale Savings Modeling

- **Project:** SMRITI (Smart Surveillance Event Detection, Priority Compression & Tiering)
- **Phase Status:** Completed
- **Date:** 2026-12-19

## 1. Objective
Enable edge-ready deployment of the dual-head video classifier via ONNX (for Jetson Orin Nano / TensorRT) and provide transparent, measurement-driven city-scale storage savings modeling.

## 2. Scope & Deliverables
- **ONNX Export Pipeline (`SMRITI/scripts/export_onnx.py`)**:
  - `export_to_onnx` loads `checkpoints/video_classifier/best.pt` via `DualHeadVideoClassifier.from_checkpoint`, exports `pixel_values` `(B, 16, 3, 224, 224)` to dual outputs (`binary_logit`, `class_logits`) with dynamic batch axes at `opset_version=17`.
  - Produces `checkpoints/video_classifier/smriti_video.onnx` (`351.2 MB` as recorded in `SMRITI/docs/RESULTS.md`).
- **Measured-Then-Extrapolated Savings Calculator (`SMRITI/scripts/savings_calc.py`)**:
  - `compute_savings_table` takes measured compression percentages (`low`, `typical`, `high`) and extrapolates TB/day, TB/year, and active retention pool savings for configurable camera fleets (default `6,500` cameras at `50 GB/cam/day`, `30`-day active pool).
  - Computes optional INR / Crore annual savings only when `--cost-per-tb-month-inr` is explicitly supplied, avoiding assumed contract pricing.

## 3. Measured Extrapolation Snapshot (`SMRITI/docs/RESULTS.md`)
- Based on `5` held-out test videos extrapolated to `6,500` cameras (illustrative `₹1,500/TB/month`):
  - **Low (`40.12%`)**: `127.33 TB/day` saved (`46,476.90 TB/year`, `₹6.876 Cr` annual pool saving)
  - **Typical (`96.05%`)**: `304.85 TB/day` saved (`111,268.86 TB/year`, `₹16.462 Cr` annual pool saving)
  - **High (`99.09%`)**: `314.49 TB/day` saved (`114,790.54 TB/year`, `₹16.983 Cr` annual pool saving)

## 4. Verification Checklist
- [x] `export_to_onnx` exports dynamic-batch ONNX graph (`opset_version=17`) with dual heads.
- [x] `compute_savings_table` labels extrapolated metrics clearly and avoids hardcoded pricing assumptions.
- [x] Artifacts and numbers match `SMRITI/docs/RESULTS.md`.
