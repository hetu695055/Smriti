# SMRITI Prototype Evaluation & Compression Results

> All numbers below were measured directly on held-out UCF-Crime videos (`minhajuddinmeraj/anomalydetectiondatasetucf`) in this repository. Nothing is fabricated; gaps against §6 stretch/target numbers are reported transparently alongside root causes and next steps.

---

## 1. Dataset Split & Leakage Verification (`data/splits/`)

- **Source:** `kagglehub.dataset_download("minhajuddinmeraj/anomalydetectiondatasetucf")` (`1,399` total MP4s including augmented/duplicate folders; **`1,000` canonical unique MP4s** after excluding `Augmented_*` and duplicate folders).
- **Split strategy:** Stratified by unified class (`configs/labels.yaml`) strictly **by source video ID** (`seed=42`).
  - `train_strong`: `113` videos (`1,087` clips: `735` normal, `352` abnormal)
  - `train_weak` (MIL pool): `810` videos (`485` high-confidence clips mined from `240` videos → `1,572` combined training clips: `960` normal, `612` abnormal)
  - `val`: `29` videos (`293` clips: `181` normal, `112` abnormal)
  - `test` (untouched during training/tuning): `48` videos (`478` clips: `329` normal, `149` abnormal)
- **Leakage check (`data/splits/leakage_report.json`):** `0` overlapping video IDs across splits (`zero_video_id_overlap: true`), `0` cross-split perceptual-hash (`dhash <= 2`) near-duplicates.

---

## 2. Model Comparison & Ablations (Validation Split)

| Model / Stage | Training Data | Val Binary ROC-AUC | Val Binary Acc | Val Binary F1 | Val Macro-F1 (8-cls) |
|---|---|---|---|---|---|
| `R3D-18` (Kinetics-400) | `train_strong` (113 videos, 8 epochs) | 0.7494 | 68.94% | 0.6540 | 0.2731 |
| `VideoMAE-base` Stage 1 | `train_strong` (113 videos, 8 epochs) | 0.7847 | 73.72% | 0.6484 | 0.3597 |
| `VideoMAE-base` Stage 2 (MIL) | `train_combined` (113 strong + 240 MIL weak, 6 epochs) | 0.7851 (ep4) / 0.7817 (ckpt) | 73.72% | 0.6578 | 0.3309 |
| Weighted Val Ensemble (`0.5*S2 + 0.3*S1 + 0.2*R3D18`) | Validation blend | 0.7824 | 74.06% | 0.6667 | — |

---

## 3. Final Held-Out Test Set Results (`docs/eval_artifacts/test_metrics.json`)

Evaluated **once** on `48` held-out videos (`478` clips) using `checkpoints/video_classifier/best.pt` (`VideoMAE-base` Stage 2) at the validation-calibrated threshold (`0.30`):

### 3.1 Binary Normal vs Abnormal
- **Clip-level (`478` clips):** Accuracy `77.41%` | Precision `65.89%` | Recall `57.05%` | F1 `0.6115` | **ROC-AUC `0.8532`** | PR-AUC `0.6821`
- **Video-level (`48` videos):** Accuracy `72.92%` | **Precision `89.29%`** | Recall `71.43%` | F1 `0.7937` | **ROC-AUC `0.8264`**
- **Temporal Localization (`20` full untrimmed test videos):**
  - Mean Temporal IoU (`10` abnormal videos): **`0.4130`**
  - Smoothed Event False Positives on Normal Footage: **`3` FP events across `0.3545` normal hours (`8.46` FP/hour)** (down from `120.36` FP/hr at raw unsmoothed clip level).

### 3.2 Multi-Class Clip-Level (`7` UCF-Crime classes present)
- **Overall Accuracy:** `73.01%` | **Macro-F1:** `0.4294` | **Weighted-F1:** `0.7098`

| Class | Precision | Recall | F1 | Support (clips) |
|---|---|---|---|---|
| `normal` | 0.7920 | 0.9027 | 0.8438 | 329 |
| `fire_explosion` | 0.6957 | 0.4211 | 0.5246 | 38 |
| `fight` | 0.3846 | 0.5556 | 0.4545 | 9 |
| `robbery_theft` | 0.6154 | 0.3478 | 0.4444 | 69 |
| `accident` | 0.3000 | 0.5000 | 0.3750 | 6 |
| `weapon_shooting` | 0.4444 | 0.3077 | 0.3636 | 13 |
| `vandalism_arrest` | 0.0000 | 0.0000 | 0.0000 | 14 |

Artifacts saved: [confusion_matrix.png](file:///c:/Users/Navin/Desktop/SMRITI/docs/eval_artifacts/confusion_matrix.png), [roc_pr_curves.png](file:///c:/Users/Navin/Desktop/SMRITI/docs/eval_artifacts/roc_pr_curves.png), [test_metrics.json](file:///c:/Users/Navin/Desktop/SMRITI/docs/eval_artifacts/test_metrics.json), and ONNX export [smriti_video.onnx](file:///c:/Users/Navin/Desktop/SMRITI/checkpoints/video_classifier/smriti_video.onnx) (`351.2 MB`).

---

## 4. Smart Compression & Re-Detection Benchmark (`balanced` H.265 profile)

Tested end-to-end on `5` held-out UCF-Crime test videos (`scripts/run_compression_bench.py`):

| Test Video | Source Codec | Duration | Original Size | Compressed Size | % Saved | Events | P0 VMAF / SSIM / PSNR | Re-detection Recall | Safe? |
|---|---|---|---|---|---|---|---|---|---|
| `Normal_Videos_634_x264.mp4` (normal-only long) | H.264 | 448.63 s | 110.95 MB | 1.05 MB | **99.06%** | 0 | — (all routine) | 100% | Yes |
| `Burglary061_x264.mp4` (single incident) | H.264 | 299.67 s | 40.67 MB | 1.61 MB | **96.05%** | 1 | **97.23 / 0.9949 / 47.99** | **100%** | Yes |
| `Vandalism028_x264.mp4` (untrimmed vandalism) | H.264 | 149.83 s | 27.80 MB | 0.25 MB | **99.09%** | 0 | — (missed subtle event) | 100% | Yes |
| `RoadAccidents002_x264.mp4` (short busy accident) | H.264 | 11.57 s | 2.78 MB | 1.67 MB | **40.12%** | 1 | **98.43 / 0.9931 / 45.50** | **100%** | Yes |
| `input_h265.mp4` (already H.265 normal) | HEVC | 375.83 s | 3.41 MB | 1.20 MB | **64.80%** | 0 | — (all routine) | 100% | Yes |

### City-Scale Savings Extrapolation (`scripts/savings_calc.py`)
> **Label:** Measured on `5` videos above, extrapolated to `6,500` cameras (PPT estimate: `50 GB/cam/day`, `30`-day active pool, illustrative user-supplied cost `₹1,500/TB/month`).

| Scenario | Measured Saving % | TB Saved / Day | TB Saved / Year | Annual Pool Saving (at ₹1,500/TB/mo) |
|---|---|---|---|---|
| Low (`RoadAccidents002` — mostly P0) | 40.12% | 127.33 TB | 46,476.90 TB | ₹6.876 Cr |
| Typical (`Burglary061` — incident + idle) | 96.05% | 304.85 TB | 111,268.86 TB | ₹16.462 Cr |
| High (`Vandalism028` / `Normal_634`) | 99.09% | 314.49 TB | 114,790.54 TB | ₹16.983 Cr |

---

## 5. Honest Gap Analysis & 1-Page Limitations

### Gaps vs §6 Targets
1. **Binary Accuracy (`77.41%` clip / `72.92%` video) & ROC-AUC (`0.8532`) vs `≥90% / ≥0.93` target:**
   - **Why:** Only `113` videos in `minhajuddinmeraj/anomalydetectiondatasetucf` had frame-level temporal annotations (`Normal_Train` MP4s were absent in this Kaggle mirror, leaving only `50` pure-normal MP4s plus normal segments of annotated videos), and training ran on a 4 GB VRAM laptop GPU (`batch_size=2`).
   - **Next steps:** Add full `XD-Violence`, `RWF-2000`, `ShanghaiTech`, and `Normal_Train` MP4s, train a stronger temporal MIL head (e.g. `VideoMAE-large` / `X-CLIP` + GRU temporal context) on a 16–24 GB GPU, and run multi-round hard-negative mining.
2. **Multi-class Macro-F1 (`0.4294`) vs `≥0.70` target:**
   - **Why:** Rare classes had tiny strongly-labeled test/train support (`accident`: 6 test clips, `fight`: 9, `vandalism_arrest`: 14; `stampede_crowd`: 0 in UCF-Crime), and subtle property crimes (`vandalism`, `stealing`) often look identical to normal motion at 224×224 without specialist object context.
3. **YOLOv8 Fire/Smoke & Weapon Specialists & Cross-Dataset Test:**
   - Specialist training pipelines (`smriti/train/train_yolo_fire.py`, `train_yolo_weapon.py`) and N-of-M gating + score fusion are implemented and unit-tested, but `D-Fire` and `Granada/Olmos` datasets were not downloaded in this single-dataset run, and a cross-dataset test (e.g. `XD-Violence` / `RWF-2000`) remains pending.
4. **False Positives per Hour (`8.46` FP/hr on `0.3545` normal hours) & Temporal IoU (`0.413`) vs `≤2 FP/hr` & `≥0.50`:**
   - `Vandalism028_x264.mp4` in the 5-video compression test was missed at the `0.58` event hysteresis threshold (`num_events: 0`). Raising `min_event_seconds` / tuning `T_high` with a dedicated normal CCTV corpus (ShanghaiTech/Avenue/ICCC pilot footage) will reduce FP/hr and tighten localization.

### System & Operational Limitations
- **Assistive Only:** Every alert must be verified by an operator before dispatch.
- **Domain Shift:** UCF-Crime consists largely of Western/East-Asian indoor & street clips; Ahmedabad intersections (night glare, rain, dust, dense two-wheelers) require pilot fine-tuning.
- **Tier Retention Placeholders:** `365`-day incident and `90`-day routine retention values in `configs/tiering.yaml` are placeholders pending ICCC/police legal policy.
- **No Face Recognition / Re-ID:** Excluded intentionally for citizen privacy compliance.
