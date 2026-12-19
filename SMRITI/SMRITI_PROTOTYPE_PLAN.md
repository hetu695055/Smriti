# SMRITI Prototype: Build Plan for the AI Coding Agent

> **Version 2:** Smart compression and storage tiering are now a **core module** (Phase 9), as explained in the PDF ("Detect → Compress → Search", "Incidents full quality, routine footage compressed", "HOT → WARM → COLD by priority"). They are no longer an optional bonus.

> **How to use this file:** Give this whole file to the agent as the task brief. The agent should work through the phases in order, finish each phase's "Done when" checklist, and report real measured numbers. It must never invent or guess results.

---

## 0. Goal

Build a working prototype of **SMRITI** (SEVA First Innovation Challenge 2026, PS000022): a smart-CCTV tool that reviews video and tells you where the incidents are.

**Core user story**

1. The user uploads a video of **any length**: 10 seconds, 2 hours, or longer.
2. The system scans the whole video.
3. It returns every **abnormal event** with:
   - **start time → end time** (e.g. `00:12:40 → 00:13:15`)
   - **event label and keywords** (fire, robbery, fight, accident, weapon, stampede, explosion, etc.)
   - **confidence score**
   - a **thumbnail** and a **playable clip** for each event
4. The user clicks an event and the video jumps to that moment. The user can also search or filter by keyword ("fire", "fight").
5. **(Core, from the PPT)** After analysis, the system **compresses smartly**:
   - abnormal events (plus a safety margin) stay at **original / near-original quality**
   - routine footage is compressed **harder, in proportion to how boring it is** (idle scene > normal activity)
   - the user sees a **compression report**: original size, new size, % saved, and proof that incident quality was kept
6. **(Core, from the PPT)** Processed footage is assigned to **HOT / WARM / COLD storage tiers** by priority, and search still works across all tiers.

---

## 1. Key points from the PPT

| PPT claim | What the prototype must show |
|---|---|
| AI separates normal from abnormal in real time | Binary + multi-class detector with measured accuracy |
| Abnormal classes: Fight, Accident, Robbery, Fire, Stampede, Weapon | Label set covering these, plus Explosion/Assault/Arson from datasets |
| AI analyses every frame **before** compression | Analysis always runs on the original footage, never on already-compressed video |
| Routine footage compressed, incidents kept full quality | Core module: priority-based dynamic compression (H.265, dynamic QP) with a measured storage-saving report |
| HOT → WARM → COLD by priority | Tiering engine with retention policy (simulated as folders in the prototype) |
| ₹1–3.5 Cr estimated yearly storage saving | Savings calculator driven by **measured** saving % from the prototype, not by assumption |
| Search by event, place, time, returning a clip in <30 s | Searchable index over detected events with an instant clip |
| Open source, edge-ready (Jetson Orin Nano, TensorRT) | Use open-source models. Keep the model exportable to ONNX/TensorRT |
| Roadmap target: classifier >85% accuracy | The prototype target is higher (see §6) |

**Out of scope for the prototype:** cross-camera tracking of a person or vehicle, number-plate reading, face recognition. The PPT also lists these as a later phase because of privacy requirements.

---

## 2. Be honest about "90%+ accuracy"

The agent must read this section before training anything.

- "Accuracy" means different things. Always report **all** of: accuracy, precision, recall, F1 and ROC-AUC. Report per-class results as well as overall.
- On real surveillance video, **12–13-class classification** (e.g. UCF-Crime) is very hard. Published results on the full class set are far below 90%. Frame-level anomaly detection AUC on UCF-Crime is typically reported in the mid-to-high 80s.
- 90%+ is realistic for:
  1. **Binary normal vs abnormal** on a clip level, with a good pretrained video model and merged datasets.
  2. **Narrower, well-defined classes**: fight/violence, fire/smoke, weapon, road accident. Specialist models do better here than one big model.
- Some Kaggle datasets (e.g. Real Life Violence Situations) give 95–99% numbers that are inflated by near-duplicate clips across train/test. **Do not trust or report those numbers.**

**Rules to keep results honest**

1. Split by **source video / camera / scene**, never by random frame or clip. Clips from the same video must not appear in both train and test.
2. Keep a **held-out test set** that is never used for tuning. Touch it once at the end.
3. Tune thresholds only on the validation set.
4. Include a **cross-dataset test**: train on dataset A, test on dataset B. Report it separately because it shows real-world generalisation.
5. Report the numbers that come out. If a target is missed, say so and list what was tried.

---

## 3. System architecture

```
Upload (any length)
   │
   ▼
[Job queue]  → video saved to disk, job id returned immediately
   │
   ▼
[Decoder]  FFmpeg streams frames; the video is never loaded fully into RAM
   │
   ▼
[Windowing] 4 s windows, 1 s stride (16 frames sampled per window)
   │
   ├──► [Video classifier]  VideoMAE / X-CLIP / SlowFast → class probabilities per window
   ├──► [Fire/Smoke detector] YOLOv8 on sampled frames
   └──► [Weapon detector]     YOLOv8 on sampled frames
   │
   ▼
[Fusion + temporal smoothing] combine scores, median/EMA filter, hysteresis threshold
   │
   ▼
[Event builder] merge adjacent positive windows → events (start, end, label, keywords, confidence)
   │
   ▼
[Priority map] per-second priority: P0 incident / P1 uncertain / P2 routine-active / P3 idle
   │
   ▼
[Smart compressor] H.265, quality chosen per segment (dynamic QP); P0 kept original
   │
   ▼
[Verifier] size report + VMAF on incidents + re-run detector on compressed output
   │
   ▼
[Tier manager] HOT (incidents + recent) → WARM (compressed routine) → COLD (archive), by policy
   │
   ▼
[Outputs] events.json + thumbnails + clips + compression report + SQLite index
   │
   ▼
[Web UI] player + clickable timeline + event list + keyword search + compression report + storage tiers
```

### Why this design

- **Analyse first, compress second**: detection runs on the original-quality stream. Compression then uses the detection results (a per-second priority map) to decide how hard each part can be squeezed. This is exactly the PPT's order: "AI analyses every frame before compression."
- **Sliding windows** make any length work. A 3-hour video is just more windows, processed in a loop with constant memory.
- **Two-level detection**: a general video model for actions (fight, assault, robbery, accident, stampede, vandalism, etc.) plus **YOLOv8 specialists** for objects (fire, smoke, weapons) that a video model often misses.
- **Hysteresis + smoothing** removes flicker so the output is one clean event ("12:40 → 13:15") and not 35 separate one-second hits.

---

## 4. Tech stack (all open source)

| Layer | Choice |
|---|---|
| Language | Python 3.10+ |
| Deep learning | PyTorch, HuggingFace `transformers`, `pytorchvideo` or `decord` |
| Video backbone (primary) | **VideoMAE** (Kinetics-pretrained, fine-tuned). Alternatives to compare: **X-CLIP**, **SlowFast R50** (matches the PPT), **TimeSformer** |
| Object detectors | **Ultralytics YOLOv8** (fire/smoke, weapon) |
| Video I/O | FFmpeg, `decord`/OpenCV |
| Compression | FFmpeg with **libx265** (best efficiency) and **hevc_nvenc** (fast, if NVIDIA GPU), `ffprobe` for keyframes, **VMAF** (`libvmaf`) + SSIM/PSNR for quality checks |
| Backend | FastAPI + background worker (Celery/RQ, or a simple thread pool for the prototype) |
| Storage/index | SQLite for the prototype (can be swapped for PostgreSQL + Elasticsearch as in the PPT) |
| Frontend | React + Vite (or a single-page HTML + JS if faster), HTML5 video player, timeline component |
| Experiment tracking | Weights & Biases or TensorBoard |
| Export | ONNX, then TensorRT INT8 later (documented, not required for this prototype) |

**Training hardware assumption:** a single GPU with 16–24 GB (Kaggle/Colab/Lightning or a local RTX). Use mixed precision (`fp16`/`bf16`), gradient accumulation, and gradient checkpointing if memory is tight.

---

## 5. Datasets

> The agent must **verify each dataset's current download link and licence** before using it and record both in `docs/DATASETS.md`. Many are research-only, so note this in the project README. If a link is dead, find the official mirror (Kaggle, HuggingFace, project page) and record it.

### 5.1 Anomaly / crime in surveillance video (core)

| Dataset | What it gives | Notes |
|---|---|---|
| **UCF-Crime** | ~1,900 untrimmed real CCTV videos, ~128 h. 13 crime classes: Abuse, Arrest, Arson, Assault, Burglary, Explosion, Fighting, Road Accidents, Robbery, Shooting, Shoplifting, Stealing, Vandalism, plus Normal | Best match for this project. Has temporal annotations for the test set. Class balance is poor |
| **XD-Violence** | ~4,700 videos, ~217 h, 6 classes: Abuse, Car accident, Explosion, Fighting, Riot, Shooting (+ Normal) | Mixes movies and real footage. Good for the riot/crowd and accident classes |
| **CCTV-Fights** | ~1,000 real CCTV fight videos with fight timestamps | Real surveillance footage, good for fights |
| **RWF-2000** | 2,000 surveillance-style clips, fight vs non-fight | Standard fight benchmark |
| **NWPU Campus** | Campus anomaly dataset, many scenes and anomaly types | Useful for scene diversity |
| **ShanghaiTech Campus, CUHK Avenue, UCSD Ped1/Ped2** | Small, fixed-camera anomaly datasets | Optional extra normal footage and testing |

### 5.2 Fire and smoke

| Dataset | Notes |
|---|---|
| **D-Fire** | Image dataset for fire and smoke, YOLO-format labels. Strong starting point |
| **FASDD** (Flame and Smoke Detection Dataset) | Large, multi-source |
| Roboflow Universe fire/smoke sets | Many sets; check licence and label quality before use |
| UCF-Crime *Arson*, *Explosion* classes | For video-level fire and explosion events |

### 5.3 Weapons

| Dataset | Notes |
|---|---|
| Granada/Olmos weapon (handgun) detection dataset | Used in published weapon-detection work |
| Roboflow Universe weapon/gun/knife sets | Check licence and annotation quality |
| UCF-Crime *Shooting* class | Video-level evidence |

### 5.4 Road accidents / traffic

| Dataset | Notes |
|---|---|
| **CADP** (Car Accident Detection and Prediction) | Real CCTV accident clips |
| **DoTA** / **TAD** (traffic anomaly datasets) | Dashcam and traffic-camera anomalies |
| UCF-Crime *Road Accidents*, XD-Violence *Car accident* | Already in the core sets |

### 5.5 Crowd / stampede

| Dataset | Notes |
|---|---|
| UMN crowd escape, Violent-Flows, XD-Violence *Riot* | Small, but the only practical public sources for crowd panic. **Expect weaker accuracy here.** Say so in the report |

### 5.6 Normal (negative) footage

Real normal footage matters a lot. A model that never saw ordinary traffic, people walking, shops and parked cars will raise false alarms. Use:
- the Normal videos from UCF-Crime and XD-Violence
- ShanghaiTech, Avenue and UCSD
- additional public CCTV-style traffic and street videos
- **Ask the team** whether any footage from the pilot (ICCC) can be used. This is the best source of Ahmedabad-style data. Privacy rules apply (see §11).

### 5.7 Unified label set

Map all sources into one taxonomy in `configs/labels.yaml`:

```
normal
fight            (Fighting, Assault, Abuse, Riot-violence)
robbery_theft    (Robbery, Burglary, Stealing, Shoplifting)
weapon_shooting  (Shooting, weapon detections)
fire_explosion   (Arson, Explosion, fire/smoke detections)
accident         (Road Accidents, Car accident)
stampede_crowd   (Riot/crowd panic)
vandalism_arrest (Vandalism, Arrest)    # may be merged or dropped if too weak
```

Each class carries **keywords** shown to the user, e.g. `fight → ["fight", "assault", "violence"]`, `robbery_theft → ["robbery", "theft", "burglary"]`.

---

## 6. Targets

| Task | Metric | Target | Stretch |
|---|---|---|---|
| Normal vs abnormal (clip level, held-out videos) | Accuracy / F1 | **≥ 90%** | 93–95% |
| Normal vs abnormal | ROC-AUC | ≥ 0.93 | ≥ 0.96 |
| Fire / smoke detection (YOLOv8) | mAP@0.5 | ≥ 0.80 | 0.88 |
| Weapon detection (YOLOv8) | mAP@0.5 | ≥ 0.75 | 0.85 |
| Fight classification | Accuracy | ≥ 90% | 94% |
| Multi-class event type (7 classes, on events flagged abnormal) | Macro-F1 | ≥ 0.70 (report honestly) | 0.80 |
| False alarms on normal video | False positives per hour | ≤ 2 per hour | ≤ 1 |
| Timestamp quality | Temporal IoU of detected vs labelled events | ≥ 0.5 | 0.6 |
| Speed | Processing time vs video length | ≥ 2× real-time on GPU | 5× |
| Storage reduction on mostly-normal CCTV (vs the same video stored uniformly in its original codec) | % smaller | ≥ 50% | ≥ 70% |
| Incident segment quality after compression | Byte-identical (stream copy), or VMAF vs original | identical, or VMAF ≥ 95 | identical |
| Detector still works on compressed footage | Event recall when re-run on compressed output vs original | ≥ 98% | 100% |
| Compression speed | Encoding time vs video length | ≥ 1× real-time | 3× |

> Savings depend heavily on how much of the footage is idle and on the source codec. A video that is already H.265 and full of activity will save much less. Report the result **per video** and never present one best-case number as typical.

If multi-class macro-F1 stays well below 90%, that is **expected** on real data. The project should say so clearly and not hide it. The 90%+ target applies to the normal/abnormal decision and to the specialist classes.

---

## 7. Phased plan

### Phase 1: Project setup (Day 1)

- Create the repo structure:
  ```
  smriti/
    configs/            labels.yaml, train_*.yaml, infer.yaml
    data/               raw/, processed/, splits/   (gitignored)
    docs/               DATASETS.md, RESULTS.md
    smriti/
      data/             download, preprocess, dataset classes, augmentations
      models/           video classifier, yolo wrappers, fusion
      train/            train_video.py, train_yolo_fire.py, train_yolo_weapon.py
      infer/            pipeline.py, windowing.py, events.py
      compress/         dynamic_compress.py
      api/              main.py (FastAPI), jobs.py, db.py
    web/                frontend
    scripts/            run_eval.sh, export_onnx.py
    tests/
    README.md
    requirements.txt
  ```
- Set up the environment, pin dependencies, write a `Makefile`.
- Set up experiment tracking and a fixed random seed.

**Done when:** `make setup` works on a clean machine and `pytest` runs.

### Phase 2: Data collection and preparation (Days 2–5)

1. Write `download_*.py` scripts per dataset (or clear manual instructions if a licence needs a login). Record links and licences in `docs/DATASETS.md`.
2. Convert all videos to a common format with FFmpeg: e.g. H.264, max 480p short side, 25 fps, so that training matches inference.
3. Build **clip-level annotations**:
   - UCF-Crime: use the temporal annotations for test videos. For training videos, use video-level labels with the weak-supervision approach in Phase 3 (see below).
   - XD-Violence, CCTV-Fights: use the provided timestamps/labels.
   - Cut 4-second clips (16 frames) from abnormal intervals; cut normal clips from normal videos and from the normal parts of abnormal videos.
4. Build **splits by video** (train 70 / val 15 / test 15), stratified by class. Save split files to `data/splits/` and **commit them** so results are reproducible.
5. Check for **duplicates and leakage** (perceptual hash across splits). Remove them.
6. Write a dataset report: counts per class, hours, resolution, source, plus class-imbalance figures.

**Done when:** `docs/DATASETS.md` is complete, splits exist, and a leakage check passes.

### Phase 3: Train the video classifier (Days 5–10)

**Baseline:** fine-tune a Kinetics-pretrained **VideoMAE** (base) on the unified labels.

- Input: 16 frames, 224×224, sampled uniformly over a 4 s clip.
- Loss: cross-entropy with **class weights** or **focal loss**. Use a balanced sampler.
- Optimiser: AdamW, lr ~1e-4 head / 1e-5 backbone with layer-wise decay, cosine schedule, warm-up, label smoothing 0.1.
- Mixed precision, gradient accumulation, early stopping on validation macro-F1.
- Train two heads: **(a) binary normal/abnormal** and **(b) multi-class**, sharing the backbone.

**Weakly-labelled long videos (UCF-Crime train):** a video is only labelled "contains crime" without timestamps. Use multiple-instance learning (e.g. top-k segment scoring, as in standard UCF-Crime papers) or pseudo-label with the baseline model and keep only high-confidence windows. Document which you used.

**Comparisons (keep the best, report all):** VideoMAE vs X-CLIP vs SlowFast R50 (the PPT's model). Keep a table in `docs/RESULTS.md`.

**Done when:** the binary classifier reaches ≥ 90% on the validation split and the results table is filled in.

### Phase 4: Train the specialist detectors (Days 8–11, parallel)

- **Fire/smoke:** fine-tune YOLOv8s/m on D-Fire (+ FASDD). Add hard negatives (sunsets, red lights, vehicle brake lights, orange clothing, steam).
- **Weapon:** fine-tune YOLOv8s/m on the weapon datasets. Add hard negatives (phones, tools, umbrellas, bags). Check class balance and annotation quality.
- Augment for CCTV conditions (see Phase 5). Report mAP, PR curves and false positives per hour on normal footage.
- A fire/weapon detection is only "an event" when it appears in **N out of M consecutive frames** (e.g. 4 of 8) to avoid single-frame false alarms.

**Done when:** both detectors meet their §6 targets on held-out data.

### Phase 5: Raise accuracy (Days 10–14)

Apply these, one at a time, and record the gain from each ablation:

1. **CCTV-style augmentation:** random down-scaling, blur, H.264/H.265 re-compression artifacts, night-time brightness and noise, low frame rates, horizontal flip, random crop and colour jitter. Test data should include these too.
2. **Hard-negative mining:** find normal clips the model flags as abnormal, add them to training, retrain. This is the single biggest false-alarm fixer.
3. **Merge datasets** to widen scene variety. Check that no single source dominates.
4. **Longer fine-tuning with a stronger backbone** (VideoMAE-large or VideoMAE-v2 if the GPU allows).
5. **Two-stage inference:** Stage 1 binary gate (high recall), Stage 2 multi-class (high precision) on windows that pass Stage 1.
6. **Ensembling** (VideoMAE + X-CLIP/SlowFast) and **test-time augmentation** (flip + 2 temporal offsets).
7. **Temporal context:** feed the scores of neighbouring windows into a small temporal model (1D conv or GRU) before the final decision.
8. **Calibration:** temperature scaling, then pick per-class thresholds on the validation set to hit a target precision (e.g. 90%) and see what recall results.
9. **Fusion** of the video model with the YOLO detectors (e.g. a weapon detected + a fight window → raise the robbery/weapon score).

**Done when:** `docs/RESULTS.md` has an ablation table and the final numbers on the **test** set (touched once).

### Phase 6: Inference pipeline for any-length video (Days 12–15)

`smriti/infer/pipeline.py`:

1. Probe the video with `ffprobe` (duration, fps, resolution).
2. Stream-decode with FFmpeg/decord. Slide a 4 s window with 1 s stride, sampling 16 frames per window. Process windows in **batches**. Memory use must stay flat whatever the video length.
3. For each window get: binary score, class probabilities, YOLO fire/weapon hits.
4. **Smooth** scores (median filter, ~5 windows) and apply **hysteresis**: start an event when score > `T_high`, end it when score < `T_low` for ≥ `min_gap` seconds.
5. **Merge** events closer than ~3 s apart and **drop** events shorter than ~2 s.
6. For each event, produce:
   ```json
   {
     "id": "evt_0003",
     "start": 760.0, "end": 795.0,
     "start_hms": "00:12:40", "end_hms": "00:13:15",
     "label": "fight",
     "keywords": ["fight", "assault", "violence"],
     "confidence": 0.93,
     "secondary_labels": [{"label": "weapon_shooting", "confidence": 0.31}],
     "thumbnail": "thumbs/evt_0003.jpg",
     "clip": "clips/evt_0003.mp4"
   }
   ```
7. Save `events.json` and cut clips with `ffmpeg -ss … -to … -c copy` (re-encode if the keyframes don't align). Add 2 s padding on each side.
8. Report progress (percentage and ETA) to the API while processing.
9. Also save, for the compression stage: `scores.json` (per-second abnormal score), `motion.json` (per-second motion level from frame differencing or optical flow, used to separate "routine-active" from "idle"), and `keyframes.json` (keyframe timestamps from `ffprobe`, used to cut segments cleanly).

**Done when:** a 2-hour test video processes without running out of memory and in less than real-time on GPU, and events match labelled timestamps (temporal IoU ≥ 0.5 target).

### Phase 7: Backend API (Days 14–16)

FastAPI endpoints:

| Method | Path | Purpose |
|---|---|---|
| POST | `/videos` | Upload a video (chunked/streaming upload for large files). Returns `job_id` |
| GET | `/jobs/{id}` | Status, progress %, ETA |
| GET | `/videos/{id}/events` | Event list (filter with `?label=fire&min_conf=0.6`) |
| GET | `/search?q=fire` | Keyword search across all processed videos |
| GET | `/videos/{id}/stream` | Video playback with HTTP range support |
| GET | `/events/{id}/clip` | Event clip download |
| GET | `/videos/{id}/report` | Summary: counts per class, total abnormal duration, compression savings |
| POST | `/videos/{id}/compress` | Run smart compression (options: `encoder=x265|nvenc`, `profile=balanced|aggressive|safe`) |
| GET | `/videos/{id}/compression-report` | Sizes, % saved, bitrate per priority, VMAF/SSIM, re-detection result |
| GET | `/videos/{id}/compressed` | Download or stream the compressed video |
| GET | `/storage/tiers` | What sits in HOT / WARM / COLD, with sizes |
| POST | `/storage/run-tiering` | Run the tier policy now (moves files, updates the index) |

Requirements: process jobs in the background, handle files of several GB, validate file types, delete temp files, and don't block the server during inference.

### Phase 8: Frontend (Days 15–18)

- Upload page with a progress bar (upload, then analysis).
- **Player page**:
  - HTML5 video player
  - **timeline bar under the video** with coloured segments per event type (red = fire, orange = fight, etc.) and a hover tooltip
  - clicking a segment or list item seeks the player to the event start
  - event list with time range, label chips, keywords, confidence, thumbnail
  - filters by label and confidence slider
  - keyword search box
- **Compression tab**:
  - before/after size bars and **% saved**
  - the timeline coloured by priority (P0–P3) with the bitrate/quality used for each part
  - a **side-by-side frame viewer**: original vs compressed, for one incident frame (should look identical) and one routine frame (may look softer)
  - download button for the compressed video
  - **Storage tiers** panel: how much is in HOT / WARM / COLD
- Summary card: "N incidents found in H:MM:SS of footage. Abnormal time: X%."
- A visible **"AI-generated, needs human review"** notice (see §11).

### Phase 9: Smart compression and storage tiering (CORE, Days 16–21)

This is the "Compress" step and the "Tier storage" step of the PPT. Code lives in `smriti/compress/` (`priority_map.py`, `encoder.py`, `verify.py`, `tiering.py`) and `scripts/savings_calc.py`.

#### 9.1 Principle

**Never delete footage. Change only its quality.** Every second of time stays in the output. Incidents keep full quality, routine parts get smaller, and timestamps stay identical to the original, so search and clip export keep working.

#### 9.2 Priority levels

| Priority | What it is | Treatment |
|---|---|---|
| **P0 Incident** | Detected abnormal event **plus 5 s before and 5 s after** (safety margin) | **Keep original**: stream copy (`-c copy`, byte-identical) when cut on keyframes; otherwise H.265 at CRF 18 or lower |
| **P1 Uncertain** | Scores close to the threshold, single-frame YOLO hits, or windows next to an incident | H.265, CRF 24–26, original fps and resolution |
| **P2 Routine, active** | Normal, but with people or vehicles moving (`motion.json` above a threshold) | H.265, CRF 30–32 |
| **P3 Routine, idle** | Normal and nearly static (empty street, parked cars, empty corridor) | H.265, CRF 34–38. Optional: reduce to 5–10 fps and downscale. Heaviest compression |

All CRF values are **starting points**. Tune them on the validation videos and record the final values in `configs/compress.yaml`. Provide three profiles: `safe` (lighter), `balanced` (default), `aggressive` (heavier).

> **Real system note (document, don't build):** with live RTSP the system keeps a rolling 10 s buffer in memory, so the lead-up to an incident can still be saved at full quality. In the prototype this is simulated by the 5 s pre-roll padding.

#### 9.3 Steps

1. **Analyse on the original.** The Phase 6 pipeline produces `events.json`, `scores.json`, `motion.json`, `keyframes.json`.
2. **Build the priority map** (`priority_map.json`): a list of `{start, end, priority, reason}` covering the whole video with no gaps. Snap boundaries to keyframes, always snapping **towards the higher-quality side** (incident segments get slightly longer, never shorter).
3. **Encode per segment.** Cut the video at those boundaries and encode each segment with its profile. For the encoder, use libx265 for best efficiency or hevc_nvenc for speed (flag `--encoder`). *Optional single-pass variant:* x265 `zones` to vary quality by frame range inside one encode. Check which zone options the installed x265 version supports, and fall back to per-segment encoding if needed.
4. **Join** the segments with the FFmpeg concat demuxer (`-c copy`) into one playable file. Preserve original timestamps. Write `segments_manifest.json` with each segment's file, priority, original time range, size and SHA-256 hash.
5. **Verify** (`verify.py`):
   - total size vs original, and bitrate per priority level
   - **P0 segments:** byte-identical, or VMAF vs original ≥ 95 (also report SSIM and PSNR)
   - P2/P3 segments: report VMAF/SSIM too. They are *expected* to be lower. Show the numbers honestly.
   - **Re-detection test:** run the full detector on the **compressed** video and compare with the original's events. Report event-level recall, any missed events, and any new false alarms.
6. **Write `compression_report.json`**: original size, compressed size, % saved, per-priority breakdown (seconds, size, bitrate), quality scores, re-detection result, encoder and profile used, encoding time.

#### 9.4 Safety rules (compression must never hurt evidence)

- If analysis fails, crashes or is low-confidence for a segment, **keep it at P1 or original quality**. Never compress an uncertain segment heavily.
- Each camera can have a `min_quality` and a `never_compress` flag in the config.
- Incident segments are stored **untouched** with SHA-256 hashes recorded in the database, so they can be shown to be unmodified.
- If the re-detection test finds a missed event, the report must flag it in red, and the profile should be reported as "too aggressive for this video".

#### 9.5 Storage tiering (HOT → WARM → COLD)

Simulate the three tiers as folders (`storage/hot`, `storage/warm`, `storage/cold`) behind a small storage-manager class, so a real SSD / HDD / object-store backend can be swapped in later. Policy in `configs/tiering.yaml`, for example:

```yaml
tiers:
  hot:
    keeps: [all_incidents, last_72h_everything]
    description: fast storage, instant search and playback
  warm:
    keeps: [routine_compressed_day3_to_day30, incidents]
    description: cheaper storage, slightly slower
  cold:
    keeps: [incidents_long_term, routine_recompressed_or_deleted_after_retention]
    incident_retention_days: 365      # placeholder, ICCC/legal policy decides
    routine_retention_days: 90        # placeholder, ICCC/legal policy decides
    retrieval_delay_note: "Archive retrieval can take longer"
```

**All retention numbers above are placeholders.** Mark them clearly as such. The real values must come from the authorities (ICCC, legal and police requirements).

`tiering.py` must:
- move files between tiers based on age and priority, and update the database location
- keep the search index valid: events are found whichever tier the clip is in, with a visible "stored in COLD, retrieval may take longer" label
- optionally re-compress routine footage harder when it moves to COLD
- never move or alter a P0 segment's content, only its location

#### 9.6 Savings calculator

`scripts/savings_calc.py` turns **measured** results into a city-scale estimate. Inputs:

- number of cameras (default 6,500, from the PPT)
- GB per camera per day (default 50, the PPT's own estimate, flagged as an estimate)
- **measured** saving % from the prototype experiments (low / typical / high across the test videos)
- retention days per tier
- storage cost per TB per month (**supplied by the user**, since it depends on the actual storage contract; don't invent a price)

Output: TB saved per day and per year, and the rupee saving, as a **sensitivity table**. Label it "measured on N videos, extrapolated to Ahmedabad". The PPT's ₹1–3.5 Cr figure stays an estimate until this table supports it. If the measured results don't support it, update the slide.

#### 9.7 Test videos for compression

Use long, mostly-uneventful footage: untrimmed UCF-Crime videos, ShanghaiTech/Avenue/UCSD normal footage, and any long fixed-camera traffic or street video with a clear licence. Include:
- one video with several incidents
- one video with **no** incident (should compress the most)
- one very busy video (should compress the least)
- one already-H.265 video (to show the smaller gain honestly)

**Done when:**
- `POST /videos/{id}/compress` works end to end
- the compression report shows measured sizes for at least 5 videos
- incident segments verified identical or VMAF ≥ 95
- re-detection recall ≥ 98% (or the gap is reported)
- tiering moves files correctly and search still works across tiers
- `savings_calc.py` produces a sensitivity table

### Phase 10: Evaluation, docs and demo (Days 20–22)

- Run the final evaluation script on the untouched test set. Save the confusion matrix, per-class table, PR/ROC curves, false positives per hour, and temporal IoU.
- Run the compression experiments from §9.7 and add a **compression results table** (one row per video: duration, original size, compressed size, % saved, incident VMAF, re-detection recall) to `docs/RESULTS.md`.
- Test on **at least 5 videos the model has never seen**, including long ones (≥ 30 min) and one with no incident at all. Record every miss and false alarm honestly.
- Write `README.md` (setup, run, demo), `docs/RESULTS.md`, and a 1-page "Limitations" section.
- Prepare a demo video script: upload → processing → timeline → click event → keyword search → compression report.

---

## 8. Acceptance checklist

- [ ] Upload any video and get abnormal events with start/end timestamps and keywords
- [ ] Works on a ≥ 1 hour video with flat memory use
- [ ] Binary normal/abnormal accuracy ≥ 90% on a **video-level held-out** test set
- [ ] Fire/smoke and weapon detectors meet their targets, or the gap is reported honestly
- [ ] Per-class table, confusion matrix, false alarms per hour all published
- [ ] Cross-dataset result reported
- [ ] Timeline UI with click-to-seek and keyword search works
- [ ] Smart compression works: incidents kept at original/near-original quality, routine footage compressed, no footage deleted
- [ ] Measured storage saving reported per video (not one best case), with VMAF on incident segments
- [ ] Re-detection on compressed footage shows no missed incidents, or the gap is reported
- [ ] HOT / WARM / COLD tiering simulated, with search working across all tiers
- [ ] Savings calculator output is clearly labelled as measured-then-extrapolated
- [ ] README and limitations written; no result is invented

---

## 9. Rules for the agent

1. **Never fabricate numbers.** Every metric in a doc must come from a run you did, with the config and seed saved.
2. **No leakage.** Split by source video. Never tune on the test set.
3. If a download needs login or a licence agreement that you can't complete, stop and ask the user for the file or the credentials. Don't substitute fake or synthetic data without saying so.
4. Commit small and often; keep configs in YAML so runs are reproducible.
5. When a target isn't met, report the gap, what you tried, and the next best option. Don't silently lower the target.
6. Keep the code modular so the model can later be exported to ONNX/TensorRT for a Jetson Orin Nano.
7. If time or compute is short, **prioritise in this order**: (1) binary detector + timestamps + UI, (2) smart compression with incident quality preserved (it is a core claim in the PPT), (3) fire/weapon specialists, (4) multi-class labels, (5) tiering simulation and savings calculator.

---

## 10. Compute and time notes

- Budget the training time up front. Fine-tuning VideoMAE-base on ~50–100 h of clips takes hours to a day or two on one GPU. Pre-extract and cache frames/clips to avoid a CPU decoding bottleneck.
- Use a small subset (e.g. 5%) to debug the full pipeline before running a full training.
- If only a free GPU is available (Colab/Kaggle), use checkpoints, resume support, and shorter epochs.

---

## 11. Ethics, privacy and limits (state these in the README)

- Detection is **assistive**. A human must confirm every alert before action is taken.
- Public datasets are research data and are mostly not from India. Accuracy on Ahmedabad cameras (night, rain, dust, crowded junctions, different camera angles) will differ. Plan a **fine-tuning round on pilot data** with ICCC.
- Compression must never degrade evidence: incident segments are stored untouched, hashed, and never re-encoded after the fact. Routine footage is compressed, not deleted, unless a retention policy set by the authorities says otherwise.
- Don't build face recognition or person re-identification into the prototype. Keep uploaded videos on the local machine, and delete them when the user asks.
- Follow each dataset's licence. Most are non-commercial research licences, so note that a production system will need its own licensed or self-collected data.
- Report known weak spots: crowd/stampede data is scarce, small weapons at a distance are hard, and night-time footage is a risk.

---

## 12. Suggested first message to the agent

> Read `SMRITI_PROTOTYPE_PLAN.md`. Start with Phase 1 and Phase 2. Before downloading anything, create `docs/DATASETS.md` with the verified link and licence for each dataset. Then build the splits by video and run the leakage check. Report back with dataset statistics before starting any training. Do not invent any numbers.
