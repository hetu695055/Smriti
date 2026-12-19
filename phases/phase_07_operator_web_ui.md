# Phase 07 — Operator Command-Center Web UI

- **Project:** SMRITI (Smart Surveillance Event Detection, Priority Compression & Tiering)
- **Phase Status:** Completed
- **Date:** 2026-12-19

## 1. Objective
Provide an organized, responsive, operator-first web interface for CCTV footage upload, incident timeline triage, global cross-tier search, priority compression verification, and storage tier lifecycle management.

## 2. Scope & Deliverables
- **Command-Center Layout (`SMRITI/web/index.html`, `SMRITI/web/styles.css`)**:
  - **Sticky Command Header**: Brand identity, `ICCC Prototype` badge, and persistent `Assistive AI Only — Human Operator Review Required` status banner.
  - **Numbered Left Workflow Rail**:
    1. `Upload CCTV Footage` with drag-and-drop dropzone and live upload/analysis progress + ETA.
    2. `Processed Videos` list with video count badge and `HOT`/`WARM`/`COLD` tier badges.
    3. `Global Tier Search` with Enter-to-search and quick-filter keyword tags (`fire`, `fight`, `robbery`, `weapon`, `accident`).
  - **4-Card KPI Summary Strip**: Displays Active Feed metadata (resolution, fps, codec, tier), Detected Incidents (`num_events` and `abnormal_pct`), Footage Duration, and Storage & Compression savings.
  - **Tabbed Workspace**:
    - `Player & Incidents`: HTML5 range-streamed video player, color-coded incident timeline with dynamic legend, confidence slider + label/keyword filter, and event cards with thumbnails and direct clip links.
    - `Smart Compression & Tiers`: `safe`/`balanced`/`aggressive` profile + `libx265`/`hevc_nvenc` controls, before/after size comparison bars, `P0`–`P3` priority timeline, VMAF/SSIM/PSNR table, side-by-side frame comparison grid, and `HOT`/`WARM`/`COLD` tier simulation controls.
    - `How SMRITI Works`: Built-in architecture overview and `P0`–`P3` privacy/compression guardrail reference.
- **Interactive Client Logic (`SMRITI/web/app.js`)**:
  - Implements `escapeHtml`, drag-and-drop file binding, `pollJob` status polling, `selectVideo`, `renderEventTimeline`, `renderEventsList`, `runGlobalSearch` (with automatic tab switching and seek), `renderCompressionPanel`, and `refreshTiers`.

## 3. Verification Checklist
- [x] `node --check SMRITI/web/app.js` passes with zero syntax errors.
- [x] FastAPI serves `/`, `/styles.css`, `/app.js`, and `/videos` with `200 OK`.
- [x] All user-facing dynamic fields are HTML-escaped via `escapeHtml`.
