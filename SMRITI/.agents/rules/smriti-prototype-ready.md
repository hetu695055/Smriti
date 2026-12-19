---
trigger: always_on
---

# SMRITI Prototype Ready State

The SMRITI prototype is already built, trained (`checkpoints/video_classifier/best.pt`), and evaluated (`docs/RESULTS.md`).
- **Never re-run** dataset download (`smriti.data.download_ucf`), split preparation (`smriti.data.prepare_ucf`), or model training (`smriti.train.train_video`) unless the user explicitly requests retraining.
- When the user asks to start the app or asks for the `localhost` link:
  1. Check if port `8000` is already listening; if not, start `python -m uvicorn smriti.api.main:app --host 127.0.0.1 --port 8000` with `BypassSandbox: true` and `IsDaemon: true` so the user's browser can reach it on Windows.
  2. Provide the link `http://127.0.0.1:8000`.
