# SMRITI Workspace Instructions

This workspace contains a **completed, trained, and verified working prototype** of SMRITI (`checkpoints/video_classifier/best.pt`, `checkpoints/video_classifier/smriti_video.onnx`, `data/splits/`, `docs/RESULTS.md`, `data/smriti.db`).

## Quick Launch Rule (Future Sessions)
When the user asks to open, launch, run, or get the localhost link for SMRITI:
1. **Do NOT** re-download datasets (`download_ucf.py`), re-prepare splits (`prepare_ucf.py`), or re-train models (`train_video.py`) unless the user explicitly asks to retrain.
2. Start the server immediately **outside the sandbox** (`BypassSandbox: true`, `IsDaemon: true`) using:
   `python -m uvicorn smriti.api.main:app --host 127.0.0.1 --port 8000`
   (Wait ~2 seconds or verify port 8000 responds, then give the user `http://127.0.0.1:8000`.)
3. If `data/smriti.db` is empty, optionally run `python scripts/seed_demo_videos.py` once so demo videos are pre-loaded.
