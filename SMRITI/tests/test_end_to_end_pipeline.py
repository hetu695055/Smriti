import time
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient

from smriti.api import main as api_main
from smriti.models.video_classifier import DualHeadVideoClassifier


def _make_dummy_video(path: Path, seconds: int = 6, fps: int = 8) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 128, 96
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(seconds * fps):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.rectangle(frame, (10 + (i % 40), 20), (40 + (i % 40), 60), (0, 200, 255), -1)
        writer.write(frame)
    writer.release()
    return path


def test_full_api_workflow(tmp_path: Path, monkeypatch):
    # Isolate DB, tier storage, and lightweight untrained checkpoint for fast integration test
    from smriti.api.db import SmritiDB
    from smriti.api.jobs import JobManager
    from smriti.compress.tiering import StorageTierManager

    test_db = SmritiDB(tmp_path / "smriti_test.db")
    cfg_tier = tmp_path / "tiering.yaml"
    cfg_tier.write_text(
        f"""
storage_root: {tmp_path.as_posix()}/storage
tiers:
  hot:
    path: {tmp_path.as_posix()}/storage/hot
    max_age_hours_routine: 72
  warm:
    path: {tmp_path.as_posix()}/storage/warm
    max_age_days_routine: 30
  cold:
    path: {tmp_path.as_posix()}/storage/cold
    incident_retention_days: 365
    routine_retention_days: 90
    recompress_routine_crf: 40
    retrieval_delay_note: "Stored in COLD archive; retrieval may take longer"
""",
        encoding="utf-8",
    )
    test_tier = StorageTierManager(cfg_tier)
    test_jobs = JobManager(test_db, max_workers=1)

    # Patch pipeline initialization to use fast r3d_18 without downloading weights
    from smriti.infer.pipeline import InferencePipeline

    def _fast_pipeline():
        p = InferencePipeline.__new__(InferencePipeline)
        from smriti.models.yolo_specialists import YoloSpecialistEnsemble
        from smriti.utils import Taxonomy, load_yaml

        p.cfg = load_yaml("configs/infer.yaml")
        p.cfg["model"]["image_size"] = 64
        p.cfg["windowing"]["window_seconds"] = 2.0
        p.cfg["windowing"]["stride_seconds"] = 1.0
        p.taxonomy = Taxonomy("configs/labels.yaml")
        p.device = torch.device("cpu")
        p.model = DualHeadVideoClassifier(backbone_name="r3d_18", num_classes=8, pretrained=False)
        p.model.eval()
        p.model_loaded_from = "test_r3d_18"
        p.specialists = YoloSpecialistEnsemble(enabled=False)
        return p

    monkeypatch.setattr(test_jobs, "get_pipeline", _fast_pipeline)
    monkeypatch.setattr(api_main, "db", test_db)
    monkeypatch.setattr(api_main, "tier_manager", test_tier)
    monkeypatch.setattr(api_main, "jobs", test_jobs)

    vid_file = _make_dummy_video(tmp_path / "sample_cctv.mp4", seconds=6, fps=8)
    client = TestClient(api_main.app)

    # 0. Verify UI static serving
    ui_r = client.get("/")
    assert ui_r.status_code == 200
    assert "SMRITI" in ui_r.text
    assert client.get("/styles.css").status_code == 200
    assert client.get("/app.js").status_code == 200

    # 1. Upload
    with vid_file.open("rb") as f:
        resp = client.post("/videos", files={"file": ("sample_cctv.mp4", f, "video/mp4")})
    assert resp.status_code == 200
    data = resp.json()
    vid_id, job_id = data["video_id"], data["job_id"]

    # 2. Poll analysis job
    for _ in range(60):
        j = client.get(f"/jobs/{job_id}").json()
        if j["status"] in ("completed", "failed"):
            break
        time.sleep(0.25)
    assert j["status"] == "completed", f"Job failed: {j}"

    # 3. Range stream + report
    stream_r = client.get(f"/videos/{vid_id}/stream", headers={"Range": "bytes=0-1023"})
    assert stream_r.status_code == 206
    rep_r = client.get(f"/videos/{vid_id}/report")
    assert rep_r.status_code == 200
    assert rep_r.json()["duration"] > 0

    # 4. Smart compression
    comp_r = client.post(f"/videos/{vid_id}/compress?profile=balanced&encoder=x265")
    assert comp_r.status_code == 200
    cjob_id = comp_r.json()["job_id"]
    for _ in range(120):
        cj = client.get(f"/jobs/{cjob_id}").json()
        if cj["status"] in ("completed", "failed"):
            break
        time.sleep(0.25)
    assert cj["status"] == "completed", f"Compress job failed: {cj}"

    crep = client.get(f"/videos/{vid_id}/compression-report")
    assert crep.status_code == 200
    assert crep.json()["compressed_size_bytes"] > 0

    cmp_frames = client.get(f"/videos/{vid_id}/compare-frames")
    assert cmp_frames.status_code == 200

    # 5. Tiering
    tier_r = client.post("/storage/run-tiering?simulated_age_days=45")
    assert tier_r.status_code == 200
    tiers = client.get("/storage/tiers").json()
    assert "HOT" in tiers["tiers"] and "COLD" in tiers["tiers"]
