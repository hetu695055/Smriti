from pathlib import Path

from fastapi.testclient import TestClient

from scripts.savings_calc import compute_savings_table
from smriti.api.db import SmritiDB
from smriti.compress.tiering import StorageTierManager


def test_db_search_and_tier_note(tmp_path: Path):
    db = SmritiDB(tmp_path / "test.db")
    db.create_video_and_job("vid_1", "job_1", "cam01.mp4", "/tmp/cam01.mp4", str(tmp_path), 1024)
    db.save_analysis_results(
        "vid_1",
        {
            "video": {"duration": 30.0, "fps": 25.0, "width": 640, "height": 480, "codec": "h264", "size_bytes": 1024},
            "num_events": 1,
            "abnormal_duration_sec": 6.0,
            "abnormal_pct": 20.0,
            "events": [
                {
                    "id": "evt_0001",
                    "start": 4.0,
                    "end": 10.0,
                    "start_hms": "00:00:04",
                    "end_hms": "00:00:10",
                    "label": "fire_explosion",
                    "keywords": ["fire", "smoke", "arson"],
                    "confidence": 0.91,
                    "secondary_labels": [],
                    "thumbnail": "thumbs/evt_0001.jpg",
                    "clip": "clips/evt_0001.mp4",
                }
            ],
        },
    )
    hits = db.search_events("fire")
    assert len(hits) == 1
    assert hits[0]["retrieval_note"] is None

    db.update_video_tier("vid_1", "COLD", str(tmp_path))
    cold_hits = db.search_events("smoke")
    assert len(cold_hits) == 1
    assert cold_hits[0]["tier"] == "COLD"
    assert "COLD" in cold_hits[0]["retrieval_note"]


def test_savings_calculator_sensitivity():
    res = compute_savings_table([45.0, 60.0, 75.0], cameras=6500, gb_per_camera_per_day=50.0, cost_per_tb_per_month_inr=1200.0)
    assert len(res["sensitivity_table"]) == 3
    assert res["sensitivity_table"][1]["measured_saving_pct"] == 60.0
    assert res["sensitivity_table"][1]["annual_saving_inr"] > 0


def test_tiering_policy_evaluation(tmp_path: Path):
    mgr = StorageTierManager("configs/tiering.yaml")
    assert mgr.evaluate_target_tier("2026-01-01T00:00:00+00:00", has_incidents=False, simulated_age_days=1.0) == "HOT"
    assert mgr.evaluate_target_tier("2026-01-01T00:00:00+00:00", has_incidents=False, simulated_age_days=10.0) == "WARM"
    assert mgr.evaluate_target_tier("2026-01-01T00:00:00+00:00", has_incidents=False, simulated_age_days=45.0) == "COLD"
    assert mgr.evaluate_target_tier("2026-01-01T00:00:00+00:00", has_incidents=True, simulated_age_days=10.0) == "HOT"
