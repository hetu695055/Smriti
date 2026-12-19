"""Seed demo videos from the compression benchmark into storage/hot and data/smriti.db
so the Web UI has ready-to-explore incidents, compression reports, and frame comparisons immediately.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smriti.api.db import SmritiDB
from smriti.compress.tiering import StorageTierManager
from smriti.infer.pipeline import cut_event_thumbnail_and_clip
from smriti.utils import REPO_ROOT


def seed_demo_videos() -> int:
    db = SmritiDB()
    if db.list_videos():
        print(f"Database already has {len(db.list_videos())} video(s); skipping seed.")
        return 0

    tier_mgr = StorageTierManager()
    bench_root = REPO_ROOT / "data" / "processed" / "compression_bench"
    if not bench_root.exists():
        print("No compression_bench directory found; skipping seed.")
        return 0

    # Seed the two incident videos with full compression & verification artifacts
    candidates = [
        ("demo_burglary", bench_root / "02_single_incident_robbery_theft"),
        ("demo_accident", bench_root / "04_short_busy_accident"),
        ("demo_normal", bench_root / "01_normal_only_long"),
    ]

    seeded = 0
    for vid_id, src_dir in candidates:
        analysis_dir = src_dir / "analysis"
        comp_dir = src_dir / "compressed"
        summary_file = analysis_dir / "summary.json"
        if not summary_file.exists():
            continue

        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        orig_src = Path(summary["video"]["path"])
        if not orig_src.exists():
            continue

        art_dir = tier_mgr.config.hot_dir / vid_id
        art_dir.mkdir(parents=True, exist_ok=True)
        orig_dst = art_dir / f"original{orig_src.suffix}"
        shutil.copy2(orig_src, orig_dst)

        # Copy analysis JSONs
        for fname in ("events.json", "scores.json", "motion.json", "keyframes.json", "summary.json"):
            f = analysis_dir / fname
            if f.exists():
                shutil.copy2(f, art_dir / fname)
        if (src_dir / "priority_map.json").exists():
            shutil.copy2(src_dir / "priority_map.json", art_dir / "priority_map.json")

        # Generate thumbnails & playable clips for each event
        dur = float(summary["video"]["duration"])
        for evt in summary.get("events", []):
            cut_event_thumbnail_and_clip(orig_dst, art_dir, evt, dur, padding_sec=2.0)

        # Register in SQLite
        summary["video"]["path"] = str(orig_dst)
        db.create_video_and_job(
            video_id=vid_id,
            job_id=f"job_{vid_id}",
            filename=orig_src.name,
            original_path=str(orig_dst),
            artifact_dir=str(art_dir),
            size_bytes=orig_dst.stat().st_size,
        )
        db.save_analysis_results(vid_id, summary)
        db.update_job(f"job_{vid_id}", status="completed", progress=100.0, eta_seconds=0.0, stage="completed")

        # Copy compressed MP4 + report if available
        comp_mp4 = comp_dir / "compressed.mp4"
        comp_rep = comp_dir / "compression_report.json"
        if comp_mp4.exists() and comp_rep.exists():
            comp_dst_dir = art_dir / "compressed_output"
            comp_dst_dir.mkdir(parents=True, exist_ok=True)
            comp_dst = comp_dst_dir / "compressed.mp4"
            shutil.copy2(comp_mp4, comp_dst)
            shutil.copy2(comp_rep, art_dir / "compression_report.json")
            rep_data = json.loads(comp_rep.read_text(encoding="utf-8"))
            db.save_compression_results(vid_id, str(comp_dst), rep_data)

        seeded += 1
        print(f"Seeded {vid_id}: {orig_src.name} ({len(summary.get('events', []))} events)")

    return seeded


if __name__ == "__main__":
    seed_demo_videos()
