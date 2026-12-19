"""Background thread-pool executor for video analysis and smart compression jobs."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

from smriti.api.db import SmritiDB
from smriti.compress.encoder import compress_video_by_priority
from smriti.compress.priority_map import build_priority_map, save_priority_map
from smriti.compress.verify import verify_compression
from smriti.utils import load_yaml

if TYPE_CHECKING:
    from smriti.infer.pipeline import InferencePipeline


class JobManager:
    """Runs heavy inference and compression jobs without blocking FastAPI."""

    def __init__(self, db: SmritiDB, max_workers: int = 2) -> None:
        self.db = db
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self._pipeline_lock = threading.Lock()
        self._pipeline: InferencePipeline | None = None

    def get_pipeline(self) -> InferencePipeline:
        with self._pipeline_lock:
            if self._pipeline is None:
                from smriti.infer.pipeline import InferencePipeline

                self._pipeline = InferencePipeline()
            return self._pipeline

    def submit_analysis(self, video_id: str, job_id: str, video_path: Path, artifact_dir: Path) -> None:
        self.executor.submit(self._run_analysis, video_id, job_id, video_path, artifact_dir)

    def _run_analysis(self, video_id: str, job_id: str, video_path: Path, artifact_dir: Path) -> None:
        self.db.update_job(job_id, status="running", progress=1.0, stage="loading_model")
        try:
            pipeline = self.get_pipeline()

            def _cb(pct: float, eta: float | None, stage: str) -> None:
                self.db.update_job(job_id, status="running", progress=pct, eta_seconds=eta, stage=stage)

            summary = pipeline.analyze_video(video_path, artifact_dir, progress_cb=_cb, extract_clips=True)
            self.db.save_analysis_results(video_id, summary)
            self.db.update_job(job_id, status="completed", progress=100.0, eta_seconds=0.0, stage="completed")
        except Exception as exc:
            self.db.update_job(job_id, status="failed", stage="failed", error=str(exc))

    def submit_compression(
        self,
        video_id: str,
        job_id: str,
        profile: str = "balanced",
        encoder: str = "x265",
    ) -> None:
        self.executor.submit(self._run_compression, video_id, job_id, profile, encoder)

    def _run_compression(self, video_id: str, job_id: str, profile: str, encoder: str) -> None:
        self.db.update_job(job_id, status="running", progress=5.0, stage="building_priority_map")
        try:
            video = self.db.get_video(video_id)
            if not video:
                raise RuntimeError(f"Video {video_id} not found")
            art_dir = Path(video["artifact_dir"])
            orig_path = Path(video["original_path"])
            comp_cfg = load_yaml("configs/compress.yaml")
            scfg = comp_cfg["safety"]
            mcfg = comp_cfg.get("motion", {})

            events = json.loads((art_dir / "events.json").read_text(encoding="utf-8")) if (art_dir / "events.json").exists() else []
            scores = json.loads((art_dir / "scores.json").read_text(encoding="utf-8")) if (art_dir / "scores.json").exists() else None
            motion = json.loads((art_dir / "motion.json").read_text(encoding="utf-8")) if (art_dir / "motion.json").exists() else None
            keyframes = json.loads((art_dir / "keyframes.json").read_text(encoding="utf-8")) if (art_dir / "keyframes.json").exists() else []

            prio_segs = build_priority_map(
                duration=float(video["duration"] or 1.0),
                events=events,
                scores_by_sec=scores,
                motion_by_sec=motion,
                keyframes=keyframes,
                p0_margin_before=float(scfg.get("p0_margin_before_seconds", 5.0)),
                p0_margin_after=float(scfg.get("p0_margin_after_seconds", 5.0)),
                p1_score_threshold=float(scfg.get("p1_score_threshold", 0.28)),
                p1_neighbor_seconds=float(scfg.get("p1_neighbor_seconds", 4.0)),
                motion_active_threshold=float(mcfg.get("active_threshold", 0.035)),
            )
            save_priority_map(prio_segs, art_dir / "priority_map.json")

            self.db.update_job(job_id, status="running", progress=25.0, stage="encoding_segments")
            comp_out_dir = art_dir / "compressed_output"
            encode_meta = compress_video_by_priority(
                video_path=orig_path,
                priority_segments=prio_segs,
                output_dir=comp_out_dir,
                profile=profile,
                encoder=encoder,
            )

            self.db.update_job(job_id, status="running", progress=75.0, stage="verifying_quality_and_redetection")
            pipeline = self.get_pipeline()
            report = verify_compression(
                original_video=orig_path,
                compressed_video=encode_meta["compressed_path"],
                segments_manifest=encode_meta["segments"],
                original_events=events,
                encode_meta=encode_meta,
                output_dir=comp_out_dir,
                pipeline=pipeline,
            )
            # Copy report to artifact root too for easy serving
            (art_dir / "compression_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            self.db.save_compression_results(video_id, encode_meta["compressed_path"], report)
            self.db.update_job(job_id, status="completed", progress=100.0, eta_seconds=0.0, stage="completed")
        except Exception as exc:
            self.db.update_job(job_id, status="failed", stage="failed", error=str(exc))
