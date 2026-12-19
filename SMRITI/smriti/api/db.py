"""SQLite metadata & event search index across HOT, WARM, and COLD storage tiers."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from smriti.utils import REPO_ROOT


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SmritiDB:
    """Thread-safe SQLite database for videos, jobs, events, and compression/tiering state."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else (REPO_ROOT / "data" / "smriti.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS videos (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    original_path TEXT NOT NULL,
                    artifact_dir TEXT NOT NULL,
                    tier TEXT NOT NULL DEFAULT 'HOT',
                    duration REAL DEFAULT 0,
                    fps REAL DEFAULT 0,
                    width INTEGER DEFAULT 0,
                    height INTEGER DEFAULT 0,
                    codec TEXT DEFAULT '',
                    size_bytes INTEGER DEFAULT 0,
                    num_events INTEGER DEFAULT 0,
                    abnormal_duration_sec REAL DEFAULT 0,
                    abnormal_pct REAL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    compressed_path TEXT,
                    compression_report_json TEXT,
                    summary_json TEXT
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    job_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress REAL DEFAULT 0,
                    eta_seconds REAL,
                    stage TEXT DEFAULT 'queued',
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS events (
                    uid TEXT PRIMARY KEY,
                    event_id TEXT NOT NULL,
                    video_id TEXT NOT NULL,
                    start_sec REAL NOT NULL,
                    end_sec REAL NOT NULL,
                    start_hms TEXT NOT NULL,
                    end_hms TEXT NOT NULL,
                    label TEXT NOT NULL,
                    keywords_json TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    secondary_json TEXT NOT NULL,
                    thumbnail_rel TEXT NOT NULL,
                    clip_rel TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_events_video ON events(video_id);
                CREATE INDEX IF NOT EXISTS idx_events_label ON events(label);
                """
            )

    def create_video_and_job(
        self,
        video_id: str,
        job_id: str,
        filename: str,
        original_path: str,
        artifact_dir: str,
        size_bytes: int,
    ) -> None:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO videos (id, filename, original_path, artifact_dir, tier, size_bytes, created_at)
                VALUES (?, ?, ?, ?, 'HOT', ?, ?)
                """,
                (video_id, filename, original_path, artifact_dir, size_bytes, now),
            )
            conn.execute(
                """
                INSERT INTO jobs (id, video_id, job_type, status, progress, stage, created_at, updated_at)
                VALUES (?, ?, 'analyze', 'queued', 0.0, 'queued', ?, ?)
                """,
                (job_id, video_id, now, now),
            )

    def create_job(self, job_id: str, video_id: str, job_type: str) -> None:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (id, video_id, job_type, status, progress, stage, created_at, updated_at)
                VALUES (?, ?, ?, 'queued', 0.0, 'queued', ?, ?)
                """,
                (job_id, video_id, job_type, now, now),
            )

    def update_job(
        self,
        job_id: str,
        status: str | None = None,
        progress: float | None = None,
        eta_seconds: float | None = None,
        stage: str | None = None,
        error: str | None = None,
    ) -> None:
        fields = ["updated_at = ?"]
        vals: list[Any] = [utc_now_iso()]
        if status is not None:
            fields.append("status = ?")
            vals.append(status)
        if progress is not None:
            fields.append("progress = ?")
            vals.append(float(progress))
        if eta_seconds is not None:
            fields.append("eta_seconds = ?")
            vals.append(float(eta_seconds))
        if stage is not None:
            fields.append("stage = ?")
            vals.append(stage)
        if error is not None:
            fields.append("error = ?")
            vals.append(error)
        vals.append(job_id)
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE id = ?", vals)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return dict(row) if row else None

    def save_analysis_results(self, video_id: str, summary: dict[str, Any]) -> None:
        vinfo = summary["video"]
        events = summary.get("events", [])
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE videos
                SET duration = ?, fps = ?, width = ?, height = ?, codec = ?,
                    size_bytes = ?, num_events = ?, abnormal_duration_sec = ?,
                    abnormal_pct = ?, summary_json = ?
                WHERE id = ?
                """,
                (
                    float(vinfo["duration"]),
                    float(vinfo["fps"]),
                    int(vinfo["width"]),
                    int(vinfo["height"]),
                    str(vinfo["codec"]),
                    int(vinfo["size_bytes"]),
                    int(summary["num_events"]),
                    float(summary["abnormal_duration_sec"]),
                    float(summary["abnormal_pct"]),
                    json.dumps(summary),
                    video_id,
                ),
            )
            conn.execute("DELETE FROM events WHERE video_id = ?", (video_id,))
            for evt in events:
                uid = f"{video_id}_{evt['id']}"
                conn.execute(
                    """
                    INSERT INTO events (
                        uid, event_id, video_id, start_sec, end_sec, start_hms, end_hms,
                        label, keywords_json, confidence, secondary_json, thumbnail_rel, clip_rel
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        uid,
                        evt["id"],
                        video_id,
                        float(evt["start"]),
                        float(evt["end"]),
                        evt["start_hms"],
                        evt["end_hms"],
                        evt["label"],
                        json.dumps(evt.get("keywords", [])),
                        float(evt["confidence"]),
                        json.dumps(evt.get("secondary_labels", [])),
                        evt["thumbnail"],
                        evt["clip"],
                    ),
                )

    def save_compression_results(self, video_id: str, compressed_path: str, report: dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE videos SET compressed_path = ?, compression_report_json = ? WHERE id = ?",
                (compressed_path, json.dumps(report), video_id),
            )

    def update_video_tier(self, video_id: str, tier: str, new_artifact_dir: str, new_original_path: str | None = None, new_compressed_path: str | None = None) -> None:
        with self._lock, self._connect() as conn:
            if new_original_path is not None:
                conn.execute(
                    "UPDATE videos SET tier = ?, artifact_dir = ?, original_path = ?, compressed_path = ? WHERE id = ?",
                    (tier, new_artifact_dir, new_original_path, new_compressed_path, video_id),
                )
            else:
                conn.execute(
                    "UPDATE videos SET tier = ?, artifact_dir = ? WHERE id = ?",
                    (tier, new_artifact_dir, video_id),
                )

    def get_video(self, video_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
            return dict(row) if row else None

    def list_videos(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM videos ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]

    def get_video_events(
        self, video_id: str, label: str | None = None, min_conf: float = 0.0
    ) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM events WHERE video_id = ? AND confidence >= ? ORDER BY start_sec ASC",
                (video_id, float(min_conf)),
            ).fetchall()
        out = [self._format_event_row(dict(r)) for r in rows]
        if label:
            q = label.strip().lower()
            out = [
                e
                for e in out
                if q in e["label"].lower() or any(q in kw.lower() for kw in e["keywords"])
            ]
        return out

    def get_event_by_uid(self, uid_or_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT e.*, v.artifact_dir, v.tier
                FROM events e
                JOIN videos v ON e.video_id = v.id
                WHERE e.uid = ? OR e.event_id = ?
                LIMIT 1
                """,
                (uid_or_id, uid_or_id),
            ).fetchone()
            if not row:
                return None
            d = self._format_event_row(dict(row))
            d["artifact_dir"] = row["artifact_dir"]
            d["tier"] = row["tier"]
            return d

    def search_events(self, query: str) -> list[dict[str, Any]]:
        q = query.strip().lower()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT e.*, v.filename, v.tier
                FROM events e
                JOIN videos v ON e.video_id = v.id
                ORDER BY e.confidence DESC, e.start_sec ASC
                """
            ).fetchall()
        results = []
        for r in rows:
            d = self._format_event_row(dict(r))
            d["filename"] = r["filename"]
            d["tier"] = r["tier"]
            if r["tier"] == "COLD":
                d["retrieval_note"] = "Stored in COLD archive; retrieval may take longer"
            else:
                d["retrieval_note"] = None
            haystack = " ".join([d["label"], *d["keywords"], d["filename"]]).lower()
            if not q or q in haystack:
                results.append(d)
        return results

    @staticmethod
    def _format_event_row(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "uid": r["uid"],
            "id": r["event_id"],
            "video_id": r["video_id"],
            "start": r["start_sec"],
            "end": r["end_sec"],
            "start_hms": r["start_hms"],
            "end_hms": r["end_hms"],
            "label": r["label"],
            "keywords": json.loads(r["keywords_json"]),
            "confidence": r["confidence"],
            "secondary_labels": json.loads(r["secondary_json"]),
            "thumbnail": r["thumbnail_rel"],
            "clip": r["clip_rel"],
        }
