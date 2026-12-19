"""FastAPI application for SMRITI video analysis, smart compression, search, and tiering."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

# Avoid Windows Registry lookup failures in restricted environments when guessing static MIME types
mimetypes.inited = True
mimetypes._db = mimetypes.MimeTypes()
for _ext, _mime in [
    (".html", "text/html"),
    (".css", "text/css"),
    (".js", "application/javascript"),
    (".json", "application/json"),
    (".mp4", "video/mp4"),
    (".jpg", "image/jpeg"),
    (".jpeg", "image/jpeg"),
    (".png", "image/png"),
]:
    mimetypes.add_type(_mime, _ext)

import cv2
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from smriti.api.db import SmritiDB
from smriti.api.jobs import JobManager
from smriti.compress.tiering import StorageTierManager
from smriti.utils import REPO_ROOT

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v"}

app = FastAPI(title="SMRITI Smart CCTV API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

db = SmritiDB()
tier_manager = StorageTierManager()
jobs = JobManager(db=db)


def _range_file_response(file_path: Path, request: Request, media_type: str = "video/mp4"):
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Video file not found")
    file_size = file_path.stat().st_size
    range_header = request.headers.get("range")
    if not range_header:
        return FileResponse(file_path, media_type=media_type, filename=file_path.name)

    try:
        units, rng = range_header.split("=", 1)
        if units.strip() != "bytes":
            raise ValueError
        start_s, end_s = rng.split("-", 1)
        start = int(start_s) if start_s else 0
        end = int(end_s) if end_s else file_size - 1
        end = min(end, file_size - 1)
        if start > end or start >= file_size:
            raise HTTPException(status_code=416, detail="Requested Range Not Satisfiable")
    except ValueError:
        return FileResponse(file_path, media_type=media_type, filename=file_path.name)

    chunk_size = 1024 * 512
    length = end - start + 1

    def _iter_file():
        with file_path.open("rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                data = f.read(min(chunk_size, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(length),
    }
    return StreamingResponse(_iter_file(), status_code=206, media_type=media_type, headers=headers)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/videos")
async def upload_video(file: UploadFile = File(...)) -> dict[str, Any]:
    filename = Path(file.filename or "upload.mp4").name
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported video extension: {ext}")

    video_id = f"vid_{uuid.uuid4().hex[:10]}"
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    art_dir = tier_manager.config.hot_dir / video_id
    art_dir.mkdir(parents=True, exist_ok=True)
    dest_path = art_dir / f"original{ext}"

    # Stream upload to disk in 1 MB chunks to handle multi-GB files
    total_bytes = 0
    with dest_path.open("wb") as out:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            total_bytes += len(chunk)

    db.create_video_and_job(
        video_id=video_id,
        job_id=job_id,
        filename=filename,
        original_path=str(dest_path),
        artifact_dir=str(art_dir),
        size_bytes=total_bytes,
    )
    jobs.submit_analysis(video_id, job_id, dest_path, art_dir)
    return {"video_id": video_id, "job_id": job_id, "filename": filename, "size_bytes": total_bytes}


@app.get("/videos")
def list_videos() -> list[dict[str, Any]]:
    rows = db.list_videos()
    for r in rows:
        r["has_compression_report"] = bool(r.get("compression_report_json"))
        r.pop("compression_report_json", None)
        r.pop("summary_json", None)
    return rows


@app.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/videos/{video_id}/events")
def get_video_events(
    video_id: str,
    label: str | None = Query(default=None),
    min_conf: float = Query(default=0.0, ge=0.0, le=1.0),
) -> dict[str, Any]:
    video = db.get_video(video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    events = db.get_video_events(video_id, label=label, min_conf=min_conf)
    return {
        "video_id": video_id,
        "tier": video["tier"],
        "duration": video["duration"],
        "events": events,
    }


@app.get("/search")
def search(q: str = Query(default="")) -> dict[str, Any]:
    hits = db.search_events(q)
    return {"query": q, "count": len(hits), "results": hits}


@app.get("/videos/{video_id}/stream")
def stream_video(video_id: str, request: Request):
    video = db.get_video(video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    return _range_file_response(Path(video["original_path"]), request)


@app.get("/events/{event_uid}/clip")
def get_event_clip(event_uid: str, request: Request):
    evt = db.get_event_by_uid(event_uid)
    if not evt:
        raise HTTPException(status_code=404, detail="Event not found")
    clip_path = Path(evt["artifact_dir"]) / evt["clip"]
    return _range_file_response(clip_path, request)


@app.get("/events/{event_uid}/thumbnail")
def get_event_thumbnail(event_uid: str):
    evt = db.get_event_by_uid(event_uid)
    if not evt:
        raise HTTPException(status_code=404, detail="Event not found")
    thumb_path = Path(evt["artifact_dir"]) / evt["thumbnail"]
    if not thumb_path.exists():
        raise HTTPException(status_code=404, detail="Thumbnail not found")
    return FileResponse(thumb_path, media_type="image/jpeg")


@app.get("/videos/{video_id}/report")
def get_video_report(video_id: str) -> dict[str, Any]:
    video = db.get_video(video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    events = db.get_video_events(video_id)
    counts = dict(Counter(e["label"] for e in events))
    comp_report = json.loads(video["compression_report_json"]) if video.get("compression_report_json") else None
    art_dir = Path(video["artifact_dir"])
    prio_path = art_dir / "priority_map.json"
    prio_map = json.loads(prio_path.read_text(encoding="utf-8")) if prio_path.exists() else []
    return {
        "video_id": video_id,
        "filename": video["filename"],
        "tier": video["tier"],
        "duration": video["duration"],
        "fps": video["fps"],
        "width": video["width"],
        "height": video["height"],
        "codec": video["codec"],
        "size_bytes": video["size_bytes"],
        "num_events": video["num_events"],
        "abnormal_duration_sec": video["abnormal_duration_sec"],
        "abnormal_pct": video["abnormal_pct"],
        "counts_by_class": counts,
        "compression_report": comp_report,
        "priority_map": prio_map,
    }


@app.post("/videos/{video_id}/compress")
def compress_video(
    video_id: str,
    encoder: str = Query(default="x265", pattern="^(x265|nvenc)$"),
    profile: str = Query(default="balanced", pattern="^(safe|balanced|aggressive)$"),
) -> dict[str, Any]:
    video = db.get_video(video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    db.create_job(job_id, video_id, job_type="compress")
    jobs.submit_compression(video_id, job_id, profile=profile, encoder=encoder)
    return {"video_id": video_id, "job_id": job_id, "profile": profile, "encoder": encoder}


@app.get("/videos/{video_id}/compression-report")
def get_compression_report(video_id: str) -> dict[str, Any]:
    video = db.get_video(video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    if not video.get("compression_report_json"):
        raise HTTPException(status_code=404, detail="Compression report not yet generated")
    report = json.loads(video["compression_report_json"])
    art_dir = Path(video["artifact_dir"])
    prio_path = art_dir / "priority_map.json"
    report["priority_map"] = json.loads(prio_path.read_text(encoding="utf-8")) if prio_path.exists() else []
    return report


@app.get("/videos/{video_id}/compressed")
def get_compressed_video(video_id: str, request: Request):
    video = db.get_video(video_id)
    if not video or not video.get("compressed_path"):
        raise HTTPException(status_code=404, detail="Compressed video not found")
    return _range_file_response(Path(video["compressed_path"]), request)


@app.get("/videos/{video_id}/compare-frames")
def compare_frames(video_id: str) -> dict[str, Any]:
    """Return base64 JPEG pairs (original vs compressed) for an incident frame and a routine frame."""
    video = db.get_video(video_id)
    if not video or not video.get("compressed_path"):
        raise HTTPException(status_code=404, detail="Compressed video not found")
    orig_path = Path(video["original_path"])
    comp_path = Path(video["compressed_path"])
    art_dir = Path(video["artifact_dir"])
    prio_path = art_dir / "priority_map.json"
    prio_map = json.loads(prio_path.read_text(encoding="utf-8")) if prio_path.exists() else []

    p0_seg = next((s for s in prio_map if s["priority"] == "P0"), None)
    routine_seg = next((s for s in prio_map if s["priority"] in ("P3", "P2")), None)

    def _grab_pair(ts: float | None, label: str) -> dict[str, Any] | None:
        if ts is None:
            return None
        imgs = {}
        for key, p in (("original", orig_path), ("compressed", comp_path)):
            cap = cv2.VideoCapture(str(p))
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
                ok, frame = cap.read()
                cap.release()
                if ok:
                    _, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                    imgs[key] = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        return {"timestamp": round(ts, 2), "label": label, **imgs} if len(imgs) == 2 else None

    p0_ts = 0.5 * (p0_seg["start"] + p0_seg["end"]) if p0_seg else None
    r_ts = 0.5 * (routine_seg["start"] + routine_seg["end"]) if routine_seg else (float(video["duration"] or 2.0) * 0.5)
    return {
        "incident_pair": _grab_pair(p0_ts, "P0 Incident (full quality preserved)"),
        "routine_pair": _grab_pair(r_ts, f"{routine_seg['priority'] if routine_seg else 'Routine'} (compressed)"),
    }


@app.get("/storage/tiers")
def get_storage_tiers() -> dict[str, Any]:
    return {"tiers": tier_manager.get_tier_stats(), "videos": db.list_videos()}


@app.post("/storage/run-tiering")
def run_tiering(simulated_age_days: float | None = Query(default=None, ge=0.0)) -> dict[str, Any]:
    moved: list[dict[str, Any]] = []
    for v in db.list_videos():
        has_inc = int(v.get("num_events") or 0) > 0
        target = tier_manager.evaluate_target_tier(
            created_at_iso=v["created_at"],
            has_incidents=has_inc,
            simulated_age_days=simulated_age_days,
        )
        cur_dir = Path(v["artifact_dir"])
        if cur_dir.exists() and target != v["tier"]:
            orig_name = Path(v["original_path"]).name
            comp_rel = Path(v["compressed_path"]).relative_to(cur_dir) if v.get("compressed_path") and Path(v["compressed_path"]).exists() else None
            res = tier_manager.move_video_to_tier(v["id"], cur_dir, target, has_incidents=has_inc)
            new_dir = Path(res["storage_dir"])
            new_orig = str(new_dir / orig_name)
            new_comp = str(new_dir / comp_rel) if comp_rel else v.get("compressed_path")
            db.update_video_tier(v["id"], target, str(new_dir), new_orig, new_comp)
            moved.append(res)
    return {"moved": moved, "tiers": tier_manager.get_tier_stats()}


# Mount frontend static files at root
web_dir = REPO_ROOT / "web"
if web_dir.exists():
    app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web")
