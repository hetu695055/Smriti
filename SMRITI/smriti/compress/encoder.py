"""Per-segment priority-based H.265 encoder and manifest generator."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

from smriti.compress.priority_map import PrioritySegment
from smriti.infer.windowing import probe_video
from smriti.utils import get_ffmpeg_exe, load_yaml


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_encoder_available(ffmpeg_exe: str, encoder_name: str) -> bool:
    try:
        out = subprocess.check_output([ffmpeg_exe, "-encoders"], text=True, stderr=subprocess.DEVNULL)
        return encoder_name in out
    except Exception:
        return False


def compress_video_by_priority(
    video_path: str | Path,
    priority_segments: list[PrioritySegment],
    output_dir: str | Path,
    profile: str = "balanced",
    encoder: str = "x265",
    compress_cfg_path: str | Path = "configs/compress.yaml",
) -> dict[str, Any]:
    """Encode each priority segment, preserve untouched P0 evidence clips, and concat into one MP4."""
    t0 = time.perf_counter()
    cfg = load_yaml(compress_cfg_path)
    profiles = cfg["profiles"]
    if profile not in profiles:
        raise ValueError(f"Unknown compression profile {profile!r}; expected one of {list(profiles)}")
    prof_cfg = profiles[profile]

    ffmpeg = get_ffmpeg_exe()
    meta = probe_video(video_path)
    out_dir = Path(output_dir)
    seg_dir = out_dir / "segments"
    evidence_dir = out_dir / "p0_evidence"
    seg_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    use_nvenc = encoder.lower() in ("nvenc", "hevc_nvenc") and _check_encoder_available(ffmpeg, "hevc_nvenc")
    vcodec = "hevc_nvenc" if use_nvenc else "libx265"
    source_is_hevc = "hevc" in meta.codec.lower() or "265" in meta.codec.lower()

    manifest: list[dict[str, Any]] = []
    concat_list_path = seg_dir / "concat.txt"
    concat_lines: list[str] = []

    for idx, seg in enumerate(priority_segments):
        dur = max(0.05, seg.end - seg.start)
        seg_file = seg_dir / f"seg_{idx:04d}_{seg.priority}.mp4"
        p_key = seg.priority.lower()
        p_cfg = prof_cfg[p_key]

        raw_evidence_file: Path | None = None
        raw_evidence_sha256: str | None = None
        stream_copied = False

        # Safety guarantee: for every P0 segment, keep an untouched stream-copied clip with SHA-256 hash
        if seg.priority == "P0":
            raw_evidence_file = evidence_dir / f"evidence_{idx:04d}.mp4"
            ev_cmd = [
                ffmpeg,
                "-y",
                "-ss",
                f"{seg.start:.3f}",
                "-i",
                str(video_path),
                "-t",
                f"{dur:.3f}",
                "-c",
                "copy",
                "-avoid_negative_ts",
                "make_zero",
                str(raw_evidence_file),
            ]
            subprocess.run(ev_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            if raw_evidence_file.exists() and raw_evidence_file.stat().st_size > 0:
                raw_evidence_sha256 = sha256_file(raw_evidence_file)

        # If source is already HEVC and P0 mode is copy_or_crf, we can stream-copy P0 directly into the concat!
        if seg.priority == "P0" and source_is_hevc and p_cfg.get("mode") == "copy_or_crf":
            cmd = [
                ffmpeg,
                "-y",
                "-ss",
                f"{seg.start:.3f}",
                "-i",
                str(video_path),
                "-t",
                f"{dur:.3f}",
                "-c",
                "copy",
                "-avoid_negative_ts",
                "make_zero",
                str(seg_file),
            ]
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if res.returncode == 0 and seg_file.exists() and seg_file.stat().st_size > 0:
                stream_copied = True

        if not stream_copied:
            crf = int(p_cfg["crf"])
            preset = str(p_cfg.get("preset", "fast"))
            fps_out = p_cfg.get("fps")
            scale_h = p_cfg.get("scale_height")

            vf_filters: list[str] = []
            if scale_h and meta.height > int(scale_h):
                # Ensure even dimensions for x265
                vf_filters.append(f"scale=-2:{int(scale_h)}")
            else:
                vf_filters.append("scale=trunc(iw/2)*2:trunc(ih/2)*2")
            if fps_out:
                # Decimate temporal detail on idle P3 while keeping output container fps uniform for concat PTS alignment
                vf_filters.append(f"fps={int(fps_out)},fps={meta.fps:.3f}")

            cmd = [
                ffmpeg,
                "-y",
                "-ss",
                f"{seg.start:.3f}",
                "-i",
                str(video_path),
                "-t",
                f"{dur:.3f}",
                "-vf",
                ",".join(vf_filters),
                "-r",
                f"{meta.fps:.3f}",
                "-video_track_timescale",
                "90000",
                "-c:v",
                vcodec,
            ]
            if vcodec == "hevc_nvenc":
                cmd += ["-preset", "p4", "-rc", "vbr", "-cq", str(crf)]
            else:
                cmd += ["-preset", preset, "-crf", str(crf), "-x265-params", "log-level=error"]

            cmd += [
                "-tag:v",
                "hvc1",
                "-pix_fmt",
                "yuv420p",
                "-an",
                str(seg_file),
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        seg_size = seg_file.stat().st_size if seg_file.exists() else 0
        seg_sha = sha256_file(seg_file) if seg_file.exists() else ""
        concat_lines.append(f"file '{seg_file.resolve().as_posix()}'")

        manifest.append(
            {
                "index": idx,
                "file": str(seg_file.relative_to(out_dir).as_posix()),
                "priority": seg.priority,
                "reason": seg.reason,
                "start": seg.start,
                "end": seg.end,
                "duration": round(dur, 3),
                "size_bytes": seg_size,
                "bitrate_kbps": round((seg_size * 8.0) / max(dur, 0.05) / 1000.0, 2),
                "sha256": seg_sha,
                "stream_copied": stream_copied,
                "encoder": "copy" if stream_copied else vcodec,
                "crf": None if stream_copied else int(p_cfg["crf"]),
                "evidence_copy": str(raw_evidence_file.relative_to(out_dir).as_posix()) if raw_evidence_file and raw_evidence_file.exists() else None,
                "evidence_sha256": raw_evidence_sha256,
            }
        )

    concat_list_path.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
    compressed_path = out_dir / "compressed.mp4"

    concat_cmd = [
        ffmpeg,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list_path),
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(compressed_path),
    ]
    subprocess.run(concat_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    manifest_path = out_dir / "segments_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    encoding_seconds = round(time.perf_counter() - t0, 2)
    return {
        "compressed_path": str(compressed_path),
        "manifest_path": str(manifest_path),
        "segments": manifest,
        "encoder_used": vcodec,
        "profile_used": profile,
        "encoding_seconds": encoding_seconds,
        "compression_realtime_factor": round(meta.duration / max(encoding_seconds, 1e-6), 2),
    }
