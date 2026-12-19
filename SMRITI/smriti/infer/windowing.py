"""Video probing, keyframe extraction, streaming sliding-window decoding, and motion scoring."""

from __future__ import annotations

import json
import subprocess
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from smriti.utils import get_ffprobe_exe


@dataclass
class VideoMeta:
    path: str
    duration: float
    fps: float
    width: int
    height: int
    total_frames: int
    codec: str
    size_bytes: int


def probe_video(video_path: str | Path) -> VideoMeta:
    p = Path(video_path)
    size_bytes = p.stat().st_size
    ffprobe = get_ffprobe_exe()
    if ffprobe:
        try:
            cmd = [
                ffprobe,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(p),
            ]
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
            info = json.loads(out)
            vstream = next(
                (s for s in info.get("streams", []) if s.get("codec_type") == "video"),
                {},
            )
            fmt = info.get("format", {})
            fps_str = vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "25/1"
            num, den = fps_str.split("/") if "/" in fps_str else (fps_str, "1")
            fps = float(num) / max(1.0, float(den))
            duration = float(vstream.get("duration") or fmt.get("duration") or 0.0)
            width = int(vstream.get("width") or 0)
            height = int(vstream.get("height") or 0)
            nb_frames = int(vstream.get("nb_frames") or round(duration * fps))
            codec = str(vstream.get("codec_name") or "unknown")
            if duration > 0 and fps > 0:
                return VideoMeta(
                    path=str(p),
                    duration=duration,
                    fps=fps,
                    width=width,
                    height=height,
                    total_frames=nb_frames,
                    codec=codec,
                    size_bytes=size_bytes,
                )
        except Exception:
            pass

    # OpenCV fallback
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {p}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps <= 0:
        fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    codec = "".join(chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)).strip() or "unknown"
    cap.release()
    duration = total_frames / fps if total_frames > 0 else 0.0
    return VideoMeta(
        path=str(p),
        duration=duration,
        fps=fps,
        width=width,
        height=height,
        total_frames=total_frames,
        codec=codec,
        size_bytes=size_bytes,
    )


def extract_keyframes(video_path: str | Path, duration: float | None = None) -> list[float]:
    """Extract I-frame / keyframe timestamps in seconds using ffprobe (or uniform fallback)."""
    ffprobe = get_ffprobe_exe()
    if ffprobe:
        try:
            cmd = [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-skip_frame",
                "nokey",
                "-show_entries",
                "frame=pts_time,best_effort_timestamp_time",
                "-of",
                "csv=p=0",
                str(video_path),
            ]
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
            kfs: list[float] = []
            for line in out.splitlines():
                parts = [x.strip() for x in line.split(",") if x.strip() and x.strip() != "N/A"]
                if parts:
                    try:
                        kfs.append(float(parts[0]))
                    except ValueError:
                        continue
            if kfs:
                kfs = sorted(set(round(x, 3) for x in kfs if x >= 0.0))
                if kfs[0] > 0.05:
                    kfs.insert(0, 0.0)
                return kfs
        except Exception:
            pass

    if duration is None:
        duration = probe_video(video_path).duration
    step = 2.0
    return [round(t, 3) for t in np.arange(0.0, max(duration, 0.1), step)]


@dataclass
class WindowSample:
    start: float
    end: float
    center: float
    frames_rgb: list[np.ndarray]  # num_frames RGB arrays (H, W, 3)


def stream_windows_and_motion(
    video_path: str | Path,
    window_seconds: float = 4.0,
    stride_seconds: float = 1.0,
    num_frames: int = 16,
    target_size: tuple[int, int] = (224, 224),
    motion_width: int = 160,
) -> tuple[Iterator[WindowSample], dict[int, float], VideoMeta]:
    """Create a streaming generator over sliding windows + per-second motion tracker.

    Memory stays bounded O(window_seconds * decode_fps) regardless of video length.
    """
    meta = probe_video(video_path)
    motion_by_sec: dict[int, float] = {}

    def _generator() -> Iterator[WindowSample]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video {video_path}")

        fps = meta.fps if meta.fps > 0 else 25.0
        # Decode at most ~8 fps into the rolling buffer so RAM stays tiny and fast
        decode_fps = min(fps, 8.0)
        frame_step = max(1, int(round(fps / decode_fps)))
        effective_fps = fps / frame_step
        max_buf_frames = max(num_frames, int(round(window_seconds * effective_fps)) + 4)

        buf: deque[tuple[float, np.ndarray]] = deque(maxlen=max_buf_frames)
        prev_gray: np.ndarray | None = None
        sec_diffs: dict[int, list[float]] = {}

        next_emit_end = window_seconds
        frame_idx = 0

        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                if frame_idx % frame_step == 0:
                    t = frame_idx / fps
                    sec = int(t)

                    # Motion tracking on tiny grayscale image
                    h, w = frame_bgr.shape[:2]
                    mw = motion_width
                    mh = max(1, int(round(h * (mw / max(1, w)))))
                    small = cv2.resize(frame_bgr, (mw, mh), interpolation=cv2.INTER_AREA)
                    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
                    if prev_gray is not None:
                        diff = float(np.mean(np.abs(gray - prev_gray)))
                        sec_diffs.setdefault(sec, []).append(diff)
                        motion_by_sec[sec] = float(np.mean(sec_diffs[sec]))
                    else:
                        motion_by_sec.setdefault(sec, 0.0)
                    prev_gray = gray

                    # Resize for model input right away to keep RAM tiny
                    resized = cv2.resize(frame_bgr, target_size, interpolation=cv2.INTER_LINEAR)
                    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                    buf.append((t, rgb))

                    while t >= next_emit_end and len(buf) >= 2:
                        win_start = max(0.0, next_emit_end - window_seconds)
                        win_frames = [fr for ts, fr in buf if ts >= win_start - 1e-6]
                        if len(win_frames) >= 2:
                            sampled = _uniform_sample(win_frames, num_frames)
                            yield WindowSample(
                                start=round(win_start, 3),
                                end=round(next_emit_end, 3),
                                center=round(0.5 * (win_start + next_emit_end), 3),
                                frames_rgb=sampled,
                            )
                        next_emit_end += stride_seconds
                frame_idx += 1

            # Emit final tail window for short videos or trailing seconds
            actual_dur = max(meta.duration, frame_idx / fps)
            if len(buf) >= 2 and (next_emit_end - stride_seconds) < actual_dur - 0.5:
                win_start = max(0.0, actual_dur - window_seconds)
                win_frames = [fr for ts, fr in buf if ts >= win_start - 1e-6]
                if len(win_frames) >= 1:
                    yield WindowSample(
                        start=round(win_start, 3),
                        end=round(actual_dur, 3),
                        center=round(0.5 * (win_start + actual_dur), 3),
                        frames_rgb=_uniform_sample(win_frames, num_frames),
                    )
        finally:
            cap.release()

    return _generator(), motion_by_sec, meta


def _uniform_sample(frames: list[np.ndarray], count: int) -> list[np.ndarray]:
    if len(frames) == count:
        return frames
    idxs = np.linspace(0, len(frames) - 1, num=count, dtype=int)
    return [frames[int(i)] for i in idxs]
