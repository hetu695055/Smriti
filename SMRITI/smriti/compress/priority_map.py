"""Build gap-free, keyframe-snapped per-second priority maps (P0..P3)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PRIORITY_RANK = {"P0": 0, "P1": 1, "P2": 2, "P3": 3}  # lower number = higher quality


@dataclass
class PrioritySegment:
    start: float
    end: float
    priority: str  # P0, P1, P2, P3
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _snap_to_keyframe_left(t: float, keyframes: list[float]) -> float:
    candidates = [k for k in keyframes if k <= t + 1e-6]
    return float(candidates[-1]) if candidates else 0.0


def _snap_to_keyframe_right(t: float, keyframes: list[float], duration: float) -> float:
    candidates = [k for k in keyframes if k >= t - 1e-6]
    return float(min(duration, candidates[0])) if candidates else float(duration)


def build_priority_map(
    duration: float,
    events: list[dict[str, Any]],
    scores_by_sec: dict[int | str, float] | None,
    motion_by_sec: dict[int | str, float] | None,
    keyframes: list[float],
    p0_margin_before: float = 5.0,
    p0_margin_after: float = 5.0,
    p1_score_threshold: float = 0.28,
    p1_neighbor_seconds: float = 4.0,
    motion_active_threshold: float = 0.035,
    never_compress: bool = False,
    min_quality: str | None = None,
) -> list[PrioritySegment]:
    """Produce a contiguous priority map covering [0, duration] with no gaps.

    Safety rules:
    - If scores are missing (analysis failure), keep uncertain segments at P1 (never P2/P3).
    - Keyframe snapping always expands higher-priority segments (never shrinks P0).
    """
    total_sec = max(1, int(duration) + (1 if duration > int(duration) else 0))
    if never_compress:
        return [PrioritySegment(start=0.0, end=round(duration, 3), priority="P0", reason="camera_never_compress")]

    scores = {int(k): float(v) for k, v in (scores_by_sec or {}).items()}
    motion = {int(k): float(v) for k, v in (motion_by_sec or {}).items()}
    analysis_missing = len(scores) == 0

    sec_prio = ["P3"] * total_sec
    sec_reason = ["routine_idle"] * total_sec

    # 1. Base motion / uncertain classification per second
    for s in range(total_sec):
        if analysis_missing:
            sec_prio[s] = "P1"
            sec_reason[s] = "analysis_unavailable_safety_fallback"
            continue
        sc = scores.get(s, 0.0)
        mo = motion.get(s, 0.0)
        if sc >= p1_score_threshold:
            sec_prio[s] = "P1"
            sec_reason[s] = "uncertain_elevated_score"
        elif mo >= motion_active_threshold:
            sec_prio[s] = "P2"
            sec_reason[s] = "routine_active_motion"
        else:
            sec_prio[s] = "P3"
            sec_reason[s] = "routine_idle"

    # 2. P1 neighbor halo around incidents
    for evt in events:
        s0 = max(0, int(float(evt["start"]) - p0_margin_before - p1_neighbor_seconds))
        s1 = min(total_sec - 1, int(float(evt["end"]) + p0_margin_after + p1_neighbor_seconds))
        for s in range(s0, s1 + 1):
            if PRIORITY_RANK[sec_prio[s]] > PRIORITY_RANK["P1"]:
                sec_prio[s] = "P1"
                sec_reason[s] = f"incident_neighbor_{evt.get('label', 'event')}"

    # 3. P0 incidents + safety margin
    for evt in events:
        s0 = max(0, int(float(evt["start"]) - p0_margin_before))
        s1 = min(total_sec - 1, int(float(evt["end"]) + p0_margin_after))
        for s in range(s0, s1 + 1):
            sec_prio[s] = "P0"
            sec_reason[s] = f"incident_{evt.get('label', 'event')}"

    # 4. Enforce optional camera min_quality floor (e.g., "P1" or "P2")
    if min_quality in PRIORITY_RANK:
        floor_rank = PRIORITY_RANK[min_quality]
        for s in range(total_sec):
            if PRIORITY_RANK[sec_prio[s]] > floor_rank:
                sec_prio[s] = min_quality
                sec_reason[s] = f"camera_min_quality_{min_quality}"

    # 5. Merge adjacent seconds with identical priority
    raw_segs: list[PrioritySegment] = []
    cur_p = sec_prio[0]
    cur_r = sec_reason[0]
    cur_start = 0.0
    for s in range(1, total_sec):
        if sec_prio[s] != cur_p:
            raw_segs.append(PrioritySegment(cur_start, min(duration, float(s)), cur_p, cur_r))
            cur_p = sec_prio[s]
            cur_r = sec_reason[s]
            cur_start = float(s)
    raw_segs.append(PrioritySegment(cur_start, round(duration, 3), cur_p, cur_r))

    # 6. Snap boundaries to keyframes, always expanding the higher-priority side
    kfs = sorted(set([0.0] + [float(k) for k in keyframes if 0.0 <= float(k) <= duration] + [round(duration, 3)]))
    if len(raw_segs) <= 1:
        return raw_segs

    snapped = [PrioritySegment(s.start, s.end, s.priority, s.reason) for s in raw_segs]
    for i in range(len(snapped) - 1):
        left = snapped[i]
        right = snapped[i + 1]
        boundary = left.end
        if PRIORITY_RANK[left.priority] <= PRIORITY_RANK[right.priority]:
            # Left is higher or equal quality -> expand left rightward
            new_b = _snap_to_keyframe_right(boundary, kfs, duration)
        else:
            # Right is higher quality -> expand right leftward
            new_b = _snap_to_keyframe_left(boundary, kfs)
        new_b = max(left.start, min(right.end, new_b))
        left.end = round(new_b, 3)
        right.start = round(new_b, 3)

    # Filter zero-length segments produced by snapping
    final_segs = [s for s in snapped if (s.end - s.start) > 0.05]
    if final_segs:
        final_segs[0].start = 0.0
        final_segs[-1].end = round(duration, 3)
    return final_segs


def save_priority_map(segments: list[PrioritySegment], path: str | Path) -> None:
    Path(path).write_text(json.dumps([s.to_dict() for s in segments], indent=2), encoding="utf-8")
