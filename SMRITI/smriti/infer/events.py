"""Temporal score smoothing, hysteresis thresholding, and event merging."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from smriti.utils import Taxonomy


@dataclass
class WindowPrediction:
    start: float
    end: float
    center: float
    binary_score: float
    class_probs: list[float]


@dataclass
class DetectedEvent:
    id: str
    start: float
    end: float
    start_hms: str
    end_hms: str
    label: str
    keywords: list[str]
    confidence: float
    secondary_labels: list[dict[str, Any]]
    thumbnail: str
    clip: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def median_smooth(scores: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    if len(scores) == 0 or kernel_size <= 1:
        return scores.copy()
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    pad = k // 2
    padded = np.pad(scores, (pad, pad), mode="edge")
    out = np.empty_like(scores, dtype=np.float32)
    for i in range(len(scores)):
        out[i] = float(np.median(padded[i : i + k]))
    return out


def build_events(
    predictions: list[WindowPrediction],
    taxonomy: Taxonomy,
    video_duration: float,
    smooth_kernel: int = 5,
    t_high: float = 0.58,
    t_low: float = 0.38,
    min_gap_seconds: float = 2.0,
    merge_gap_seconds: float = 3.0,
    min_event_seconds: float = 2.0,
) -> tuple[list[DetectedEvent], dict[int, float]]:
    """Convert window predictions into merged events and per-second abnormal scores."""
    if not predictions:
        total_sec = max(1, int(np.ceil(video_duration)))
        return [], {s: 0.0 for s in range(total_sec)}

    raw_scores = np.array([p.binary_score for p in predictions], dtype=np.float32)
    smoothed = median_smooth(raw_scores, kernel_size=smooth_kernel)

    # Hysteresis state machine
    active_spans: list[tuple[int, int]] = []
    in_event = False
    start_idx = 0
    low_start_time: float | None = None

    for i, (pred, s) in enumerate(zip(predictions, smoothed)):
        if not in_event:
            if s >= t_high:
                in_event = True
                start_idx = i
                low_start_time = None
        else:
            if s < t_low:
                if low_start_time is None:
                    low_start_time = pred.start
                if (pred.end - low_start_time) >= min_gap_seconds:
                    active_spans.append((start_idx, max(start_idx, i - 1)))
                    in_event = False
                    low_start_time = None
            else:
                low_start_time = None

    if in_event:
        active_spans.append((start_idx, len(predictions) - 1))

    # Convert index spans to time spans and merge close events
    raw_intervals: list[tuple[float, float, int, int]] = []
    for i0, i1 in active_spans:
        s_t = predictions[i0].start
        e_t = predictions[i1].end
        raw_intervals.append((s_t, e_t, i0, i1))

    merged: list[tuple[float, float, int, int]] = []
    for s_t, e_t, i0, i1 in raw_intervals:
        if merged and (s_t - merged[-1][1]) <= merge_gap_seconds:
            prev_s, _, prev_i0, _ = merged[-1]
            merged[-1] = (prev_s, max(merged[-1][1], e_t), prev_i0, i1)
        else:
            merged.append((s_t, e_t, i0, i1))

    # Filter short spikes and build event objects
    events: list[DetectedEvent] = []
    normal_id = taxonomy.by_name["normal"].id
    evt_counter = 1

    for s_t, e_t, i0, i1 in merged:
        if (e_t - s_t) < min_event_seconds:
            continue
        span_preds = predictions[i0 : i1 + 1]
        mean_probs = np.mean([p.class_probs for p in span_preds], axis=0)
        # Rank non-normal classes
        ranked = [
            (cid, float(mean_probs[cid]))
            for cid in range(len(mean_probs))
            if cid != normal_id
        ]
        ranked.sort(key=lambda x: x[1], reverse=True)
        top_cid, top_cprob = ranked[0] if ranked else (1, 0.5)
        top_info = taxonomy.by_id[top_cid]

        bin_conf = float(np.max(smoothed[i0 : i1 + 1]))
        secondary = [
            {"label": taxonomy.by_id[cid].name, "confidence": round(prob, 4)}
            for cid, prob in ranked[1:3]
            if prob >= 0.12
        ]

        eid = f"evt_{evt_counter:04d}"
        evt_counter += 1
        events.append(
            DetectedEvent(
                id=eid,
                start=round(s_t, 2),
                end=round(min(video_duration, e_t), 2),
                start_hms=taxonomy.format_hms(s_t),
                end_hms=taxonomy.format_hms(min(video_duration, e_t)),
                label=top_info.name,
                keywords=top_info.keywords,
                confidence=round(float(max(bin_conf, top_cprob)), 4),
                secondary_labels=secondary,
                thumbnail=f"thumbs/{eid}.jpg",
                clip=f"clips/{eid}.mp4",
            )
        )

    # Per-second abnormal score map (max smoothed score covering each second)
    total_sec = max(1, int(np.ceil(video_duration)))
    sec_scores: dict[int, float] = {s: 0.0 for s in range(total_sec)}
    for pred, s in zip(predictions, smoothed):
        s_i = max(0, int(np.floor(pred.start)))
        e_i = min(total_sec - 1, int(np.floor(pred.end)))
        for sec in range(s_i, e_i + 1):
            sec_scores[sec] = max(sec_scores[sec], round(float(s), 4))

    return events, sec_scores
