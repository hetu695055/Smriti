import numpy as np

from smriti.compress.priority_map import build_priority_map
from smriti.infer.events import WindowPrediction, build_events
from smriti.models.fusion import fuse_window_scores
from smriti.models.yolo_specialists import apply_n_of_m_gate
from smriti.utils import Taxonomy


def test_hysteresis_and_merging():
    tax = Taxonomy("configs/labels.yaml")
    # Simulate 30s video with one fight burst around 8..16s
    preds = []
    for t in range(27):
        is_evt = 8 <= t <= 15
        bin_s = 0.85 if is_evt else 0.1
        probs = [0.9, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01, 0.02]
        if is_evt:
            probs = [0.05, 0.85, 0.02, 0.02, 0.01, 0.02, 0.01, 0.02]
        preds.append(WindowPrediction(start=float(t), end=float(t + 4), center=float(t + 2), binary_score=bin_s, class_probs=probs))

    events, sec_scores = build_events(preds, tax, video_duration=30.0)
    assert len(events) == 1
    assert events[0].label == "fight"
    assert events[0].start <= 10.0
    assert events[0].end >= 14.0
    assert len(sec_scores) == 30


def test_priority_map_gap_free_and_keyframe_expansion():
    events = [{"id": "evt_0001", "start": 20.0, "end": 26.0, "label": "fight"}]
    scores = {s: 0.1 for s in range(60)}
    for s in range(20, 27):
        scores[s] = 0.9
    motion = {s: (0.08 if 40 <= s < 50 else 0.005) for s in range(60)}
    keyframes = [0.0, 12.0, 18.0, 24.0, 33.0, 40.0, 50.0, 60.0]

    segs = build_priority_map(
        duration=60.0,
        events=events,
        scores_by_sec=scores,
        motion_by_sec=motion,
        keyframes=keyframes,
    )
    assert segs[0].start == 0.0
    assert segs[-1].end == 60.0
    for a, b in zip(segs, segs[1:]):
        assert abs(a.end - b.start) < 1e-6

    p0_segs = [s for s in segs if s.priority == "P0"]
    assert len(p0_segs) >= 1
    # P0 must fully contain [15, 31] (20-5 to 26+5) and expand to keyframes (12..33)
    assert p0_segs[0].start <= 15.0
    assert p0_segs[0].end >= 31.0


def test_priority_map_safety_fallback_on_missing_scores():
    segs = build_priority_map(
        duration=20.0,
        events=[],
        scores_by_sec=None,
        motion_by_sec=None,
        keyframes=[0.0, 10.0, 20.0],
    )
    assert all(s.priority == "P1" for s in segs)


def test_n_of_m_gate_and_fusion():
    assert apply_n_of_m_gate([0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1], threshold=0.35, n=4, m=8) == 0.0
    gated = apply_n_of_m_gate([0.8, 0.7, 0.1, 0.6, 0.75, 0.1, 0.1, 0.1], threshold=0.35, n=4, m=8)
    assert gated > 0.6

    probs = np.array([0.8, 0.1, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01], dtype=np.float32)
    names = ["normal", "fight", "robbery_theft", "weapon_shooting", "fire_explosion", "accident", "stampede_crowd", "vandalism_arrest"]
    f_bin, f_cls = fuse_window_scores(0.2, probs, names, {"fire_explosion": 0.85, "weapon_shooting": 0.0})
    assert f_bin > 0.7
    assert f_cls[4] > probs[4]
