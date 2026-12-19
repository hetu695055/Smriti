"""YOLOv8 specialist detectors for fire/smoke and weapons with N-of-M frame gating."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class SpecialistHit:
    category: str  # "fire_explosion" or "weapon_shooting"
    raw_label: str
    confidence: float
    frame_index: int


class YoloSpecialistEnsemble:
    """Runs optional YOLOv8 fire/smoke and weapon detectors on sampled frames."""

    # Map COCO fallback class names if custom specialist weights aren't loaded yet
    COCO_WEAPON_PROXIES = {"knife", "scissors", "baseball bat"}

    def __init__(
        self,
        fire_weights: str | Path | None = None,
        weapon_weights: str | Path | None = None,
        conf_threshold: float = 0.35,
        consecutive_n: int = 4,
        consecutive_m: int = 8,
        device: str = "cpu",
        enabled: bool = True,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.consecutive_n = consecutive_n
        self.consecutive_m = consecutive_m
        self.device = device
        self.enabled = enabled
        self.fire_model = None
        self.weapon_model = None
        self.coco_fallback = None

        if not enabled:
            return

        try:
            from ultralytics import YOLO
        except ImportError:
            return

        if fire_weights and Path(fire_weights).exists():
            self.fire_model = YOLO(str(fire_weights))
        if weapon_weights and Path(weapon_weights).exists():
            self.weapon_model = YOLO(str(weapon_weights))
        elif self.weapon_model is None:
            # Lightweight COCO yolov8n fallback if cached locally (never crash if offline)
            local_coco = Path("yolov8n.pt")
            if local_coco.exists():
                self.coco_fallback = YOLO(str(local_coco))

    def detect_window(self, frames_rgb: list[np.ndarray]) -> dict[str, float]:
        """Run detectors over a window's frames (T, H, W, 3) and apply N-of-M gating.

        Returns per-specialist confidence in [0, 1] after N-of-M consecutive gating.
        """
        scores = {"fire_explosion": 0.0, "weapon_shooting": 0.0}
        if not self.enabled or len(frames_rgb) == 0:
            return scores

        if self.fire_model is not None:
            scores["fire_explosion"] = self._run_model_gated(
                self.fire_model, frames_rgb, target_names=None
            )
        if self.weapon_model is not None:
            scores["weapon_shooting"] = self._run_model_gated(
                self.weapon_model, frames_rgb, target_names=None
            )
        elif self.coco_fallback is not None:
            scores["weapon_shooting"] = self._run_model_gated(
                self.coco_fallback, frames_rgb, target_names=self.COCO_WEAPON_PROXIES
            )
        return scores

    def _run_model_gated(
        self,
        model,
        frames_rgb: list[np.ndarray],
        target_names: set[str] | None,
    ) -> float:
        results = model.predict(
            frames_rgb,
            conf=self.conf_threshold,
            device=self.device,
            verbose=False,
        )
        per_frame_max: list[float] = []
        for r in results:
            best = 0.0
            if r.boxes is not None and len(r.boxes) > 0:
                names = r.names
                for cls_idx, conf in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                    cls_name = str(names.get(int(cls_idx), "")).lower()
                    if target_names is None or cls_name in target_names:
                        best = max(best, float(conf))
            per_frame_max.append(best)

        return apply_n_of_m_gate(
            per_frame_max,
            threshold=self.conf_threshold,
            n=self.consecutive_n,
            m=self.consecutive_m,
        )


def apply_n_of_m_gate(
    frame_scores: list[float],
    threshold: float = 0.35,
    n: int = 4,
    m: int = 8,
) -> float:
    """Require at least `n` hits >= `threshold` within any sliding window of `m` frames."""
    if not frame_scores:
        return 0.0
    m = min(m, len(frame_scores))
    n = min(n, m)
    best_avg = 0.0
    for start in range(0, len(frame_scores) - m + 1):
        sub = frame_scores[start : start + m]
        hits = [s for s in sub if s >= threshold]
        if len(hits) >= n:
            best_avg = max(best_avg, float(sum(hits) / len(hits)))
    return best_avg
