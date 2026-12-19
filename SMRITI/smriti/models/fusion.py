"""Score fusion combining video classifier probabilities with specialist YOLO detections."""

from __future__ import annotations

import numpy as np


def fuse_window_scores(
    binary_prob: float,
    class_probs: np.ndarray,
    class_names: list[str],
    specialist_scores: dict[str, float],
    specialist_weight: float = 0.45,
) -> tuple[float, np.ndarray]:
    """Fuse video classifier outputs with specialist object detections.

    - If a gated specialist (fire_explosion / weapon_shooting) fires strongly,
      boost both the binary anomaly probability and the corresponding class prob.
    - If fight + weapon co-occur, boost weapon_shooting / robbery awareness.
    """
    fused_probs = class_probs.astype(np.float32).copy()
    name_to_idx = {name: i for i, name in enumerate(class_names)}

    max_spec = 0.0
    for spec_cls, spec_conf in specialist_scores.items():
        if spec_conf <= 0.0 or spec_cls not in name_to_idx:
            continue
        idx = name_to_idx[spec_cls]
        fused_probs[idx] = max(float(fused_probs[idx]), spec_conf * 0.9 + float(fused_probs[idx]) * 0.1)
        max_spec = max(max_spec, float(spec_conf))

    # Cross-modal boost: fight + weapon -> elevate weapon_shooting
    if "fight" in name_to_idx and "weapon_shooting" in name_to_idx:
        fight_p = float(fused_probs[name_to_idx["fight"]])
        weapon_s = float(specialist_scores.get("weapon_shooting", 0.0))
        if fight_p > 0.4 and weapon_s > 0.35:
            w_idx = name_to_idx["weapon_shooting"]
            fused_probs[w_idx] = min(1.0, max(float(fused_probs[w_idx]), 0.5 * (fight_p + weapon_s)))

    # Normalize class distribution softly while preserving binary score
    total = float(fused_probs.sum())
    if total > 0:
        fused_probs = fused_probs / total

    fused_binary = max(
        float(binary_prob),
        min(1.0, (1.0 - specialist_weight) * float(binary_prob) + specialist_weight * max_spec + (0.35 if max_spec >= 0.5 else 0.0)),
    )
    return float(np.clip(fused_binary, 0.0, 1.0)), fused_probs
