"""
Secondary contamination layer for dry-recycling quality control.

Runs **after** the primary MobileNetV2 3-bin classifier. It does **not** change
the winning class; it adds a contamination score and may flag
**Reject / Special Handling** when dry recyclables appear soiled, wet, or
mixed with organic signals (e.g. greasy cardboard, food-stained plastic).

The scorer combines:
  * class probabilities (organic mass “pulling” on a recyclable prediction),
  * a blur / low-texture proxy (wet paper, grease smoothing),
  * saturation / uneven colour (stains).

Replace with a trained binary head or segmentation model when you have labels.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

DEFAULT_CONTAMINATION_THRESHOLD = float(
    os.environ.get("CONTAMINATION_THRESHOLD", "0.58")
)


def _laplacian_variance(gray: np.ndarray) -> float:
    """Variance of a discrete Laplacian — higher usually means sharper / dryer paper."""
    g = gray.astype(np.float64) / 255.0
    lap = (
        np.roll(g, 1, 0)
        + np.roll(g, -1, 0)
        + np.roll(g, 1, 1)
        + np.roll(g, -1, 1)
        - 4.0 * g
    )
    core = lap[1:-1, 1:-1]
    return float(np.var(core))


def _saturation_map(rgb: np.ndarray) -> np.ndarray:
    """Per-pixel saturation in [0, 1] (HSV-style, vectorised)."""
    r = rgb[..., 0].astype(np.float64)
    g = rgb[..., 1].astype(np.float64)
    b = rgb[..., 2].astype(np.float64)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    denom = np.where(mx < 1e-6, 1.0, mx)
    return np.where(mx < 1e-6, 0.0, (mx - mn) / denom)


def estimate_contamination(
    rgb_batch: np.ndarray,
    prob_dict: dict[str, float],
    primary_label: str,
    *,
    threshold: float | None = None,
) -> dict[str, Any]:
    """
    Args:
        rgb_batch: Model input batch ``(1, H, W, 3)`` float32 RGB in **0–255**
            (same tensor as MobileNet preprocessing input).
        prob_dict: Softmax (or legacy) class probabilities.
        primary_label: Winning class from the primary classifier.
        threshold: Override env ``CONTAMINATION_THRESHOLD``.

    Returns:
        Dict with ``contamination_score``, ``contaminated``, ``reject_special_handling``,
        ``routing_note``, and compact ``signals`` for debugging / UI tooltips.
    """
    t = (
        float(threshold)
        if threshold is not None
        else DEFAULT_CONTAMINATION_THRESHOLD
    )

    img = np.clip(rgb_batch[0], 0.0, 255.0)
    gray = img.mean(axis=2)
    lap_var = _laplacian_variance(gray)
    # Normalised “wet / greasy blur” proxy: sharp images → lap_var larger.
    blur_norm = 1.0 - min(1.0, lap_var / 0.012)
    blur_norm = float(np.clip(blur_norm, 0.0, 1.0))

    sat = _saturation_map(img)
    sat_mean = float(np.mean(sat))
    sat_std = float(np.std(sat))
    stain_norm = float(np.clip(sat_mean * 0.55 + sat_std * 2.2, 0.0, 1.0))

    p_org = float(prob_dict.get("Organic", 0.0))
    p_rec = float(prob_dict.get("Recyclable", 0.0))
    p_haz = float(prob_dict.get("Hazardous", 0.0))

    sorted_probs = sorted(prob_dict.values(), reverse=True)
    margin = (
        float(sorted_probs[0] - sorted_probs[1])
        if len(sorted_probs) >= 2
        else 1.0
    )
    uncertainty_boost = max(0.0, 0.22 * (0.28 - margin)) if margin < 0.28 else 0.0

    if primary_label == "Recyclable":
        model_mix = 0.48 * p_org + 0.12 * p_haz + 0.22 * max(0.0, 1.0 - p_rec)
        vision = 0.34 * blur_norm + 0.28 * stain_norm
        score = float(np.clip(model_mix + vision + uncertainty_boost, 0.0, 1.0))
    elif primary_label == "Organic":
        # Compostables can be wet; dampen scores — still surface borderline paper-in-organic.
        model_mix = 0.18 * p_rec + 0.12 * max(0.0, 1.0 - p_org)
        vision = 0.28 * blur_norm + 0.2 * stain_norm
        score = float(
            np.clip((model_mix + vision) * 0.62 + uncertainty_boost * 0.35, 0.0, 1.0)
        )
    else:
        # Hazardous: vision-only soft cue; do not drive “recycling reject” semantics.
        score = float(
            np.clip(0.22 * blur_norm + 0.18 * stain_norm + 0.08 * p_org, 0.0, 1.0)
        )

    contaminated = score >= t
    # Municipal rule: contaminated material must not go in clean dry recycling.
    reject_special_handling = contaminated and primary_label == "Recyclable"
    routing_note = "Reject / Special Handling" if reject_special_handling else None

    return {
        "contamination_score": round(score, 4),
        "contamination_threshold": round(t, 4),
        "contaminated": contaminated,
        "reject_special_handling": reject_special_handling,
        "routing_note": routing_note,
        "signals": {
            "blur_proxy": round(blur_norm, 4),
            "stain_proxy": round(stain_norm, 4),
            "laplacian_var": round(lap_var, 6),
            "p_organic": round(p_org, 4),
            "p_recyclable": round(p_rec, 4),
            "top2_margin": round(margin, 4),
        },
    }
