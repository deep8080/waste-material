"""API configuration (paths, limits, allowed upload types)."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODEL_DIR / "mobilenetv2_waste.keras"
FINAL_MODEL_PATH = MODEL_DIR / "mobilenetv2_waste_final.keras"

EFFICIENTNET_BEST_MODEL_PATH = MODEL_DIR / "efficientnetv2b0_waste.keras"
EFFICIENTNET_FINAL_MODEL_PATH = MODEL_DIR / "efficientnetv2b0_waste_final.keras"

UNDERWATER_BEST_MODEL_PATH = MODEL_DIR / "mobilenetv2_underwater.keras"
UNDERWATER_FINAL_MODEL_PATH = MODEL_DIR / "mobilenetv2_underwater_final.keras"

IMG_SIZE = (224, 224)

ALLOWED_CONTENT_TYPES = frozenset(
    {
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/bmp",
        "image/webp",
    }
)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

API_VERSION = "2.6.0"
CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "*").split(",")


def _env_flag(name: str, *, default: bool) -> bool:
    raw = (os.environ.get(name) or "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    return default


# If no underwater weights exist, build a random-head MobileNetV2 skeleton at startup (same as
# `python -m src.make_dummy_underwater_model`). Disable in production with WASTE_AUTO_UNDERWATER_PLACEHOLDER=0.
AUTO_UNDERWATER_PLACEHOLDER = _env_flag(
    "WASTE_AUTO_UNDERWATER_PLACEHOLDER", default=True
)

# If underwater .keras exists but ``load_model`` fails (wrong TF/Keras vs file), delete and rebuild placeholder.
REBUILD_UNDERWATER_IF_LOAD_FAILS = _env_flag(
    "WASTE_REBUILD_UNDERWATER_IF_LOAD_FAILS", default=True
)

# Ensemble: softmax average of municipal MobileNet + EfficientNet when both checkpoints load.
# WASTE_MUNICIPAL_ENSEMBLE=auto — use ensemble if EfficientNet loads; force off with ``0``.


def municipal_ensemble_policy() -> str:
    raw = (os.environ.get("WASTE_MUNICIPAL_ENSEMBLE") or "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return "off"
    if raw in ("1", "true", "yes", "on"):
        return "on"
    return "auto"


def municipal_ensemble_weights() -> tuple[float, float]:
    """Return (mobilenet, efficientnet) softmax blend weights (sum normalized to 1)."""
    def _parse(name: str, default: float) -> float:
        raw = os.environ.get(name)
        if raw is None or str(raw).strip() == "":
            return default
        try:
            return float(raw)
        except ValueError:
            return default

    w_m = max(0.0, _parse("WASTE_ENSEMBLE_WEIGHT_MOBILENET", 1.0))
    w_e = max(0.0, _parse("WASTE_ENSEMBLE_WEIGHT_EFFICIENTNET", 1.0))
    s = w_m + w_e
    if s <= 0:
        return 0.5, 0.5
    return w_m / s, w_e / s
