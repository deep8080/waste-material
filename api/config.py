"""API configuration (paths, limits, allowed upload types)."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODEL_DIR / "mobilenetv2_waste.keras"
FINAL_MODEL_PATH = MODEL_DIR / "mobilenetv2_waste_final.keras"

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

API_VERSION = "2.5.1"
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
