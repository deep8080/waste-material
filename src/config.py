"""
config.py
=========

Central configuration for the 3-class waste-classification project.

Pulls the canonical class list from ``src.classes`` so there is only one
place to change when the class set evolves (e.g. adding Glass or E-waste
as dedicated classes in future revisions).
"""

from __future__ import annotations

import os
from pathlib import Path

from src.classes import CLASS_LABELS, CLASS_NAMES, NUM_CLASSES


def _default_batch_size() -> int:
    """Smaller batches on CPU avoid MobileNet OOM; GPU can use 32."""
    env = os.environ.get("WASTE_BATCH_SIZE")
    if env:
        return max(1, int(env))
    try:
        import tensorflow as tf

        if tf.config.list_physical_devices("GPU"):
            return 32
    except Exception:
        pass
    return 8


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "DATASET"
TRAIN_DIR = DATA_DIR / "TRAIN"
TEST_DIR = DATA_DIR / "TEST"

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
LOG_DIR = OUTPUTS_DIR / "tb_logs"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Data pipeline
# --------------------------------------------------------------------------- #
IMG_SIZE = (224, 224)
IMG_CHANNELS = 3
BATCH_SIZE = _default_batch_size()
SEED = 42

# Caching the full training set in RAM after decode+augment blows memory on
# laptops (10k+ images). Val/test sets are small enough to cache safely.
CACHE_TRAIN_DATASET = os.environ.get("WASTE_CACHE_TRAIN", "").lower() in (
    "1",
    "true",
    "yes",
)

# 3-class setup -- pulled from src/classes.py so it stays in sync.
# CLASS_NAMES  -> folder names on disk ("O", "R", "H")
# CLASS_LABELS -> display labels ("Organic", "Recyclable", "Hazardous")


# --------------------------------------------------------------------------- #
# Training schedule (higher-tier defaults)
# --------------------------------------------------------------------------- #
# Stage 1 - backbone frozen, head only
INITIAL_EPOCHS = 15
INITIAL_LR = 1e-3

# Stage 2 - partial fine-tuning with cosine decay
FINETUNE_EPOCHS = 25
FINETUNE_LR = 1e-4
FINETUNE_AT_LAYER = -40     # un-freeze last 40 layers of MobileNetV2
# EfficientNetV2-B0 — last ~50 conv blocks (depth differs from MobileNet).
EFFICIENTNET_FINETUNE_AT_LAYER = -50

# Regularisation / head capacity
DROPOUT = 0.35
DENSE_UNITS = 192
L2_REG = 1e-4
LABEL_SMOOTHING = 0.05       # softens one-hot targets -> better generalisation

# Early stopping & LR scheduling
EARLYSTOP_PATIENCE = 7
REDUCELR_PATIENCE = 3
MIN_LR = 1e-7

# Augmentation strength
AUG_ROTATION = 0.18           # ±18% of 360°  ~ ±65°
AUG_ZOOM = 0.18
AUG_CONTRAST = 0.25
AUG_BRIGHTNESS = 0.2
AUG_TRANSLATION = 0.1
MIXUP_ALPHA = 0.2             # set to 0 to disable MixUp

# Auto-detect GPU and flip on mixed precision for ~2x faster training.
USE_MIXED_PRECISION = True


# --------------------------------------------------------------------------- #
# Artifacts
# --------------------------------------------------------------------------- #
MODEL_NAME = "mobilenetv2_waste"
BEST_MODEL_PATH = MODELS_DIR / f"{MODEL_NAME}.keras"
FINAL_MODEL_PATH = MODELS_DIR / f"{MODEL_NAME}_final.keras"

# Second tower for municipal ensemble (train with ``python -m src.train --backbone efficientnet``).
EFFICIENTNET_MODEL_NAME = "efficientnetv2b0_waste"
EFFICIENTNET_BEST_MODEL_PATH = MODELS_DIR / f"{EFFICIENTNET_MODEL_NAME}.keras"
EFFICIENTNET_FINAL_MODEL_PATH = MODELS_DIR / f"{EFFICIENTNET_MODEL_NAME}_final.keras"
HISTORY_PATH = OUTPUTS_DIR / "history.csv"
