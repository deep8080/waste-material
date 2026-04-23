"""
config_underwater.py
===================

Training paths and hyperparameters for the 15-class underwater debris
classifier. Prepared data lives under ``data/UNDERWATER_CLASSIFICATION``
(flat image folders per class), built from the YOLO export via
``python -m src.prepare_underwater_dataset``.
"""

from __future__ import annotations

import os
from pathlib import Path

from src.underwater_classes import NUM_UNDERWATER_CLASSES, UNDERWATER_FOLDER_NAMES


def _default_batch_size() -> int:
    env = os.environ.get("WASTE_UNDERWATER_BATCH_SIZE") or os.environ.get(
        "WASTE_BATCH_SIZE"
    )
    if env:
        return max(1, int(env))
    try:
        import tensorflow as tf

        if tf.config.list_physical_devices("GPU"):
            return 24
    except Exception:
        pass
    return 8


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "UNDERWATER_CLASSIFICATION"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "valid"
TEST_DIR = DATA_DIR / "test"

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
LOG_DIR = OUTPUTS_DIR / "tb_logs_underwater"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
IMG_CHANNELS = 3
BATCH_SIZE = _default_batch_size()
SEED = 42

CACHE_TRAIN_DATASET = os.environ.get("WASTE_CACHE_TRAIN", "").lower() in (
    "1",
    "true",
    "yes",
)

NUM_CLASSES = NUM_UNDERWATER_CLASSES
CLASS_NAMES = list(UNDERWATER_FOLDER_NAMES)

INITIAL_EPOCHS = 12
INITIAL_LR = 1e-3

FINETUNE_EPOCHS = 22
FINETUNE_LR = 1e-4
FINETUNE_AT_LAYER = -40

DROPOUT = 0.35
DENSE_UNITS = 256
L2_REG = 1e-4
LABEL_SMOOTHING = 0.05

EARLYSTOP_PATIENCE = 7
REDUCELR_PATIENCE = 3
MIN_LR = 1e-7

AUG_ROTATION = 0.2
AUG_ZOOM = 0.2
AUG_CONTRAST = 0.25
AUG_BRIGHTNESS = 0.22
AUG_TRANSLATION = 0.12
MIXUP_ALPHA = 0.15

USE_MIXED_PRECISION = True

MODEL_NAME = "mobilenetv2_underwater"
BEST_MODEL_PATH = MODELS_DIR / f"{MODEL_NAME}.keras"
FINAL_MODEL_PATH = MODELS_DIR / f"{MODEL_NAME}_final.keras"
HISTORY_PATH = OUTPUTS_DIR / "history_underwater.csv"
