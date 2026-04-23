"""
data_loader.py
==============

tf.data pipelines for the 3-class waste dataset (Organic / Recyclable /
Hazardous).

Pipeline features ("higher-tier"):
    * `image_dataset_from_directory` with one-hot labels (``label_mode="categorical"``).
    * Stronger augmentation stack: flip, rotation, zoom, translation,
      contrast, brightness.
    * Optional **MixUp** augmentation (controlled by ``config.MIXUP_ALPHA``)
      to reduce overfitting and boost calibration.
    * Val/test are cached in memory for speed; training skips cache by default
      (set ``WASTE_CACHE_TRAIN=1``) to avoid RAM exhaustion on CPU.
    * Inverse-frequency class weights (handles imbalance when Hazardous
      samples are scarce - which they usually are).
"""

from __future__ import annotations

import os

import tensorflow as tf

from src import config
from src.classes import CLASS_NAMES, NUM_CLASSES


AUTOTUNE = tf.data.AUTOTUNE


# --------------------------------------------------------------------------- #
# Augmentation layers
# --------------------------------------------------------------------------- #

def _augmentation_layer() -> tf.keras.Sequential:
    """Data augmentation applied only during training."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(config.AUG_ROTATION),
            tf.keras.layers.RandomZoom(config.AUG_ZOOM),
            tf.keras.layers.RandomTranslation(
                config.AUG_TRANSLATION, config.AUG_TRANSLATION
            ),
            tf.keras.layers.RandomContrast(config.AUG_CONTRAST),
            tf.keras.layers.RandomBrightness(config.AUG_BRIGHTNESS),
        ],
        name="augmentation",
    )


# --------------------------------------------------------------------------- #
# MixUp: y' = lam*y1 + (1-lam)*y2 with lam ~ Beta(alpha, alpha)
# --------------------------------------------------------------------------- #

def _mixup_batch(images, labels, alpha: float):
    """Apply MixUp to a single batch (images already float32, labels one-hot)."""
    batch_size = tf.shape(images)[0]
    # Sample mixing coefficient from a Beta distribution.
    gamma_a = tf.random.gamma((batch_size,), alpha)
    gamma_b = tf.random.gamma((batch_size,), alpha)
    lam = gamma_a / (gamma_a + gamma_b)

    lam_img = tf.reshape(lam, [batch_size, 1, 1, 1])
    lam_lbl = tf.reshape(lam, [batch_size, 1])

    # Random partner index for each example in the batch.
    idx = tf.random.shuffle(tf.range(batch_size))
    img_partner = tf.gather(images, idx)
    lbl_partner = tf.gather(labels, idx)

    mixed_imgs = lam_img * images + (1.0 - lam_img) * img_partner
    mixed_lbls = lam_lbl * labels + (1.0 - lam_lbl) * lbl_partner
    return mixed_imgs, mixed_lbls


# --------------------------------------------------------------------------- #
# Dataset assembly
# --------------------------------------------------------------------------- #

def _prepare(
    dataset: tf.data.Dataset,
    *,
    augment: bool,
    mixup: bool,
    cache: bool,
) -> tf.data.Dataset:
    """Optionally cache (val/test only by default), then prefetch."""
    if augment:
        aug = _augmentation_layer()
        dataset = dataset.map(
            lambda x, y: (aug(x, training=True), y),
            num_parallel_calls=AUTOTUNE,
        )
    if mixup and config.MIXUP_ALPHA > 0:
        alpha = config.MIXUP_ALPHA
        dataset = dataset.map(
            lambda x, y: _mixup_batch(x, y, alpha),
            num_parallel_calls=AUTOTUNE,
        )
    if cache:
        dataset = dataset.cache()
    return dataset.prefetch(buffer_size=AUTOTUNE)


def load_datasets(
    validation_split: float = 0.15,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """Return (train_ds, val_ds, test_ds) as 3-class one-hot tf.data pipelines.

    The ``TRAIN`` folder is split into train / val; ``TEST`` stays untouched.
    """
    train_ds = tf.keras.utils.image_dataset_from_directory(
        config.TRAIN_DIR,
        validation_split=validation_split,
        subset="training",
        seed=config.SEED,
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        label_mode="categorical",
        class_names=CLASS_NAMES,
        shuffle=True,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        config.TRAIN_DIR,
        validation_split=validation_split,
        subset="validation",
        seed=config.SEED,
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        label_mode="categorical",
        class_names=CLASS_NAMES,
        shuffle=False,
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        config.TEST_DIR,
        seed=config.SEED,
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        label_mode="categorical",
        class_names=CLASS_NAMES,
        shuffle=False,
    )

    train_ds = _prepare(
        train_ds,
        augment=True,
        mixup=True,
        cache=config.CACHE_TRAIN_DATASET,
    )
    val_ds = _prepare(val_ds, augment=False, mixup=False, cache=True)
    test_ds = _prepare(test_ds, augment=False, mixup=False, cache=True)

    return train_ds, val_ds, test_ds


# --------------------------------------------------------------------------- #
# Class weights -- Hazardous samples are usually the rarest
# --------------------------------------------------------------------------- #

def compute_class_weights(train_dir=config.TRAIN_DIR) -> dict[int, float]:
    """Inverse-frequency weights so minority classes aren't ignored."""
    counts: dict[int, int] = {}
    for idx, folder in enumerate(CLASS_NAMES):
        cls_dir = train_dir / folder
        if not cls_dir.exists():
            counts[idx] = 0
            continue
        counts[idx] = sum(
            1 for f in os.listdir(cls_dir) if not f.startswith(".")
        )

    total = sum(counts.values())
    if total == 0:
        return {i: 1.0 for i in range(NUM_CLASSES)}

    n_classes = NUM_CLASSES
    weights = {}
    for i, c in counts.items():
        # Guard against zero-sample classes during bootstrap.
        weights[i] = total / (n_classes * c) if c > 0 else 1.0
    return weights
