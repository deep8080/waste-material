"""
data_loader_underwater.py
=========================

tf.data pipelines for the underwater debris classifier. Train and validation
come from separate directories (YOLO ``train`` / ``valid`` splits).
"""

from __future__ import annotations

import os

import tensorflow as tf

from src import config_underwater as config
from src.underwater_classes import UNDERWATER_FOLDER_NAMES


AUTOTUNE = tf.data.AUTOTUNE


def _augmentation_layer() -> tf.keras.Sequential:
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


def _mixup_batch(images, labels, alpha: float):
    batch_size = tf.shape(images)[0]
    gamma_a = tf.random.gamma((batch_size,), alpha)
    gamma_b = tf.random.gamma((batch_size,), alpha)
    lam = gamma_a / (gamma_a + gamma_b)
    lam_img = tf.reshape(lam, [batch_size, 1, 1, 1])
    lam_lbl = tf.reshape(lam, [batch_size, 1])
    idx = tf.random.shuffle(tf.range(batch_size))
    img_partner = tf.gather(images, idx)
    lbl_partner = tf.gather(labels, idx)
    mixed_imgs = lam_img * images + (1.0 - lam_img) * img_partner
    mixed_lbls = lam_lbl * labels + (1.0 - lam_lbl) * lbl_partner
    return mixed_imgs, mixed_lbls


def _prepare(
    dataset: tf.data.Dataset,
    *,
    augment: bool,
    mixup: bool,
    cache: bool,
) -> tf.data.Dataset:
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


def load_datasets() -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """Return (train_ds, val_ds, test_ds)."""
    train_ds = tf.keras.utils.image_dataset_from_directory(
        config.TRAIN_DIR,
        seed=config.SEED,
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        label_mode="categorical",
        class_names=UNDERWATER_FOLDER_NAMES,
        shuffle=True,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        config.VAL_DIR,
        seed=config.SEED,
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        label_mode="categorical",
        class_names=UNDERWATER_FOLDER_NAMES,
        shuffle=False,
    )

    if config.TEST_DIR.is_dir() and any(config.TEST_DIR.iterdir()):
        test_ds = tf.keras.utils.image_dataset_from_directory(
            config.TEST_DIR,
            seed=config.SEED,
            image_size=config.IMG_SIZE,
            batch_size=config.BATCH_SIZE,
            label_mode="categorical",
            class_names=UNDERWATER_FOLDER_NAMES,
            shuffle=False,
        )
    else:
        test_ds = val_ds

    train_ds = _prepare(
        train_ds,
        augment=True,
        mixup=True,
        cache=config.CACHE_TRAIN_DATASET,
    )
    val_ds = _prepare(val_ds, augment=False, mixup=False, cache=True)
    test_ds = _prepare(test_ds, augment=False, mixup=False, cache=True)

    return train_ds, val_ds, test_ds


def compute_class_weights(train_dir=config.TRAIN_DIR) -> dict[int, float]:
    counts: dict[int, int] = {}
    for idx, folder in enumerate(UNDERWATER_FOLDER_NAMES):
        cls_dir = train_dir / folder
        if not cls_dir.exists():
            counts[idx] = 0
            continue
        counts[idx] = sum(
            1 for f in os.listdir(cls_dir) if not f.startswith(".")
        )

    total = sum(counts.values())
    n_classes = config.NUM_CLASSES
    if total == 0:
        return {i: 1.0 for i in range(n_classes)}

    weights = {}
    for i, c in counts.items():
        weights[i] = total / (n_classes * c) if c > 0 else 1.0
    return weights
