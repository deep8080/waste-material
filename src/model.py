"""
model.py
========

MobileNetV2-based N-class classifier for waste categorisation.

Architectural choices aimed at "higher-tier" training:
    * MobileNetV2 backbone (ImageNet weights) - lightweight, deployable.
    * Built-in preprocessing via a Lambda layer so the SavedModel is
      self-contained (callers only pass raw uint8/float arrays).
    * Two-stage training: frozen backbone -> partial unfreeze.
    * Wider dense head + dropout + L2 regularisation for generalisation.
    * Softmax output with `NUM_CLASSES` units (supports 3-class out of the box;
      the class list comes from ``src.classes``).
    * Uses label smoothing in the loss (Keras supports this directly on
      ``CategoricalCrossentropy``) - an easy accuracy win on noisy labels.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, regularizers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from src import config
from src.classes import NUM_CLASSES


def build_model(
    fine_tune: bool = False,
    *,
    num_classes: int | None = None,
    model_name: str | None = None,
    cfg: object | None = None,
) -> tf.keras.Model:
    """Build the full Keras model.

    Args:
        fine_tune: if False, MobileNetV2 is frozen (Stage 1, head-only training).
                   If True, the top ``FINETUNE_AT_LAYER`` layers are unfrozen
                   for Stage 2 fine-tuning.
        num_classes: override output dimension (defaults to ``cfg.NUM_CLASSES`` or municipal
                     ``src.classes.NUM_CLASSES``).
        model_name: override Keras model name (defaults to ``config.MODEL_NAME``).
        cfg: optional settings module (e.g. ``src.config_underwater``); defaults to ``src.config``.
    """
    c = cfg if cfg is not None else config
    default_nc = int(getattr(c, "NUM_CLASSES", NUM_CLASSES))
    nc = default_nc if num_classes is None else int(num_classes)
    mname = c.MODEL_NAME if model_name is None else model_name
    inputs = tf.keras.Input(
        shape=(*c.IMG_SIZE, c.IMG_CHANNELS), name="image"
    )

    # MobileNetV2 expects pixel values scaled to [-1, 1]; baking the preprocess
    # call into the graph keeps the saved model self-contained.
    x = layers.Lambda(preprocess_input, name="preprocess")(inputs)

    base = MobileNetV2(
        input_shape=(*c.IMG_SIZE, c.IMG_CHANNELS),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = fine_tune
    if fine_tune:
        # Freeze everything except the last `FINETUNE_AT_LAYER` layers.
        for layer in base.layers[: c.FINETUNE_AT_LAYER]:
            layer.trainable = False

    x = base(x, training=fine_tune)
    x = layers.GlobalAveragePooling2D(name="gap")(x)

    # Wider head with regularisation and batch-norm for smoother training.
    x = layers.Dropout(c.DROPOUT, name="dropout_1")(x)
    x = layers.Dense(
        c.DENSE_UNITS,
        activation="relu",
        kernel_regularizer=regularizers.l2(c.L2_REG),
        name="dense_1",
    )(x)
    x = layers.BatchNormalization(name="bn_1")(x)
    x = layers.Dropout(c.DROPOUT, name="dropout_2")(x)

    # Softmax head sized by the canonical class list.  dtype="float32" keeps
    # outputs numerically stable even when mixed precision is on.
    outputs = layers.Dense(
        nc,
        activation="softmax",
        dtype="float32",
        name="predictions",
    )(x)

    return tf.keras.Model(inputs, outputs, name=mname)


def compile_model(
    model: tf.keras.Model,
    learning_rate: float,
    *,
    cfg: object | None = None,
) -> None:
    """Configure optimiser, label-smoothed loss, and multi-class metrics."""
    c = cfg if cfg is not None else config
    out = model.output_shape[-1]
    nc = int(out) if out is not None else NUM_CLASSES
    top_k = min(3, nc) if nc > 1 else 1
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(
            label_smoothing=c.LABEL_SMOOTHING
        ),
        metrics=[
            tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
            tf.keras.metrics.TopKCategoricalAccuracy(k=top_k, name="top2_accuracy"),
        ],
    )
