"""
train.py
========

Two-stage training pipeline for the 3-class MobileNetV2 waste classifier.

    Stage 1 : backbone frozen, train the head on frozen features.
    Stage 2 : unfreeze the top ~40 layers and fine-tune at a lower LR.

Higher-tier features included:
    * Reproducible seeding for NumPy + TensorFlow.
    * Mixed-precision training on GPU (~2x speedup, minor numerical changes).
    * Cosine-decay learning-rate schedule for Stage 2.
    * Stronger augmentation + optional MixUp (configured in data_loader).
    * Label smoothing in the loss (see model.compile_model).
    * Callbacks: ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger,
      TensorBoard for full visibility into the training run.
    * Training curves are written as a PNG and the full history to CSV.

Run with:
    python -m src.train
"""

from __future__ import annotations

import random
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from src import config
from src.data_loader import compute_class_weights, load_datasets
from src.model import build_model, compile_model


# --------------------------------------------------------------------------- #
# Environment setup
# --------------------------------------------------------------------------- #

def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.keras.utils.set_random_seed(seed)


def _enable_mixed_precision() -> bool:
    """Flip on mixed precision when a GPU is available."""
    if not config.USE_MIXED_PRECISION:
        return False
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        return False
    try:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        print("[train] Mixed precision enabled (mixed_float16)")
        return True
    except Exception as exc:  # pragma: no cover
        print(f"[train] Mixed precision setup failed: {exc}")
        return False


# --------------------------------------------------------------------------- #
# Callbacks
# --------------------------------------------------------------------------- #

def _callbacks(stage: str) -> list[tf.keras.callbacks.Callback]:
    """Shared callback stack; only the log file name differs per stage."""
    log_dir = config.LOG_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-{stage}"
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(config.BEST_MODEL_PATH),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.EARLYSTOP_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=config.REDUCELR_PATIENCE,
            min_lr=config.MIN_LR,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            filename=str(config.OUTPUTS_DIR / f"history_{stage}.csv"),
            append=False,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=str(log_dir),
            histogram_freq=1,
        ),
    ]


def _cosine_lr_schedule(
    initial_lr: float, total_epochs: int, warmup_epochs: int = 1
) -> tf.keras.optimizers.schedules.LearningRateSchedule:
    """Warm-up for one epoch, then cosine decay towards MIN_LR."""
    warmup_steps = warmup_epochs
    decay_steps = max(total_epochs - warmup_epochs, 1)
    return tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=initial_lr,
        decay_steps=decay_steps,
        alpha=config.MIN_LR / initial_lr,
        warmup_steps=warmup_steps,
        warmup_target=initial_lr,
    )


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #

def _plot_history(history_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history_df["accuracy"], label="train")
    axes[0].plot(history_df["val_accuracy"], label="val")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(history_df["loss"], label="train")
    axes[1].plot(history_df["val_loss"], label="val")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plot_path = config.OUTPUTS_DIR / "training_curves.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"[train] Saved training curves to {plot_path}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    _seed_everything(config.SEED)
    _enable_mixed_precision()

    print("[train] Loading datasets...")
    train_ds, val_ds, _ = load_datasets()

    print("[train] Computing class weights...")
    class_weight = compute_class_weights()
    print(f"[train] Class weights (per class index): {class_weight}")

    # MixUp mixes labels, so passing class_weight would be meaningless.
    # Use class weights only when MixUp is off.
    cw_for_fit = None if config.MIXUP_ALPHA > 0 else class_weight

    # ------------------------- Stage 1: head training ------------------------
    print("\n[train] ===== STAGE 1: Head training (frozen backbone) =====")
    model = build_model(fine_tune=False)
    compile_model(model, learning_rate=config.INITIAL_LR)
    model.summary(line_length=100)

    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.INITIAL_EPOCHS,
        class_weight=cw_for_fit,
        callbacks=_callbacks("stage1"),
        verbose=2,
    )

    # ------------------------- Stage 2: fine-tuning --------------------------
    print("\n[train] ===== STAGE 2: Fine-tuning (partial unfreeze) =====")
    model = tf.keras.models.load_model(config.BEST_MODEL_PATH, safe_mode=False)

    # Unfreeze the backbone's top layers.
    base = model.get_layer("mobilenetv2_1.00_224")
    base.trainable = True
    for layer in base.layers[: config.FINETUNE_AT_LAYER]:
        layer.trainable = False

    # Cosine-decay LR for the fine-tune stage -> smoother convergence.
    lr_schedule = _cosine_lr_schedule(
        initial_lr=config.FINETUNE_LR,
        total_epochs=config.FINETUNE_EPOCHS,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
        loss=tf.keras.losses.CategoricalCrossentropy(
            label_smoothing=config.LABEL_SMOOTHING
        ),
        metrics=[
            tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
            tf.keras.metrics.TopKCategoricalAccuracy(k=2, name="top2_accuracy"),
        ],
    )

    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.INITIAL_EPOCHS + config.FINETUNE_EPOCHS,
        initial_epoch=config.INITIAL_EPOCHS,
        class_weight=cw_for_fit,
        callbacks=_callbacks("stage2"),
        verbose=2,
    )

    # Persist the final model (after restore_best_weights from EarlyStopping).
    model.save(config.FINAL_MODEL_PATH)
    print(f"[train] Final model saved to {config.FINAL_MODEL_PATH}")

    # Combine + save history.
    history_df = pd.concat(
        [pd.DataFrame(history1.history), pd.DataFrame(history2.history)],
        ignore_index=True,
    )
    history_df.to_csv(config.HISTORY_PATH, index=False)
    _plot_history(history_df)


if __name__ == "__main__":
    main()
