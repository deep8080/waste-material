"""
train.py
========

Two-stage training pipeline for the 3-class waste classifier:

* **MobileNetV2** (default) — checkpoints ``models/mobilenetv2_waste*.keras``.
* **EfficientNetV2-B0** — ``models/efficientnetv2b0_waste*.keras`` for municipal ensembles.

Stages for each backbone: frozen backbone + head training, then partial unfreeze +
cosine LR.

Run::
    python -m src.train
    python -m src.train --backbone efficientnet
    python -m src.train --backbone all          # municipal MobileNet then EfficientNet
"""

from __future__ import annotations

import argparse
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
from src.model import (
    EFFICIENTNET_V2_B0_BACKBONE_LAYER_NAME,
    MOBILENET_BACKBONE_LAYER_NAME,
    backbone_and_conv_stack_for_finetune,
    build_efficientnet_model,
    build_model,
    compile_model,
)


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

def _callbacks(stage: str, *, best_path, csv_prefix: str) -> list[tf.keras.callbacks.Callback]:
    """Shared callback stack; checkpoint target and CSV prefix vary per backbone."""
    log_dir = config.LOG_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-{csv_prefix}-{stage}"
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_path),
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
            filename=str(config.OUTPUTS_DIR / f"{csv_prefix}_history_{stage}.csv"),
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

def _plot_history(history_df: pd.DataFrame, *, plot_filename: str) -> None:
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
    plot_path = config.OUTPUTS_DIR / plot_filename
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"[train] Saved training curves to {plot_path}")


# --------------------------------------------------------------------------- #
# Backbone training run
# --------------------------------------------------------------------------- #


def _train_single_backbone(
    *,
    label: str,
    build_fn,
    best_path,
    final_path,
    backbone_layer_name: str,
    finetune_slice: int,
    history_csv_out,
    curves_filename: str,
    csv_prefix: str,
    top_k_metric: int,
) -> None:
    print("[train] Loading datasets...")
    train_ds, val_ds, _ = load_datasets()

    print("[train] Computing class weights...")
    class_weight = compute_class_weights()
    print(f"[train] Class weights (per class index): {class_weight}")

    cw_for_fit = None if config.MIXUP_ALPHA > 0 else class_weight

    print(f"\n[train] ===== {label} — STAGE 1: Head (frozen backbone) =====")
    model = build_fn(fine_tune=False)
    compile_model(model, learning_rate=config.INITIAL_LR)
    model.summary(line_length=100)

    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.INITIAL_EPOCHS,
        class_weight=cw_for_fit,
        callbacks=_callbacks("stage1", best_path=best_path, csv_prefix=csv_prefix),
        verbose=2,
    )

    print(f"\n[train] ===== {label} — STAGE 2: Fine-tune (partial unfreeze) =====")
    model = tf.keras.models.load_model(best_path, safe_mode=False)

    _outer, conv = backbone_and_conv_stack_for_finetune(model, backbone_layer_name)
    _outer.trainable = True
    conv.trainable = True
    for layer in conv.layers[:finetune_slice]:
        layer.trainable = False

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
            tf.keras.metrics.TopKCategoricalAccuracy(k=top_k_metric, name="top2_accuracy"),
        ],
    )

    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.INITIAL_EPOCHS + config.FINETUNE_EPOCHS,
        initial_epoch=config.INITIAL_EPOCHS,
        class_weight=cw_for_fit,
        callbacks=_callbacks("stage2", best_path=best_path, csv_prefix=csv_prefix),
        verbose=2,
    )

    model.save(final_path)
    print(f"[train] Final model saved to {final_path}")

    history_df = pd.concat(
        [pd.DataFrame(history1.history), pd.DataFrame(history2.history)],
        ignore_index=True,
    )
    history_df.to_csv(history_csv_out, index=False)
    _plot_history(history_df, plot_filename=curves_filename)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train municipal waste classifier.")
    parser.add_argument(
        "--backbone",
        choices=("mobilenet", "efficientnet", "all"),
        default="mobilenet",
        help="Backbone(s) to train. Use `all` to train MobileNet then EfficientNet (ensemble towers).",
    )
    args = parser.parse_args()

    _seed_everything(config.SEED)
    _enable_mixed_precision()

    backbone = args.backbone
    nc = config.NUM_CLASSES
    top_k = min(3, nc) if nc > 1 else 1

    if backbone in ("mobilenet", "all"):
        _train_single_backbone(
            label="MobileNetV2",
            build_fn=build_model,
            best_path=config.BEST_MODEL_PATH,
            final_path=config.FINAL_MODEL_PATH,
            backbone_layer_name=MOBILENET_BACKBONE_LAYER_NAME,
            finetune_slice=config.FINETUNE_AT_LAYER,
            history_csv_out=config.HISTORY_PATH,
            curves_filename="training_curves.png",
            csv_prefix="mobilenet",
            top_k_metric=top_k,
        )

    if backbone in ("efficientnet", "all"):
        _train_single_backbone(
            label="EfficientNetV2-B0",
            build_fn=build_efficientnet_model,
            best_path=config.EFFICIENTNET_BEST_MODEL_PATH,
            final_path=config.EFFICIENTNET_FINAL_MODEL_PATH,
            backbone_layer_name=EFFICIENTNET_V2_B0_BACKBONE_LAYER_NAME,
            finetune_slice=config.EFFICIENTNET_FINETUNE_AT_LAYER,
            history_csv_out=config.OUTPUTS_DIR / "history_efficientnet.csv",
            curves_filename="training_curves_efficientnet.png",
            csv_prefix="efficientnet",
            top_k_metric=top_k,
        )


if __name__ == "__main__":
    main()
