"""
Waste Classification (Organic vs Recyclable) with MobileNetV2 Transfer Learning.

A single, self-contained TensorFlow/Keras script that performs:
  1. Data loading + preprocessing + augmentation
  2. Two-stage transfer learning (feature-extraction -> fine-tuning)
  3. Evaluation on the held-out TEST set with confusion matrix & report

Expected dataset layout (Kaggle: techsash/waste-classification-data):
    data/
    └── DATASET/
        ├── TRAIN/
        │   ├── O/   (organic)
        │   └── R/   (recyclable)
        └── TEST/
            ├── O/
            └── R/

Run:
    python train_waste_classifier.py
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from tensorflow.keras import layers, regularizers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ============================================================================
# 1. CONFIGURATION
# ============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "DATASET"
TRAIN_DIR = DATA_DIR / "TRAIN"
TEST_DIR = DATA_DIR / "TEST"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
IMG_CHANNELS = 3
BATCH_SIZE = 32
SEED = 42
VALIDATION_SPLIT = 0.15

CLASS_NAMES = ["O", "R"]                         # folder names
CLASS_LABELS = {"O": "Organic", "R": "Recyclable"}

INITIAL_EPOCHS = 10                              # Stage 1: frozen backbone
FINETUNE_EPOCHS = 10                             # Stage 2: partial unfreeze
INITIAL_LR = 1e-3
FINETUNE_LR = 1e-5
FINETUNE_AT_LAYER = -30                          # unfreeze last 30 layers

DROPOUT = 0.3
DENSE_UNITS = 128
L2_REG = 1e-4

BEST_MODEL_PATH = MODELS_DIR / "mobilenetv2_waste.keras"
FINAL_MODEL_PATH = MODELS_DIR / "mobilenetv2_waste_final.keras"

AUTOTUNE = tf.data.AUTOTUNE
tf.keras.utils.set_random_seed(SEED)


# ============================================================================
# 2. DATA PREPROCESSING
# ============================================================================
def build_augmentation() -> tf.keras.Sequential:
    """Augmentation pipeline — active only in training mode."""
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
        ],
        name="augmentation",
    )


def _prepare(ds: tf.data.Dataset, *, augment: bool) -> tf.data.Dataset:
    if augment:
        aug = build_augmentation()
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=AUTOTUNE)
    return ds.cache().prefetch(AUTOTUNE)


def load_datasets() -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    if not TRAIN_DIR.exists() or not TEST_DIR.exists():
        raise FileNotFoundError(
            f"Dataset not found. Expected {TRAIN_DIR} and {TEST_DIR}.\n"
            "Download from Kaggle: techsash/waste-classification-data"
        )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        validation_split=VALIDATION_SPLIT,
        subset="training",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        class_names=CLASS_NAMES,
        shuffle=True,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        validation_split=VALIDATION_SPLIT,
        subset="validation",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        class_names=CLASS_NAMES,
        shuffle=False,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        class_names=CLASS_NAMES,
        shuffle=False,
    )

    return (
        _prepare(train_ds, augment=True),
        _prepare(val_ds, augment=False),
        _prepare(test_ds, augment=False),
    )


def compute_class_weights() -> dict[int, float]:
    """Inverse-frequency class weights to handle mild imbalance."""
    counts = {}
    for idx, cls in enumerate(CLASS_NAMES):
        cls_dir = TRAIN_DIR / cls
        counts[idx] = len([f for f in os.listdir(cls_dir) if not f.startswith(".")])
    total = sum(counts.values())
    n = len(counts)
    weights = {i: total / (n * c) for i, c in counts.items()}
    print(f"[data] Class counts: {counts}")
    print(f"[data] Class weights: {weights}")
    return weights


# ============================================================================
# 3. MODEL — MobileNetV2 with a custom head
# ============================================================================
def build_model(fine_tune: bool = False) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(*IMG_SIZE, IMG_CHANNELS), name="image")
    x = layers.Lambda(preprocess_input, name="preprocess")(inputs)

    base = MobileNetV2(
        input_shape=(*IMG_SIZE, IMG_CHANNELS),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = fine_tune
    if fine_tune:
        for layer in base.layers[:FINETUNE_AT_LAYER]:
            layer.trainable = False

    x = base(x, training=fine_tune)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(DROPOUT)(x)
    x = layers.Dense(
        DENSE_UNITS,
        activation="relu",
        kernel_regularizer=regularizers.l2(L2_REG),
    )(x)
    x = layers.Dropout(DROPOUT)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="prediction")(x)

    return tf.keras.Model(inputs, outputs, name="mobilenetv2_waste")


def compile_model(model: tf.keras.Model, lr: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )


def make_callbacks() -> list[tf.keras.callbacks.Callback]:
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(BEST_MODEL_PATH),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
    ]


# ============================================================================
# 4. TRAINING (two-stage transfer learning)
# ============================================================================
def train(
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    class_weight: dict[int, float],
) -> tf.keras.callbacks.History:
    # --- Stage 1: frozen backbone ---
    print("\n=== STAGE 1: Feature extraction (backbone frozen) ===")
    model = build_model(fine_tune=False)
    compile_model(model, lr=INITIAL_LR)
    model.summary(line_length=100)

    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=INITIAL_EPOCHS,
        class_weight=class_weight,
        callbacks=make_callbacks(),
        verbose=2,
    )

    # --- Stage 2: fine-tuning ---
    print("\n=== STAGE 2: Fine-tuning (partial unfreeze) ===")
    model = tf.keras.models.load_model(BEST_MODEL_PATH)
    base = model.get_layer("mobilenetv2_1.00_224")
    base.trainable = True
    for layer in base.layers[:FINETUNE_AT_LAYER]:
        layer.trainable = False
    compile_model(model, lr=FINETUNE_LR)

    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=INITIAL_EPOCHS + FINETUNE_EPOCHS,
        initial_epoch=INITIAL_EPOCHS,
        class_weight=class_weight,
        callbacks=make_callbacks(),
        verbose=2,
    )

    model.save(FINAL_MODEL_PATH)
    print(f"[train] Final model saved to {FINAL_MODEL_PATH}")

    combined = {k: h1.history[k] + h2.history[k] for k in h1.history}
    plot_history(combined)
    return combined


def plot_history(history: dict) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(history["accuracy"], label="train")
    ax[0].plot(history["val_accuracy"], label="val")
    ax[0].set_title("Accuracy"); ax[0].set_xlabel("Epoch"); ax[0].legend()

    ax[1].plot(history["loss"], label="train")
    ax[1].plot(history["val_loss"], label="val")
    ax[1].set_title("Loss"); ax[1].set_xlabel("Epoch"); ax[1].legend()

    plt.tight_layout()
    out = OUTPUTS_DIR / "training_curves.png"
    plt.savefig(out, dpi=150); plt.close()
    print(f"[train] Training curves saved to {out}")


# ============================================================================
# 5. EVALUATION
# ============================================================================
def evaluate(test_ds: tf.data.Dataset) -> None:
    path = BEST_MODEL_PATH if BEST_MODEL_PATH.exists() else FINAL_MODEL_PATH
    print(f"\n=== EVALUATION — loading model from {path} ===")
    model = tf.keras.models.load_model(path)

    metrics = model.evaluate(test_ds, verbose=2, return_dict=True)
    print("Test metrics:")
    for k, v in metrics.items():
        print(f"    {k}: {v:.4f}")

    y_true, y_prob = [], []
    for batch_x, batch_y in test_ds:
        y_prob.append(model.predict(batch_x, verbose=0).ravel())
        y_true.append(batch_y.numpy().ravel())
    y_true = np.concatenate(y_true).astype(int)
    y_prob = np.concatenate(y_prob)
    y_pred = (y_prob >= 0.5).astype(int)

    target_names = [CLASS_LABELS[c] for c in CLASS_NAMES]
    report = classification_report(y_true, y_pred, target_names=target_names, digits=4)
    auc = roc_auc_score(y_true, y_prob)
    print("\nClassification report:\n", report)
    print(f"ROC-AUC: {auc:.4f}")

    report_path = OUTPUTS_DIR / "classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(report)
        fh.write(f"\nROC-AUC: {auc:.4f}\n")
    print(f"[eval] Report saved to {report_path}")

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=target_names, yticklabels=target_names, cbar=False,
    )
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.title("Confusion Matrix — Test Set")
    plt.tight_layout()
    cm_path = OUTPUTS_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=150); plt.close()
    print(f"[eval] Confusion matrix saved to {cm_path}")


# ============================================================================
# 6. ENTRY POINT
# ============================================================================
def main() -> None:
    print(f"TensorFlow {tf.__version__}")
    gpus = tf.config.list_physical_devices("GPU")
    print(f"GPUs available: {len(gpus)} -> {gpus}")

    train_ds, val_ds, test_ds = load_datasets()
    class_weight = compute_class_weights()

    train(train_ds, val_ds, class_weight)
    evaluate(test_ds)


if __name__ == "__main__":
    main()
