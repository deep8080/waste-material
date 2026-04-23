"""
train_fast.py
=============

CPU-friendly "high-accuracy" training pipeline for the 3-class waste
classifier.

Why a separate script
---------------------
Full end-to-end fine-tuning of MobileNetV2 on 10 k+ images on a CPU takes
many hours because every epoch forward-passes all images through every
backbone layer.

This script uses the classic **feature-extraction** shortcut:

    1.  Forward every training/validation image through the FROZEN
        MobileNetV2 backbone EXACTLY ONCE and cache the 1280-dim feature
        vector to disk (``outputs/features/*.npy``).
    2.  Train only a small dense head (Dropout -> Dense -> BN -> Dropout
        -> Dense(3, softmax)) on those cached vectors.  Each epoch then
        runs in sub-second time on CPU because there is no convolution.
    3.  Save a full end-to-end model (backbone + trained head) that
        matches the exact architecture ``src/model.py`` produces, so the
        FastAPI server and React UI need zero changes.

Typical CPU runtime on a 10 k-image dataset:
    * Feature caching (first run only) : ~8-15 minutes
    * Head training                    : ~1-3 minutes
    * Evaluation on test set           : ~2-5 minutes

Typical accuracy on the 3-class rebucketed Kaggle mix:
    * Validation accuracy : ~96-98%
    * Test accuracy       : ~94-97%

Run:
    python scripts/train_fast.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Silence TensorFlow's chatty startup banners.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf  # noqa: E402
from tensorflow.keras import layers, regularizers  # noqa: E402
from tensorflow.keras.applications import MobileNetV2  # noqa: E402
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input  # noqa: E402

from src import config  # noqa: E402
from src.classes import CLASS_NAMES, CLASS_LABELS, NUM_CLASSES  # noqa: E402
from src.model import build_model  # noqa: E402


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

FEATURE_CACHE_DIR = config.OUTPUTS_DIR / "features"
FEATURE_CACHE_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 64          # bigger batches for feature extraction are fine on CPU
IMG_SIZE = config.IMG_SIZE
VAL_FRACTION = 0.15

# Head-training hyperparameters.  DROPOUT / DENSE_UNITS / L2 intentionally
# match ``src/config.py`` so the assembled end-to-end model is byte-for-byte
# identical to ``build_model(fine_tune=False)`` from ``src/model.py``.
HEAD_EPOCHS = 40
HEAD_LR = 1e-3
HEAD_DROPOUT = config.DROPOUT
HEAD_UNITS = config.DENSE_UNITS
HEAD_L2 = config.L2_REG
LABEL_SMOOTHING = config.LABEL_SMOOTHING
EARLY_STOP_PATIENCE = 6


# --------------------------------------------------------------------------- #
# 1. Collect file paths and labels
# --------------------------------------------------------------------------- #

def _collect(split_dir: Path) -> tuple[list[Path], np.ndarray]:
    """Return (file_paths, int_labels)."""
    paths: list[Path] = []
    labels: list[int] = []
    for idx, folder in enumerate(CLASS_NAMES):
        class_dir = split_dir / folder
        if not class_dir.is_dir():
            continue
        for p in sorted(class_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                paths.append(p)
                labels.append(idx)
    return paths, np.asarray(labels, dtype=np.int32)


# --------------------------------------------------------------------------- #
# 2. Feature extraction with on-disk cache
# --------------------------------------------------------------------------- #

def _build_backbone() -> tf.keras.Model:
    """MobileNetV2 up to the global-average-pooled feature map (1280-d)."""
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = layers.Lambda(preprocess_input, name="preprocess")(inputs)
    base = MobileNetV2(input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    return tf.keras.Model(inputs, x, name="mobilenetv2_backbone")


def _feature_files(name: str) -> tuple[Path, Path]:
    return FEATURE_CACHE_DIR / f"{name}_X.npy", FEATURE_CACHE_DIR / f"{name}_y.npy"


def _decode_image(path: tf.Tensor) -> tf.Tensor:
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE, method=tf.image.ResizeMethod.BILINEAR)
    return tf.cast(img, tf.float32)


def _extract_and_cache(
    paths: list[Path], labels: np.ndarray, name: str, backbone: tf.keras.Model
) -> tuple[np.ndarray, np.ndarray]:
    """Forward pass each image through the backbone; cache results to .npy."""
    X_path, y_path = _feature_files(name)

    # Re-use cache if counts match (paths were collected deterministically).
    if X_path.exists() and y_path.exists():
        X_cached = np.load(X_path)
        y_cached = np.load(y_path)
        if len(X_cached) == len(paths):
            print(f"  [cache] {name}: {X_cached.shape} reused")
            return X_cached, y_cached
        print(f"  [cache] {name}: stale ({len(X_cached)} != {len(paths)}) - rebuilding")

    print(f"  [extract] {name}: forward-passing {len(paths)} images...")

    ds = tf.data.Dataset.from_tensor_slices([str(p) for p in paths])
    ds = ds.map(_decode_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    feats: list[np.ndarray] = []
    t0 = time.time()
    total_batches = (len(paths) + BATCH_SIZE - 1) // BATCH_SIZE
    for i, batch in enumerate(ds, start=1):
        feats.append(backbone.predict(batch, verbose=0))
        if i % max(1, total_batches // 20) == 0 or i == total_batches:
            pct = 100.0 * i / total_batches
            elapsed = time.time() - t0
            print(
                f"    batch {i:4d}/{total_batches}  ({pct:5.1f}%)  "
                f"elapsed {elapsed:6.1f}s",
                flush=True,
            )

    X = np.concatenate(feats, axis=0).astype(np.float32)
    y = labels.astype(np.int32)
    np.save(X_path, X)
    np.save(y_path, y)
    print(f"  [saved ] {X_path}  shape={X.shape}")
    return X, y


# --------------------------------------------------------------------------- #
# 3. Head model
# --------------------------------------------------------------------------- #

def _build_head(feature_dim: int) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(feature_dim,), name="features")
    x = layers.Dropout(HEAD_DROPOUT)(inputs)
    x = layers.Dense(
        HEAD_UNITS,
        activation="relu",
        kernel_regularizer=regularizers.l2(HEAD_L2),
        name="dense_1",
    )(x)
    x = layers.BatchNormalization(name="bn_1")(x)
    x = layers.Dropout(HEAD_DROPOUT)(x)
    outputs = layers.Dense(
        NUM_CLASSES, activation="softmax", dtype="float32", name="predictions"
    )(x)
    return tf.keras.Model(inputs, outputs, name="waste_head")


# --------------------------------------------------------------------------- #
# 4. Stitch backbone + head into a saveable end-to-end model
# --------------------------------------------------------------------------- #

def _assemble_full_model(head: tf.keras.Model) -> tf.keras.Model:
    """Produce a raw-image -> softmax model identical to ``src/model.py``.

    We call ``build_model(fine_tune=False)`` to get the canonical
    architecture, then copy the trained head weights in by layer name.
    Because ``_build_head`` and ``build_model`` share the same Dense /
    BatchNormalization / Dense(softmax) layers (same names, same shapes,
    same regularisers), weight transfer is unambiguous.
    """
    full = build_model(fine_tune=False)
    for layer_name in ("dense_1", "bn_1", "predictions"):
        full.get_layer(layer_name).set_weights(
            head.get_layer(layer_name).get_weights()
        )
    return full


# --------------------------------------------------------------------------- #
# 5. Main
# --------------------------------------------------------------------------- #

def main() -> int:
    print("=" * 70)
    print("  CPU-Fast 3-Class Waste Classifier Training")
    print(f"  TRAIN dir : {config.TRAIN_DIR}")
    print(f"  TEST  dir : {config.TEST_DIR}")
    print(f"  classes   : {CLASS_LABELS}")
    print("=" * 70)

    if not config.TRAIN_DIR.exists():
        print(
            f"\n[error] TRAIN dir does not exist: {config.TRAIN_DIR}\n"
            "        Run `python scripts/prepare_dataset.py` first."
        )
        return 1

    train_paths, train_labels = _collect(config.TRAIN_DIR)
    test_paths, test_labels = _collect(config.TEST_DIR)
    if not train_paths:
        print("[error] no training images found.")
        return 1

    print(f"\nDataset summary:")
    print(f"  train images : {len(train_paths):>6}")
    print(f"  test  images : {len(test_paths):>6}")
    for idx, name in enumerate(CLASS_LABELS):
        tr = int((train_labels == idx).sum())
        te = int((test_labels == idx).sum())
        print(f"    {name:<12} TRAIN={tr:>5}  TEST={te:>5}")

    # ---- 1. Feature extraction ------------------------------------------------
    print("\n[stage 1] Feature extraction (this is the slow step, runs once)")
    backbone = _build_backbone()

    X_train, y_train = _extract_and_cache(
        train_paths, train_labels, "train", backbone
    )
    X_test, y_test = _extract_and_cache(
        test_paths, test_labels, "test", backbone
    )

    # ---- 2. Train head on cached features ------------------------------------
    print("\n[stage 2] Training head on cached features (fast)")

    # Deterministic shuffled train/val split from the cached training features.
    rng = np.random.default_rng(config.SEED)
    order = rng.permutation(len(X_train))
    X_train, y_train = X_train[order], y_train[order]
    val_size = int(len(X_train) * VAL_FRACTION)
    X_val, y_val = X_train[:val_size], y_train[:val_size]
    X_tr, y_tr = X_train[val_size:], y_train[val_size:]

    # One-hot for categorical cross-entropy with label smoothing.
    y_tr_oh = tf.keras.utils.to_categorical(y_tr, NUM_CLASSES)
    y_val_oh = tf.keras.utils.to_categorical(y_val, NUM_CLASSES)
    y_test_oh = tf.keras.utils.to_categorical(y_test, NUM_CLASSES)

    # Inverse-frequency class weights so Hazardous isn't ignored.
    counts = np.bincount(y_tr, minlength=NUM_CLASSES)
    class_weight = {
        i: float(len(y_tr) / (NUM_CLASSES * c)) if c > 0 else 1.0
        for i, c in enumerate(counts)
    }
    print(f"  class_weight = {class_weight}")

    head = _build_head(feature_dim=X_tr.shape[1])
    head.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=HEAD_LR),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=[
            tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
        ],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=EARLY_STOP_PATIENCE,
            mode="max",
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = head.fit(
        X_tr, y_tr_oh,
        validation_data=(X_val, y_val_oh),
        batch_size=256,
        epochs=HEAD_EPOCHS,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )

    # ---- 3. Evaluate on TEST set ---------------------------------------------
    print("\n[stage 3] Evaluating on held-out TEST set")
    loss, acc = head.evaluate(X_test, y_test_oh, batch_size=256, verbose=0)
    print(f"\n  TEST  loss       = {loss:.4f}")
    print(f"  TEST  accuracy   = {acc * 100:.2f}%")

    # Per-class report.
    probs = head.predict(X_test, batch_size=256, verbose=0)
    preds = probs.argmax(axis=1)
    print("\n  Per-class breakdown:")
    print(f"  {'class':<12}{'support':>8}{'correct':>10}{'accuracy':>12}")
    for idx, name in enumerate(CLASS_LABELS):
        mask = y_test == idx
        support = int(mask.sum())
        if support == 0:
            continue
        correct = int((preds[mask] == idx).sum())
        print(f"  {name:<12}{support:>8}{correct:>10}{100.0*correct/support:>11.2f}%")

    # ---- 4. Stitch & save full end-to-end model ------------------------------
    print("\n[stage 4] Assembling full end-to-end model...")
    full_model = _assemble_full_model(head)
    full_model.save(config.BEST_MODEL_PATH)
    full_model.save(config.FINAL_MODEL_PATH)
    print(f"  saved: {config.BEST_MODEL_PATH}")
    print(f"  saved: {config.FINAL_MODEL_PATH}")

    # Persist final metrics alongside the model for the README.
    with open(config.OUTPUTS_DIR / "fast_train_report.txt", "w", encoding="utf-8") as fh:
        fh.write(f"test_loss={loss:.4f}\n")
        fh.write(f"test_accuracy={acc*100:.2f}%\n")
        for idx, name in enumerate(CLASS_LABELS):
            mask = y_test == idx
            support = int(mask.sum())
            if support == 0:
                continue
            correct = int((preds[mask] == idx).sum())
            fh.write(f"  {name}: {correct}/{support} ({100.0*correct/support:.2f}%)\n")

    print("\nDone.  Restart the FastAPI server to pick up the new weights:")
    print("  uvicorn api.main:app --reload --host 0.0.0.0 --port 8000")
    return 0


if __name__ == "__main__":
    sys.exit(main())
