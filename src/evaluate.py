"""
evaluate.py
===========

Evaluate the trained 3-class waste classifier on the held-out TEST set.

Outputs:
    * Keras ``evaluate()`` metrics to stdout.
    * ``outputs/classification_report.txt`` - per-class precision / recall / F1.
    * ``outputs/confusion_matrix.png``      - confusion matrix heatmap.
    * ``outputs/per_class_probs.csv``       - mean softmax prob per true class.

Run with:
    python -m src.evaluate
    python -m src.evaluate --ensemble
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from src import config
from src.classes import CLASS_LABELS
from src.data_loader import load_datasets

try:
    from api.config import municipal_ensemble_weights
except ImportError:  # pragma: no cover
    municipal_ensemble_weights = None


def _load_best_model(paths: tuple) -> tf.keras.Model:
    for path in paths:
        if path.exists():
            print(f"[evaluate] Loading model from {path}")
            return tf.keras.models.load_model(path, safe_mode=False)
    raise FileNotFoundError(f"No checkpoint found among: {[str(p) for p in paths]}")


def _collect_predictions(
    model: tf.keras.Model, test_ds: tf.data.Dataset
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (y_true_idx, y_pred_idx, y_prob[N, C]) for a 1-hot dataset."""
    probs_chunks, labels_chunks = [], []
    for batch_x, batch_y in test_ds:
        probs_chunks.append(model.predict(batch_x, verbose=0))
        labels_chunks.append(batch_y.numpy())
    y_prob = np.concatenate(probs_chunks, axis=0)
    y_true_oh = np.concatenate(labels_chunks, axis=0)

    y_true = np.argmax(y_true_oh, axis=1)
    y_pred = np.argmax(y_prob, axis=1)
    return y_true, y_pred, y_prob


def _collect_predictions_ensemble(
    model_m: tf.keras.Model,
    model_e: tf.keras.Model,
    test_ds: tf.data.Dataset,
    w_m: float,
    w_e: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probs_chunks, labels_chunks = [], []
    for batch_x, batch_y in test_ds:
        p_m = model_m.predict(batch_x, verbose=0)
        p_e = model_e.predict(batch_x, verbose=0)
        probs_chunks.append(w_m * np.asarray(p_m) + w_e * np.asarray(p_e))
        labels_chunks.append(batch_y.numpy())
    y_prob = np.concatenate(probs_chunks, axis=0)
    y_true_oh = np.concatenate(labels_chunks, axis=0)
    y_true = np.argmax(y_true_oh, axis=1)
    y_pred = np.argmax(y_prob, axis=1)
    return y_true, y_pred, y_prob


def _plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASS_LABELS)))
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_LABELS,
        yticklabels=CLASS_LABELS,
        cbar=False,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix - Test Set")
    plt.tight_layout()
    out = config.OUTPUTS_DIR / "confusion_matrix.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[evaluate] Saved confusion matrix to {out}")


def _save_per_class_probs(
    y_true: np.ndarray, y_prob: np.ndarray
) -> None:
    """Average softmax probability the model assigns to each class
    *when the true class is X* - diagnoses systematic confusion."""
    rows = []
    for i, true_label in enumerate(CLASS_LABELS):
        mask = y_true == i
        if not mask.any():
            continue
        mean_probs = y_prob[mask].mean(axis=0)
        rows.append({"true_class": true_label, **dict(zip(CLASS_LABELS, mean_probs))})
    df = pd.DataFrame(rows)
    out = config.OUTPUTS_DIR / "per_class_probs.csv"
    df.to_csv(out, index=False)
    print(f"[evaluate] Saved per-class probability table to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate municipal waste classifier on TEST.")
    parser.add_argument(
        "--ensemble",
        action="store_true",
        help="Blend MobileNet + EfficientNet softmax (default weights: env WASTE_ENSEMBLE_WEIGHT_* or 0.5/0.5).",
    )
    parser.add_argument(
        "--ensemble-weight-mobilenet",
        type=float,
        default=None,
        help="Override WASTE_ENSEMBLE_WEIGHT_MOBILENET for this run only.",
    )
    parser.add_argument(
        "--ensemble-weight-efficientnet",
        type=float,
        default=None,
        help="Override WASTE_ENSEMBLE_WEIGHT_EFFICIENTNET for this run only.",
    )
    args = parser.parse_args()

    _, _, test_ds = load_datasets()
    if args.ensemble_weight_mobilenet is None and args.ensemble_weight_efficientnet is None:
        if municipal_ensemble_weights is not None:
            w_m, w_e = municipal_ensemble_weights()
        else:
            w_m, w_e = 0.5, 0.5
    else:
        wm = (
            args.ensemble_weight_mobilenet
            if args.ensemble_weight_mobilenet is not None
            else 1.0
        )
        we_raw = (
            args.ensemble_weight_efficientnet
            if args.ensemble_weight_efficientnet is not None
            else 1.0
        )
        s = max(wm + we_raw, 1e-8)
        w_m, w_e = wm / s, we_raw / s

    def _pseudo_eval(model: tf.keras.Model) -> None:
        print("[evaluate] Running Keras evaluate()...")
        results = model.evaluate(test_ds, verbose=2, return_dict=True)
        for k, v in results.items():
            print(f"    {k}: {v:.4f}")

    if args.ensemble:
        m_paths = (config.BEST_MODEL_PATH, config.FINAL_MODEL_PATH)
        e_paths = (
            config.EFFICIENTNET_BEST_MODEL_PATH,
            config.EFFICIENTNET_FINAL_MODEL_PATH,
        )
        model_m = _load_best_model(m_paths)
        model_e = _load_best_model(e_paths)
        print(f"[evaluate] Ensemble weights: MobileNet={w_m:.4f}, EfficientNet={w_e:.4f}")
        _pseudo_eval(model_m)
        print("[evaluate] (Above metrics are MobileNet-only; below uses blended probabilities.)")
        print("[evaluate] Collecting per-sample predictions (ensemble)...")
        y_true, y_pred, y_prob = _collect_predictions_ensemble(
            model_m, model_e, test_ds, w_m, w_e
        )
    else:
        model = _load_best_model((config.BEST_MODEL_PATH, config.FINAL_MODEL_PATH))
        _pseudo_eval(model)
        print("[evaluate] Collecting per-sample predictions...")
        y_true, y_pred, y_prob = _collect_predictions(model, test_ds)

    report = classification_report(
        y_true, y_pred, target_names=CLASS_LABELS, digits=4
    )
    print("\nClassification report:\n", report)

    report_path = config.OUTPUTS_DIR / "classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(report)
    print(f"[evaluate] Saved classification report to {report_path}")

    _plot_confusion_matrix(y_true, y_pred)
    _save_per_class_probs(y_true, y_prob)


if __name__ == "__main__":
    main()
