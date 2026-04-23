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
"""

from __future__ import annotations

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


def _load_best_model() -> tf.keras.Model:
    path = (
        config.BEST_MODEL_PATH
        if config.BEST_MODEL_PATH.exists()
        else config.FINAL_MODEL_PATH
    )
    print(f"[evaluate] Loading model from {path}")
    return tf.keras.models.load_model(path, safe_mode=False)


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
    _, _, test_ds = load_datasets()
    model = _load_best_model()

    print("[evaluate] Running Keras evaluate()...")
    results = model.evaluate(test_ds, verbose=2, return_dict=True)
    for k, v in results.items():
        print(f"    {k}: {v:.4f}")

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
