"""
predict.py
==========

Run 3-class predictions on a single image or a folder of images.

Examples:
    python -m src.predict --image samples/images/recyclable__cardboard_02.jpg
    python -m src.predict --folder samples/images
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from src import config
from src import contamination as waste_contamination
from src.classes import CLASSES, CLASS_LABELS, get_class


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _load_model() -> tf.keras.Model:
    path = (
        config.BEST_MODEL_PATH
        if config.BEST_MODEL_PATH.exists()
        else config.FINAL_MODEL_PATH
    )
    if not path.exists():
        raise FileNotFoundError(
            "No trained model found. Train first with `python -m src.train`."
        )
    return tf.keras.models.load_model(path, safe_mode=False)


def _prepare(image_path: Path) -> np.ndarray:
    img = tf.keras.utils.load_img(image_path, target_size=config.IMG_SIZE)
    arr = tf.keras.utils.img_to_array(img)
    return np.expand_dims(arr, axis=0)


def predict_image(
    model: tf.keras.Model, image_path: Path
) -> tuple[str, float, dict[str, float], np.ndarray]:
    """Return (label, confidence, full probability dict, input batch for QC)."""
    batch = _prepare(image_path)
    probs = model.predict(batch, verbose=0).ravel()
    idx = int(np.argmax(probs))
    label = CLASS_LABELS[idx]
    confidence = float(probs[idx])
    prob_dict = {CLASS_LABELS[i]: float(p) for i, p in enumerate(probs)}
    return label, confidence, prob_dict, batch


def _format_line(path: Path, label: str, conf: float) -> str:
    info = get_class(label)
    return (
        f"{path.name:40s} -> {label:<11s} {info.emoji}  "
        f"{info.bin_color_name:<5s} bin  (conf {conf:.2f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Waste classifier inference.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="Path to a single image.")
    group.add_argument("--folder", type=str, help="Path to a folder of images.")
    args = parser.parse_args()

    model = _load_model()

    if args.image:
        path = Path(args.image)
        label, conf, probs, batch = predict_image(model, path)
        print(_format_line(path, label, conf))
        print("  probabilities:", {k: round(v, 3) for k, v in probs.items()})
        qc = waste_contamination.estimate_contamination(batch, probs, label)
        print(
            f"  contamination: score={qc['contamination_score']:.3f} "
            f"threshold={qc['contamination_threshold']:.3f} "
            f"reject={qc['reject_special_handling']}"
        )
        return

    folder = Path(args.folder)
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not paths:
        print(f"No images found in {folder}")
        return
    for path in paths:
        label, conf, _, _ = predict_image(model, path)
        print(_format_line(path, label, conf))


if __name__ == "__main__":
    main()
