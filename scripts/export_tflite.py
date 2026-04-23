#!/usr/bin/env python3
"""
Export the trained Keras MobileNetV2 waste classifier to TensorFlow Lite.

The training graph includes a Lambda layer that applies MobileNetV2's
``preprocess_input`` (scale RGB [0,255] float to [-1, 1]). The converted
model keeps that preprocessing inside the graph, so the Flutter app should
feed **float32 RGB values in 0–255** (same as ``api.main._prepare_image``).

Class index order (must match ``src/classes.py`` / ``CLASS_LABELS``):
    0 -> Organic
    1 -> Recyclable
    2 -> Hazardous

Usage (from repo root):
    python scripts/export_tflite.py
    python scripts/export_tflite.py --out models/mobilenetv2_waste.tflite
    python scripts/export_tflite.py --copy-assets mobile/waste_classifier/assets/models

Optional float16 quantisation (smaller file, slight accuracy loss):
    python scripts/export_tflite.py --float16
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tensorflow as tf  # noqa: E402

from src.classes import CLASS_LABELS  # noqa: E402

MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_KERAS = MODEL_DIR / "mobilenetv2_waste.keras"
ALT_KERAS = MODEL_DIR / "mobilenetv2_waste_final.keras"


def _load_keras_model():
    for path in (DEFAULT_KERAS, ALT_KERAS):
        if path.exists():
            print(f"[export] Loading Keras model: {path}")
            return tf.keras.models.load_model(path, safe_mode=False)
    raise FileNotFoundError(
        f"No model at {DEFAULT_KERAS} or {ALT_KERAS}. "
        "Train with `python -m src.train` or place a compatible .keras file in ./models/."
    )


def export_tflite(
    out_path: Path,
    *,
    float16: bool = False,
) -> None:
    model = _load_keras_model()
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    if float16:
        converter.target_spec.supported_types = [tf.float16]

    tflite_model = converter.convert()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_model)
    print(f"[export] Wrote {out_path} ({len(tflite_model) / 1024 / 1024:.2f} MiB)")

    # Inspect I/O for mobile integration
    interp = tf.lite.Interpreter(model_content=tflite_model)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    print("[export] Input:", inp["shape"], inp["dtype"].__name__)
    print("[export] Output:", out["shape"], out["dtype"].__name__)
    print("[export] Labels (index order):", CLASS_LABELS)


def write_labels_txt(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(CLASS_LABELS) + "\n", encoding="utf-8")
    print(f"[export] Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export waste classifier to TFLite")
    parser.add_argument(
        "--out",
        type=Path,
        default=MODEL_DIR / "mobilenetv2_waste.tflite",
        help="Output .tflite path",
    )
    parser.add_argument(
        "--float16",
        action="store_true",
        help="Apply default quantisation + float16 weights",
    )
    parser.add_argument(
        "--copy-assets",
        type=Path,
        default=None,
        help="If set, copy .tflite + labels.txt into this directory (e.g. Flutter assets/models)",
    )
    args = parser.parse_args()

    export_tflite(args.out, float16=args.float16)
    labels_path = args.out.parent / "labels.txt"
    write_labels_txt(labels_path)

    if args.copy_assets:
        dest = args.copy_assets
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.out, dest / "waste_mobilenet_v2.tflite")
        shutil.copy2(labels_path, dest / "labels.txt")
        print(f"[export] Copied model + labels to {dest}")


if __name__ == "__main__":
    main()
