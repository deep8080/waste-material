"""
make_dummy_underwater_model.py
===============================

Save a valid 15-class MobileNetV2 skeleton to ``models/mobilenetv2_underwater.keras``
so FastAPI ``POST /underwater`` can run before you train on real data.

Predictions are not meaningful until ``python -m src.train_underwater``.

Run:
    python -m src.make_dummy_underwater_model
"""

from __future__ import annotations

from src import config_underwater as uw_config
from src.model import build_model


def main() -> None:
    print("[dummy] Building 15-class underwater MobileNetV2 skeleton...")
    uw_config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model = build_model(fine_tune=False, cfg=uw_config)
    model.save(uw_config.BEST_MODEL_PATH)
    print(f"[dummy] Saved dummy underwater model to {uw_config.BEST_MODEL_PATH}")
    print(
        "[dummy] Retrain with `python -m src.train_underwater` after preparing data."
    )


if __name__ == "__main__":
    main()
