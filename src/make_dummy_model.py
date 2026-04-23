"""
make_dummy_model.py
===================

Build a MobileNetV2 3-class model with ImageNet-pretrained backbone and
*random* classifier head, then save it to ``models/mobilenetv2_waste.keras``.

Why this script exists
----------------------
The frontend + backend stack (React + Node + FastAPI) was upgraded to a
3-class Organic / Recyclable / Hazardous setup. Any previous 2-class
``.keras`` file on disk is incompatible with the new API code.

Until you actually retrain (via ``python -m src.train`` on a real 3-class
dataset), this script writes a valid-but-untrained 3-class model so the
whole stack still boots and you can demo the UI end-to-end.

**The predictions from this dummy model are NOT meaningful** -
they're there just so the API returns the right *shape* of response.

Run:
    python -m src.make_dummy_model
"""

from __future__ import annotations

from src import config
from src.model import build_model


def main() -> None:
    print("[dummy] Building 3-class MobileNetV2 skeleton...")
    model = build_model(fine_tune=False)
    model.save(config.BEST_MODEL_PATH)
    print(f"[dummy] Saved dummy model to {config.BEST_MODEL_PATH}")
    print(
        "[dummy] Reminder: retrain with `python -m src.train` once you have "
        "a labelled 3-class dataset (Organic / Recyclable / Hazardous)."
    )


if __name__ == "__main__":
    main()
