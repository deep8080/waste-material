"""Load TensorFlow classifiers once at startup (municipal + optional underwater)."""

from __future__ import annotations

from typing import Optional, Tuple

import tensorflow as tf

from api.config import (
    AUTO_UNDERWATER_PLACEHOLDER,
    BEST_MODEL_PATH,
    EFFICIENTNET_BEST_MODEL_PATH,
    EFFICIENTNET_FINAL_MODEL_PATH,
    FINAL_MODEL_PATH,
    MODEL_DIR,
    REBUILD_UNDERWATER_IF_LOAD_FAILS,
    UNDERWATER_BEST_MODEL_PATH,
    UNDERWATER_FINAL_MODEL_PATH,
    municipal_ensemble_policy,
)


def _load_first_available(
    paths: Tuple[object, ...], label: str
) -> Optional[tf.keras.Model]:
    any_exists = False
    for path in paths:
        if not path.exists():
            continue
        any_exists = True
        print(f"[api] Loading {label} model from {path}")
        try:
            return tf.keras.models.load_model(path, safe_mode=False)
        except Exception as exc:
            print(
                f"[api] WARNING: could not load {label} from {path}: {exc}. "
                "Predict needs a matching stack (typically Python 3.11 + "
                "TensorFlow 2.16 for these checkpoints) — see docs/CLASSIFIER_RUNTIME.md"
            )
            continue
    if any_exists:
        print(
            f"[api] WARNING: {label} model file(s) found under ./models/ but none loaded."
        )
    else:
        print(f"[api] WARNING: no {label} trained model found in ./models/.")
    return None


def _materialize_underwater_placeholder_if_missing() -> None:
    """Write ``mobilenetv2_underwater.keras`` when absent so the API can boot without a manual step."""
    if UNDERWATER_BEST_MODEL_PATH.exists() or UNDERWATER_FINAL_MODEL_PATH.exists():
        return
    if not AUTO_UNDERWATER_PLACEHOLDER:
        return
    print(
        "[api] No underwater checkpoint in ./models/; building placeholder weights "
        "(disable with WASTE_AUTO_UNDERWATER_PLACEHOLDER=0)."
    )
    try:
        from src import config_underwater as uw_cfg
        from src.model import build_model

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        skeleton = build_model(fine_tune=False, cfg=uw_cfg)
        skeleton.save(str(UNDERWATER_BEST_MODEL_PATH))
        print(f"[api] Saved underwater placeholder to {UNDERWATER_BEST_MODEL_PATH}")
    except Exception as exc:  # pragma: no cover - TF/env dependent
        print(f"[api] WARNING: could not build underwater placeholder: {exc}")


def load_efficient_classifier() -> Optional[tf.keras.Model]:
    return _load_first_available(
        (EFFICIENTNET_BEST_MODEL_PATH, EFFICIENTNET_FINAL_MODEL_PATH),
        "municipal-efficientnet",
    )


def load_keras_classifier() -> Optional[tf.keras.Model]:
    return _load_first_available((BEST_MODEL_PATH, FINAL_MODEL_PATH), "municipal")


def load_underwater_classifier() -> Optional[tf.keras.Model]:
    _materialize_underwater_placeholder_if_missing()
    model = _load_first_available(
        (UNDERWATER_BEST_MODEL_PATH, UNDERWATER_FINAL_MODEL_PATH),
        "underwater",
    )
    if model is not None:
        return model

    had_file = UNDERWATER_BEST_MODEL_PATH.exists() or UNDERWATER_FINAL_MODEL_PATH.exists()
    if (
        had_file
        and AUTO_UNDERWATER_PLACEHOLDER
        and REBUILD_UNDERWATER_IF_LOAD_FAILS
    ):
        print(
            "[api] Underwater checkpoint failed to load (often TF/Keras mismatch); "
            "removing unreadable file(s) and writing a new placeholder. "
            "Trained weights: set WASTE_REBUILD_UNDERWATER_IF_LOAD_FAILS=0 and match "
            "docs/CLASSIFIER_RUNTIME.md, or retrain on this Python/TF stack."
        )
        for path in (UNDERWATER_BEST_MODEL_PATH, UNDERWATER_FINAL_MODEL_PATH):
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                print(f"[api] WARNING: could not remove {path}: {exc}")
        _materialize_underwater_placeholder_if_missing()
        return _load_first_available(
            (UNDERWATER_BEST_MODEL_PATH, UNDERWATER_FINAL_MODEL_PATH),
            "underwater",
        )
    return None


classifier_model: Optional[tf.keras.Model] = None
efficient_classifier_model: Optional[tf.keras.Model] = None
underwater_classifier_model: Optional[tf.keras.Model] = None


def municipal_ensemble_ready() -> bool:
    """Both municipal towers loaded with matching output shape."""
    m = classifier_model
    e = efficient_classifier_model
    if m is None or e is None:
        return False
    try:
        mc = int(m.output_shape[-1])
        ec = int(e.output_shape[-1])
    except Exception:
        return False
    return mc == ec and mc > 0


def municipal_should_use_ensemble() -> bool:
    policy = municipal_ensemble_policy()
    if policy == "off":
        return False
    if policy == "on":
        return municipal_ensemble_ready()
    return municipal_ensemble_ready()


def municipal_ensemble_required_but_missing() -> bool:
    """``WASTE_MUNICIPAL_ENSEMBLE=1`` but EfficientNet / MobileNet not both loadable."""
    if municipal_ensemble_policy() != "on":
        return False
    return not municipal_ensemble_ready()


def init_models() -> None:
    global classifier_model, efficient_classifier_model, underwater_classifier_model
    classifier_model = load_keras_classifier()
    efficient_classifier_model = load_efficient_classifier()
    underwater_classifier_model = load_underwater_classifier()
    if municipal_should_use_ensemble():
        print("[api] Municipal ensemble active (MobileNetV2 + EfficientNetV2-B0).")
    elif municipal_ensemble_policy() == "on" and not municipal_ensemble_ready():
        print(
            "[api] WASTE_MUNICIPAL_ENSEMBLE=on but both towers are not available; "
            "POST /predict will return 503 until models/mobilenetv2_waste*.keras and "
            "models/efficientnetv2b0_waste*.keras load successfully."
        )


def ensure_municipal_loaded() -> None:
    """Reload municipal weights if missing (e.g. file appeared after process start)."""
    global classifier_model, efficient_classifier_model
    if classifier_model is None:
        classifier_model = load_keras_classifier()
    if efficient_classifier_model is None:
        efficient_classifier_model = load_efficient_classifier()


def ensure_underwater_loaded() -> None:
    """Reload underwater weights if missing."""
    global underwater_classifier_model
    if underwater_classifier_model is None:
        underwater_classifier_model = load_underwater_classifier()
