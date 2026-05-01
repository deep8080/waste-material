"""MobileNet whole-image pipeline: decode tensor, softmax, contamination, bin metadata."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional

import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

from api.config import IMG_SIZE, municipal_ensemble_weights
from api.errors import WasteApiError
from api.schemas import BinInfo, ContaminationInfo, PredictionResponse, TopProb
from src.classes import CLASS_LABELS, get_class
from src import contamination as waste_contamination
from src.underwater_classes import get_underwater_category


def prepare_image_batch(raw_bytes: bytes) -> np.ndarray:
    """Decode, RGB, resize to IMG_SIZE, shape (1, H, W, 3) float32 0–255."""
    try:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise WasteApiError(
            "Invalid image file",
            status_code=400,
            code="invalid_image",
        ) from exc

    img = img.resize(IMG_SIZE, Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def prob_dict_from_preds(
    preds: np.ndarray,
    *,
    class_labels: Optional[List[str]] = None,
) -> Dict[str, float]:
    labels = CLASS_LABELS if class_labels is None else class_labels
    preds = np.asarray(preds).ravel()
    if preds.size == 1 and labels is CLASS_LABELS:
        p_r = float(preds[0])
        p_o = 1.0 - p_r
        prob_dict = {"Organic": p_o, "Recyclable": p_r}
        if "Hazardous" in CLASS_LABELS:
            prob_dict["Hazardous"] = 0.0
        return prob_dict
    if preds.size == len(labels):
        return {labels[i]: float(preds[i]) for i in range(preds.size)}
    raise WasteApiError(
        f"Model output size {preds.size} does not match class count {len(labels)}",
        status_code=500,
        code="model_output_mismatch",
        detail={"expected_classes": len(labels), "got": int(preds.size)},
    )


def bin_info(label: str) -> BinInfo:
    info = get_class(label)
    return BinInfo(
        color=info.bin_color_name,
        colorHex=info.color_hex,
        emoji=info.emoji,
        instruction=info.instruction,
    )


def underwater_bin_info(label: str) -> BinInfo:
    u = get_underwater_category(label)
    return BinInfo(
        color=u.bin_color_name,
        colorHex=u.color_hex,
        emoji=u.emoji,
        instruction=u.instruction,
    )


def neutral_underwater_contamination() -> ContaminationInfo:
    return ContaminationInfo(
        contamination_score=0.0,
        contamination_threshold=1.0,
        contaminated=False,
        reject_special_handling=False,
        routing_note="Underwater debris profile — municipal recycling QC is not applied.",
        signals=None,
    )


def contamination_info(
    batch: np.ndarray, prob_dict: Dict[str, float], label: str
) -> ContaminationInfo:
    raw = waste_contamination.estimate_contamination(batch, prob_dict, label)
    signals = raw.get("signals")
    sig = (
        {k: float(v) for k, v in signals.items()}
        if isinstance(signals, dict)
        else None
    )
    return ContaminationInfo(
        contamination_score=raw["contamination_score"],
        contamination_threshold=raw["contamination_threshold"],
        contaminated=raw["contaminated"],
        reject_special_handling=raw["reject_special_handling"],
        routing_note=raw.get("routing_note"),
        signals=sig,
    )


def top_k_labels(prob_dict: Dict[str, float], k: int = 3) -> List[Dict[str, float]]:
    ranked = sorted(prob_dict.items(), key=lambda x: -x[1])[:k]
    return [{"label": a, "probability": round(float(b), 4)} for a, b in ranked]


@dataclass
class MobilenetRun:
    """Single forward pass + derived fields for /predict."""

    batch: np.ndarray
    label: str
    confidence: float
    prob_dict: Dict[str, float]
    top3: List[TopProb]
    contamination: ContaminationInfo
    inference_ms: float


def run_mobilenet(
    model: tf.keras.Model,
    batch: np.ndarray,
    *,
    class_labels: Optional[List[str]] = None,
    use_municipal_contamination: bool = True,
) -> MobilenetRun:
    t0 = time.perf_counter()
    preds = model.predict(batch, verbose=0)
    inference_ms = (time.perf_counter() - t0) * 1000.0

    prob_dict = prob_dict_from_preds(preds, class_labels=class_labels)
    label = max(prob_dict, key=prob_dict.get)
    confidence = prob_dict[label]
    top3 = [TopProb(**row) for row in top_k_labels(prob_dict, 3)]
    if use_municipal_contamination:
        contam = contamination_info(batch, prob_dict, label)
    else:
        contam = neutral_underwater_contamination()

    return MobilenetRun(
        batch=batch,
        label=label,
        confidence=confidence,
        prob_dict=prob_dict,
        top3=top3,
        contamination=contam,
        inference_ms=inference_ms,
    )


def run_municipal_ensemble_or_single(
    mobilenet_model: tf.keras.Model,
    efficient_model: Optional[tf.keras.Model],
    *,
    batch: np.ndarray,
    use_ensemble: bool,
    class_labels: Optional[List[str]] = None,
    use_municipal_contamination: bool = True,
) -> MobilenetRun:
    """Average softmax probabilities from both towers when ``use_ensemble`` and EfficientNet loads."""
    t0 = time.perf_counter()
    if use_ensemble and efficient_model is not None:
        w_m, w_e = municipal_ensemble_weights()
        preds_m = mobilenet_model.predict(batch, verbose=0)
        preds_e = efficient_model.predict(batch, verbose=0)
        preds = w_m * np.asarray(preds_m) + w_e * np.asarray(preds_e)
    else:
        preds = mobilenet_model.predict(batch, verbose=0)
    inference_ms = (time.perf_counter() - t0) * 1000.0

    prob_dict = prob_dict_from_preds(preds, class_labels=class_labels)
    label = max(prob_dict, key=prob_dict.get)
    confidence = prob_dict[label]
    top3 = [TopProb(**row) for row in top_k_labels(prob_dict, 3)]
    if use_municipal_contamination:
        contam = contamination_info(batch, prob_dict, label)
    else:
        contam = neutral_underwater_contamination()

    return MobilenetRun(
        batch=batch,
        label=label,
        confidence=confidence,
        prob_dict=prob_dict,
        top3=top3,
        contamination=contam,
        inference_ms=inference_ms,
    )


def mobilenet_to_prediction_response(
    run: MobilenetRun,
    *,
    profile: str = "municipal",
    ensemble: bool = False,
) -> PredictionResponse:
    if profile == "underwater":
        b = underwater_bin_info(run.label)
    else:
        b = bin_info(run.label)
    cp: Literal["municipal", "underwater"] = (
        "underwater" if profile == "underwater" else "municipal"
    )
    return PredictionResponse(
        label=run.label,
        confidence=round(run.confidence, 4),
        probabilities={k: round(v, 4) for k, v in run.prob_dict.items()},
        top3=run.top3,
        bin=b,
        inference_ms=round(run.inference_ms, 2),
        contamination=run.contamination,
        classifier_profile=cp,
        ensemble=ensemble and cp == "municipal",
    )
