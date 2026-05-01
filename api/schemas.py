"""Pydantic request/response models for the Waste Classification API."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class BinInfo(BaseModel):
    color: str
    colorHex: str
    emoji: str
    instruction: str


class TopProb(BaseModel):
    label: str
    probability: float


class ContaminationInfo(BaseModel):
    contamination_score: float
    contamination_threshold: float
    contaminated: bool
    reject_special_handling: bool
    routing_note: Optional[str] = None
    signals: Optional[Dict[str, float]] = None


class PredictionResponse(BaseModel):
    label: str
    confidence: float
    probabilities: Dict[str, float]
    top3: List[TopProb]
    bin: BinInfo
    inference_ms: float
    contamination: ContaminationInfo
    classifier_profile: Literal["municipal", "underwater"] = Field(
        description="Which classifier produced this prediction (municipal 3-bin vs underwater 15-class).",
    )
    ensemble: bool = Field(
        default=False,
        description="Municipal only: true when prediction blended MobileNetV2 + EfficientNetV2-B0.",
    )
