"""
underwater_classes.py
=====================

Class list for the underwater garbage / debris dataset
(Kaggle: siddharth2305ego/underwater-garbagedebris, Roboflow YOLO export).

Order matches ``data.yaml`` ``names`` — this is the softmax index order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

# --------------------------------------------------------------------------- #
# Canonical list -- order MUST match dataset ``names`` in data.yaml
# --------------------------------------------------------------------------- #

UNDERWATER_FOLDER_NAMES: List[str] = [
    "Mask",
    "can",
    "cellphone",
    "electronics",
    "gbottle",
    "glove",
    "metal",
    "misc",
    "net",
    "pbag",
    "pbottle",
    "plastic",
    "rod",
    "sunglasses",
    "tire",
]

NUM_UNDERWATER_CLASSES: int = len(UNDERWATER_FOLDER_NAMES)

# Display labels match folder names (dataset uses short tokens like pbag / gbottle).
UNDERWATER_LABELS: List[str] = list(UNDERWATER_FOLDER_NAMES)

LABEL_BY_INDEX: Dict[int, str] = {i: n for i, n in enumerate(UNDERWATER_FOLDER_NAMES)}
INDEX_BY_LABEL: Dict[str, int] = {n: i for i, n in enumerate(UNDERWATER_FOLDER_NAMES)}


@dataclass(frozen=True)
class UnderwaterCategory:
    label: str
    emoji: str
    bin_color_name: str
    color_hex: str
    instruction: str


# Per-category UX metadata for API + UI (not training folders).
_UNDERWATER_META: List[UnderwaterCategory] = [
    UnderwaterCategory("Mask", "🤿", "Debris", "#0ea5e9", "Underwater mask / PPE litter — remove & recycle ashore if possible."),
    UnderwaterCategory("can", "🥫", "Metal", "#64748b", "Metal can — coastal cleanup; recycle as scrap where facilities exist."),
    UnderwaterCategory("cellphone", "📱", "E-waste", "#a855f7", "Electronics — specialist e-waste handling; do not discard at sea."),
    UnderwaterCategory("electronics", "🔌", "E-waste", "#9333ea", "Electronic debris — hazardous components possible; shore collection."),
    UnderwaterCategory("gbottle", "🍾", "Glass", "#38bdf8", "Glass bottle — sharp hazard; recover carefully during cleanup."),
    UnderwaterCategory("glove", "🧤", "Plastic", "#f97316", "Rubber / plastic glove — bundle with plastics for proper disposal."),
    UnderwaterCategory("metal", "⚙️", "Metal", "#78716c", "Metal object — scrap / sharp risk; use appropriate salvage bins."),
    UnderwaterCategory("misc", "📦", "Mixed", "#94a3b8", "Miscellaneous debris — sort ashore per local marine litter protocols."),
    UnderwaterCategory("net", "🪢", "Ghost gear", "#15803d", "Fishing net — entanglement risk; report ghost gear when required."),
    UnderwaterCategory("pbag", "🛍️", "Film plastic", "#ec4899", "Plastic bag — film plastics often need dedicated collection."),
    UnderwaterCategory("pbottle", "🧴", "Rigid plastic", "#22d3ee", "Plastic bottle — compress & recycle where rigid plastics accepted."),
    UnderwaterCategory("plastic", "♳", "Plastic", "#06b6d4", "General plastic fragment — reduce fragmentation; recycle grade permitting."),
    UnderwaterCategory("rod", "🪝", "Metal", "#57534e", "Rod / tackle — metal or composite; dispose via hazardous / metal stream if needed."),
    UnderwaterCategory("sunglasses", "🕶️", "Mixed", "#6366f1", "Sunglasses — mixed materials; shoreline collection / general waste."),
    UnderwaterCategory("tire", "⭕", "Rubber", "#1e293b", "Tire — bulky rubber waste; specialist recycling or controlled disposal."),
]


def get_underwater_category(label: str) -> UnderwaterCategory:
    for m in _UNDERWATER_META:
        if m.label == label:
            return m
    return UnderwaterCategory(
        label,
        "🌊",
        "Debris",
        "#0369a1",
        "Marine debris — follow local cleanup and disposal guidance.",
    )


def to_public_metadata() -> List[Dict[str, object]]:
    return [
        {
            "label": m.label,
            "emoji": m.emoji,
            "binColor": m.bin_color_name,
            "colorHex": m.color_hex,
            "instruction": m.instruction,
            "examples": [],
        }
        for m in _UNDERWATER_META
    ]
