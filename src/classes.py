"""
classes.py
==========

Canonical class definitions for the 3-class waste classifier.

This module is the single source of truth for class names, display labels,
bin colors, and UX metadata. The API imports it to populate prediction
responses; the training scripts import it to derive the model's output
dimension; the React frontend receives the same color metadata over the
wire so the bin colour in the UI always matches what the model expects.

Color-coded bins follow a common municipal convention used in several
countries including India:

    * GREEN  -> Organic / biodegradable / compostable waste
    * BLUE   -> Recyclable / dry / recoverable waste
    * RED    -> Hazardous / e-waste / medical / chemical waste
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class WasteClass:
    """Immutable descriptor for a single waste category."""

    # Folder name on disk (e.g. "O", "R", "H").
    folder: str
    # Class name used by the model & APIs (e.g. "Organic").
    label: str
    # Emoji icon for quick UX cues.
    emoji: str
    # Human-readable bin colour name (e.g. "Green").
    bin_color_name: str
    # Hex colour string for charts, badges, map pins, etc.
    color_hex: str
    # Short guidance text shown to the user after a prediction.
    instruction: str
    # Example items in this class, used in empty-state / UI hints.
    examples: List[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Canonical list -- the order here is the label index used by the model.
# --------------------------------------------------------------------------- #

CLASSES: List[WasteClass] = [
    WasteClass(
        folder="O",
        label="Organic",
        emoji="🌱",
        bin_color_name="Green",
        color_hex="#22c55e",
        instruction="Throw this in the GREEN bin for wet / compostable waste.",
        examples=[
            "Fruit & vegetable peels",
            "Food scraps",
            "Garden trimmings",
            "Tea bags, coffee grounds",
        ],
    ),
    WasteClass(
        folder="R",
        label="Recyclable",
        emoji="♻️",
        bin_color_name="Blue",
        color_hex="#3b82f6",
        instruction="Throw this in the BLUE bin for dry / recyclable waste.",
        examples=[
            "Plastic bottles & containers",
            "Paper, cardboard",
            "Metal cans",
            "Glass bottles",
        ],
    ),
    WasteClass(
        folder="H",
        label="Hazardous",
        emoji="⚠️",
        bin_color_name="Red",
        color_hex="#ef4444",
        instruction="Throw this in the RED bin for hazardous / e-waste.",
        examples=[
            "Batteries, bulbs",
            "E-waste (chargers, phones)",
            "Paints, chemicals",
            "Medical / sharps waste",
        ],
    ),
]


# --------------------------------------------------------------------------- #
# Lookup helpers
# --------------------------------------------------------------------------- #

NUM_CLASSES: int = len(CLASSES)

CLASS_NAMES: List[str] = [c.folder for c in CLASSES]       # e.g. ["O", "R", "H"]
CLASS_LABELS: List[str] = [c.label for c in CLASSES]       # e.g. ["Organic", "Recyclable", "Hazardous"]
LABEL_BY_INDEX: Dict[int, str] = {i: c.label for i, c in enumerate(CLASSES)}
INDEX_BY_LABEL: Dict[str, int] = {c.label: i for i, c in enumerate(CLASSES)}


def get_class(label_or_folder: str) -> WasteClass:
    """Find a class by its label ('Organic') or folder ('O')."""
    for c in CLASSES:
        if c.label == label_or_folder or c.folder == label_or_folder:
            return c
    raise KeyError(f"Unknown waste class: {label_or_folder!r}")


def to_public_metadata() -> List[Dict[str, object]]:
    """Return a JSON-serialisable version for APIs and clients."""
    return [
        {
            "label": c.label,
            "emoji": c.emoji,
            "binColor": c.bin_color_name,
            "colorHex": c.color_hex,
            "instruction": c.instruction,
            "examples": list(c.examples),
        }
        for c in CLASSES
    ]


if __name__ == "__main__":
    # Quick smoke test - lets students see the data shape.
    print(f"{NUM_CLASSES} classes defined:")
    for c in CLASSES:
        print(f"  [{c.folder}] {c.label:<12} {c.bin_color_name:<6} {c.color_hex}  {c.emoji}")
