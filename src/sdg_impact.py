"""
sdg_impact.py
=============

Environmental impact tracker that ties the Waste Classification project to the
United Nations Sustainable Development Goals (SDGs).

UN Sustainable Development Goals addressed
------------------------------------------

SDG 14 - Life Below Water  (PRIMARY)
    Every year an estimated 8-12 million metric tonnes of plastic enter the
    oceans. A large share of that plastic originates on land as household and
    commercial waste that was never properly sorted. When recyclables (PET
    bottles, aluminium cans, paper, cardboard, glass) are mixed with organic
    waste, they:
        1. Contaminate compost streams and become landfill-bound.
        2. Escape from open landfills via wind and surface water.
        3. Flow through rivers and storm drains into the sea.
    Correctly separating recyclables at the source breaks this chain and
    directly protects marine ecosystems targeted by SDG 14.

SDG 11 - Sustainable Cities and Communities  (SECONDARY)
    Modern cities produce staggering volumes of municipal solid waste.
    Automated classification - like the MobileNetV2 model in this repo -
    scales up recycling programs without requiring each citizen to be a
    waste-sorting expert. Smarter city waste systems lead directly to
    SDG 11.6 (reducing the adverse per-capita environmental impact of cities).

SDG 12 - Responsible Consumption and Production  (SECONDARY)
    Target 12.5 asks us to "substantially reduce waste generation through
    prevention, reduction, recycling and reuse." By identifying what can be
    recycled, this project nudges both producers (to design recyclable
    packaging) and consumers (to actually recycle it).

How this module fits in
-----------------------

Every time the model predicts "Recyclable" on an image, we can treat that as
a successful diversion from the general waste stream. This module provides:

    * Constants with realistic-but-simplified assumptions so a beginner can
      see where each number comes from.
    * An :class:`ImpactTracker` that counts predictions and estimates the
      plastic / CO2 / marine impact of those decisions.
    * Simple functions you can call from the training or prediction scripts.

The numbers here are *dummy estimates* meant for demonstration and classroom
discussion. Production deployments should replace them with locally-sourced
statistics (e.g. from your city's waste authority).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List


# =============================================================================
# Constants - change these if you have better local data
# =============================================================================

# Average mass of a single recyclable item in grams.
# Mixed plastic bottles/cans/cardboard average out to roughly 15 g per piece.
AVERAGE_RECYCLABLE_ITEM_GRAMS: float = 15.0

# Fraction of mis-sorted recyclables that would otherwise leak into oceans.
# Research from the Ocean Conservancy suggests ~30% of mismanaged plastic
# waste eventually reaches the marine environment. We use that share here.
OCEAN_LEAKAGE_FRACTION: float = 0.30

# Kilograms of CO2-equivalent emissions saved per kg of material recycled
# instead of landfilled (a blended figure across plastic, paper, glass).
CO2_SAVED_PER_KG_RECYCLED: float = 1.5

# Average mass of a hazardous-waste item (battery, bulb, phone, etc.).
AVERAGE_HAZARDOUS_ITEM_GRAMS: float = 25.0

# Safe hazardous-waste handling avoids high-impact contamination events
# (batteries leaking heavy metals, e-waste leaching into groundwater, etc.).
# This is a ROUGH educational coefficient; production deployments should
# replace it with local life-cycle data.
CO2_SAVED_PER_KG_HAZARDOUS_DIVERTED: float = 3.0

# Label strings - must match the classifier's output vocabulary.
LABEL_RECYCLABLE: str = "Recyclable"
LABEL_ORGANIC: str = "Organic"
LABEL_HAZARDOUS: str = "Hazardous"

# Bin-colour convention (municipal, widely adopted in India and beyond):
#   GREEN -> Organic   |  BLUE -> Recyclable  |  RED -> Hazardous
BIN_COLOR_BY_LABEL: Dict[str, str] = {
    LABEL_ORGANIC: "Green",
    LABEL_RECYCLABLE: "Blue",
    LABEL_HAZARDOUS: "Red",
}


# =============================================================================
# Data classes
# =============================================================================


@dataclass
class ImpactReport:
    """A plain data object that summarises the environmental impact.

    Attributes
    ----------
    total_predictions : int
        How many images the classifier has processed so far.
    recyclable_count : int
        How many of those were predicted to be Recyclable.
    organic_count : int
        How many were predicted to be Organic.
    plastic_diverted_grams : float
        Estimated weight of recyclable material that would have otherwise
        ended up in the general waste stream (SDG 12.5).
    plastic_kept_from_ocean_grams : float
        Of the above, the portion that the ocean leakage factor says would
        eventually have reached the sea (SDG 14.1 - marine pollution).
    co2_saved_kg : float
        Estimated CO2-equivalent emissions avoided by recycling instead of
        landfilling the recyclable items (SDG 11.6).
    """

    total_predictions: int = 0
    recyclable_count: int = 0
    organic_count: int = 0
    hazardous_count: int = 0
    plastic_diverted_grams: float = 0.0
    plastic_kept_from_ocean_grams: float = 0.0
    hazardous_diverted_grams: float = 0.0
    co2_saved_kg: float = 0.0

    def as_dict(self) -> Dict[str, float]:
        """Return a JSON-serialisable dict - handy for APIs and logging."""
        return {
            "total_predictions": self.total_predictions,
            "recyclable_count": self.recyclable_count,
            "organic_count": self.organic_count,
            "hazardous_count": self.hazardous_count,
            "plastic_diverted_grams": round(self.plastic_diverted_grams, 2),
            "plastic_kept_from_ocean_grams": round(
                self.plastic_kept_from_ocean_grams, 2
            ),
            "hazardous_diverted_grams": round(self.hazardous_diverted_grams, 2),
            "co2_saved_kg": round(self.co2_saved_kg, 3),
        }


# =============================================================================
# The main tracker
# =============================================================================


@dataclass
class ImpactTracker:
    """Counts predictions and estimates their environmental impact.

    The tracker is intentionally tiny and stateless beyond its counters so
    that students can read the whole class in one sitting. Feed it a string
    label and it updates its running totals; call :meth:`report` whenever
    you want a snapshot.

    Example
    -------
    >>> tracker = ImpactTracker()
    >>> tracker.log("Recyclable")
    >>> tracker.log("Organic")
    >>> tracker.log("Recyclable")
    >>> report = tracker.report()
    >>> print(report.recyclable_count)    # -> 2
    >>> print(report.as_dict())
    """

    # Running counters. These are the only mutable state.
    _recyclable: int = 0
    _organic: int = 0
    _hazardous: int = 0
    _history: List[str] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Recording predictions
    # ------------------------------------------------------------------

    def log(self, label: str) -> None:
        """Record a single prediction.

        Parameters
        ----------
        label : str
            One of ``"Organic"``, ``"Recyclable"``, ``"Hazardous"``.
            Any other string is silently ignored so callers don't have
            to sanitise input upstream.
        """
        # Keep a rolling list of what we've seen, for debug / audit.
        self._history.append(label)

        # Increment the right counter. A simple if/elif keeps the logic
        # obvious for readers new to Python.
        if label == LABEL_RECYCLABLE:
            self._recyclable += 1
        elif label == LABEL_ORGANIC:
            self._organic += 1
        elif label == LABEL_HAZARDOUS:
            self._hazardous += 1
        # Unknown labels fall through without changing any totals.

    def log_batch(self, labels: Iterable[str]) -> None:
        """Convenience method: log a whole iterable of labels at once."""
        for label in labels:
            self.log(label)

    # ------------------------------------------------------------------
    # Impact calculations
    # ------------------------------------------------------------------

    def report(self) -> ImpactReport:
        """Compute a fresh :class:`ImpactReport` from the current counters.

        The math is deliberately simple so that you can trace every number
        back to a single constant defined at the top of this module.
        """
        recyclable = self._recyclable
        organic = self._organic
        hazardous = self._hazardous
        total = recyclable + organic + hazardous

        # Step 1 - how many grams of recyclable material did we divert?
        plastic_diverted = recyclable * AVERAGE_RECYCLABLE_ITEM_GRAMS

        # Step 2 - how many grams of that would have reached the ocean
        #          if the user had thrown it in general waste? (SDG 14)
        plastic_kept_from_ocean = plastic_diverted * OCEAN_LEAKAGE_FRACTION

        # Step 3 - hazardous waste routed to specialised facilities instead
        #          of the general stream (prevents soil / water contamination).
        hazardous_diverted = hazardous * AVERAGE_HAZARDOUS_ITEM_GRAMS

        # Step 4 - estimated CO2-equivalent emissions avoided. We work in
        #          kilograms because that's the unit carbon factors use.
        co2_saved_kg = (
            (plastic_diverted / 1000.0) * CO2_SAVED_PER_KG_RECYCLED
            + (hazardous_diverted / 1000.0) * CO2_SAVED_PER_KG_HAZARDOUS_DIVERTED
        )

        return ImpactReport(
            total_predictions=total,
            recyclable_count=recyclable,
            organic_count=organic,
            hazardous_count=hazardous,
            plastic_diverted_grams=plastic_diverted,
            plastic_kept_from_ocean_grams=plastic_kept_from_ocean,
            hazardous_diverted_grams=hazardous_diverted,
            co2_saved_kg=co2_saved_kg,
        )

    # ------------------------------------------------------------------
    # Pretty printing helpers
    # ------------------------------------------------------------------

    def print_summary(self) -> None:
        """Print a human-readable impact summary - useful inside notebooks."""
        r = self.report()
        print("=" * 52)
        print("  Waste Classification - SDG Impact Summary")
        print("=" * 52)
        print(f"  Total predictions       : {r.total_predictions}")
        print(f"  Organic    (GREEN bin)  : {r.organic_count}")
        print(f"  Recyclable (BLUE  bin)  : {r.recyclable_count}")
        print(f"  Hazardous  (RED   bin)  : {r.hazardous_count}")
        print("-" * 52)
        print(f"  Plastic / paper diverted: {r.plastic_diverted_grams:>8.1f} g")
        print(
            "  Plastic kept from ocean : "
            f"{r.plastic_kept_from_ocean_grams:>8.1f} g  (SDG 14)"
        )
        print(
            "  Hazardous handled safely: "
            f"{r.hazardous_diverted_grams:>8.1f} g  (SDG 12)"
        )
        print(
            "  CO2e emissions avoided  : "
            f"{r.co2_saved_kg:>8.3f} kg  (SDG 11)"
        )
        print("=" * 52)


# =============================================================================
# Module-level helpers - no need to build a tracker for one-off use
# =============================================================================


def estimate_plastic_saved_grams(recyclable_count: int) -> float:
    """Return the grams of plastic/paper diverted for *recyclable_count* items.

    This is the headline number for SDG 12 (responsible consumption).
    """
    return recyclable_count * AVERAGE_RECYCLABLE_ITEM_GRAMS


def estimate_ocean_plastic_prevented_grams(recyclable_count: int) -> float:
    """Estimate grams of plastic kept *out of the ocean* (SDG 14.1).

    Combines :func:`estimate_plastic_saved_grams` with the leakage fraction.
    """
    return estimate_plastic_saved_grams(recyclable_count) * OCEAN_LEAKAGE_FRACTION


def estimate_co2_saved_kg(recyclable_count: int) -> float:
    """Estimate CO2-equivalent emissions avoided (kg) by recycling these items."""
    grams = estimate_plastic_saved_grams(recyclable_count)
    return (grams / 1000.0) * CO2_SAVED_PER_KG_RECYCLED


# =============================================================================
# Tiny demo so students can run `python src/sdg_impact.py`
# =============================================================================

if __name__ == "__main__":
    # A pretend stream of classifier outputs for demonstration.
    demo_predictions = [
        "Recyclable", "Organic", "Recyclable", "Hazardous",
        "Organic", "Recyclable", "Organic", "Hazardous",
        "Recyclable", "Organic", "Recyclable",
    ]

    tracker = ImpactTracker()
    tracker.log_batch(demo_predictions)
    tracker.print_summary()

    # Also show the individual helpers in action.
    print("\nStandalone helpers:")
    print(f"  plastic saved       = {estimate_plastic_saved_grams(5):.1f} g")
    print(f"  ocean plastic saved = {estimate_ocean_plastic_prevented_grams(5):.1f} g")
    print(f"  CO2 saved           = {estimate_co2_saved_kg(5):.3f} kg")
