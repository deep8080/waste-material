/**
 * GET /impact
 *
 * Aggregates all stored predictions into a live SDG impact snapshot.
 *
 * UN Sustainable Development Goal context
 * ---------------------------------------
 *   SDG 14 (Life Below Water) - primary goal.
 *     Mismanaged waste is the #1 source of marine plastic pollution. Every
 *     recyclable this classifier flags is one less item that could slip
 *     through a storm drain into a river, then into the sea.
 *
 *   SDG 11 (Sustainable Cities) - secondary.
 *     Scaling image-based sorting lets cities run cleaner, smarter waste
 *     systems without asking every resident to be a sorting expert.
 *
 *   SDG 12 (Responsible Consumption) - secondary.
 *     Counting recyclable items highlights diversion from landfill, a core
 *     SDG 12.5 target.
 *
 * The dummy coefficients below are kept in sync with `src/sdg_impact.py`
 * so the Python and JavaScript sides agree. Replace them with local
 * statistics for a production deployment.
 */
import { Router } from "express";
import { profileMatch } from "../lib/classifierProfile.js";
import Prediction from "../models/Prediction.js";

// ---- Keep these in sync with src/sdg_impact.py ------------------------------
const AVERAGE_RECYCLABLE_ITEM_GRAMS = 15.0;
const AVERAGE_HAZARDOUS_ITEM_GRAMS = 25.0;
const OCEAN_LEAKAGE_FRACTION = 0.30; // ~30% of mismanaged plastic reaches sea
const CO2_SAVED_PER_KG_RECYCLED = 1.5; // blended kg CO2e per kg recycled
// Hazardous waste avoids high-impact contamination events (leachate into
// soil / water). The coefficient below is a rough educational estimate.
const CO2_SAVED_PER_KG_HAZARDOUS_DIVERTED = 3.0;

/** Labels treated as plastic-dominant marine litter for rough mass / SDG-14 demos. */
const UNDERWATER_PLASTIC_DEBRIS_LABELS = new Set([
  "pbottle",
  "pbag",
  "plastic",
  "net",
  "glove",
  "Mask",
]);

const AVG_UNDERWATER_ITEM_GRAMS = 22.0;

const SDG_PAYLOAD = {
  primary: {
    id: 14,
    title: "Life Below Water",
    tagline:
      "Conserve and sustainably use the oceans, seas and marine resources.",
    color: "#0A97D9",
  },
  secondary: [
    {
      id: 11,
      title: "Sustainable Cities and Communities",
      tagline: "Make cities inclusive, safe, resilient and sustainable.",
      color: "#F99D26",
    },
    {
      id: 12,
      title: "Responsible Consumption and Production",
      tagline: "Ensure sustainable consumption and production patterns.",
      color: "#BF8B2E",
    },
  ],
};

const router = Router();

router.get("/", async (req, res, next) => {
  try {
    const prof =
      req.query.classifierProfile === "underwater" ? "underwater" : "municipal";

    if (prof === "municipal") {
      const rows = await Prediction.aggregate([
        { $match: profileMatch("municipal") },
        { $group: { _id: "$label", count: { $sum: 1 } } },
      ]);

      const counts = { Recyclable: 0, Organic: 0, Hazardous: 0 };
      for (const row of rows) {
        if (row._id in counts) counts[row._id] = row.count;
      }

      const recyclable = counts.Recyclable;
      const organic = counts.Organic;
      const hazardous = counts.Hazardous;
      const total = recyclable + organic + hazardous;

      const plasticDivertedGrams = recyclable * AVERAGE_RECYCLABLE_ITEM_GRAMS;
      const plasticKeptFromOceanGrams =
        plasticDivertedGrams * OCEAN_LEAKAGE_FRACTION;
      const hazardousDivertedGrams = hazardous * AVERAGE_HAZARDOUS_ITEM_GRAMS;
      const co2SavedKg =
        (plasticDivertedGrams / 1000) * CO2_SAVED_PER_KG_RECYCLED +
        (hazardousDivertedGrams / 1000) * CO2_SAVED_PER_KG_HAZARDOUS_DIVERTED;

      res.json({
        classifier_profile: "municipal",
        total_predictions: total,
        recyclable_count: recyclable,
        organic_count: organic,
        hazardous_count: hazardous,
        plastic_diverted_grams: Number(plasticDivertedGrams.toFixed(2)),
        plastic_kept_from_ocean_grams: Number(
          plasticKeptFromOceanGrams.toFixed(2),
        ),
        hazardous_diverted_grams: Number(hazardousDivertedGrams.toFixed(2)),
        co2_saved_kg: Number(co2SavedKg.toFixed(3)),
        bin_colors: {
          Organic: { name: "Green", hex: "#22c55e" },
          Recyclable: { name: "Blue", hex: "#3b82f6" },
          Hazardous: { name: "Red", hex: "#ef4444" },
        },
        sdgs: SDG_PAYLOAD,
      });
      return;
    }

    const rows = await Prediction.aggregate([
      { $match: profileMatch("underwater") },
      { $group: { _id: "$label", count: { $sum: 1 } } },
    ]);

    const byClass = Object.create(null);
    let total = 0;
    for (const row of rows) {
      byClass[row._id] = row.count;
      total += row.count;
    }

    let plasticDebrisItems = 0;
    for (const [label, n] of Object.entries(byClass)) {
      if (UNDERWATER_PLASTIC_DEBRIS_LABELS.has(label)) plasticDebrisItems += n;
    }

    const estimatedDebrisMassGrams = total * AVG_UNDERWATER_ITEM_GRAMS;
    const plasticTrackMassGrams = plasticDebrisItems * AVG_UNDERWATER_ITEM_GRAMS;
    const plasticKeptFromOceanGrams =
      plasticTrackMassGrams * OCEAN_LEAKAGE_FRACTION;
    const co2SavedKg =
      (plasticTrackMassGrams / 1000) *
      CO2_SAVED_PER_KG_RECYCLED *
      0.35;

    res.json({
      classifier_profile: "underwater",
      total_predictions: total,
      by_class: byClass,
      plastic_debris_items: plasticDebrisItems,
      estimated_debris_mass_grams: Number(estimatedDebrisMassGrams.toFixed(2)),
      plastic_track_mass_grams: Number(plasticTrackMassGrams.toFixed(2)),
      plastic_kept_from_ocean_grams: Number(plasticKeptFromOceanGrams.toFixed(2)),
      co2_saved_kg: Number(co2SavedKg.toFixed(3)),
      sdgs: SDG_PAYLOAD,
    });
  } catch (err) {
    next(err);
  }
});

export default router;
