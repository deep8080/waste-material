// Canonical, UI-level class metadata for the 3-class waste classifier.
//
// This mirrors `src/classes.py` on the Python side. The ideal runtime
// source of truth is the FastAPI `/classes` endpoint, but we also ship
// this static map so the UI has sensible defaults the moment it boots
// (before any network call returns).
//
// Keep in sync with:
//   - src/classes.py
//   - api/main.py  (serves /classes)
//   - server/models/Prediction.js  (enum)
//   - server/routes/impact.js      (bin_colors)

export const CLASSES = [
  {
    label: "Organic",
    emoji: "🌱",
    binColor: "Green",
    colorHex: "#22c55e",
    colorSoft: "#dcfce7",
    instruction: "Throw this in the GREEN bin for wet / compostable waste.",
    examples: [
      "Fruit & vegetable peels",
      "Food scraps",
      "Garden trimmings",
      "Tea bags, coffee grounds",
    ],
  },
  {
    label: "Recyclable",
    emoji: "♻️",
    binColor: "Blue",
    colorHex: "#3b82f6",
    colorSoft: "#dbeafe",
    instruction: "Throw this in the BLUE bin for dry / recyclable waste.",
    examples: [
      "Plastic bottles & containers",
      "Paper, cardboard",
      "Metal cans",
      "Glass bottles",
    ],
  },
  {
    label: "Hazardous",
    emoji: "⚠️",
    binColor: "Red",
    colorHex: "#ef4444",
    colorSoft: "#fee2e2",
    instruction: "Throw this in the RED bin for hazardous / e-waste.",
    examples: [
      "Batteries, bulbs",
      "E-waste (chargers, phones)",
      "Paints, chemicals",
      "Medical / sharps waste",
    ],
  },
];

export const CLASS_BY_LABEL = CLASSES.reduce((out, c) => {
  out[c.label] = c;
  return out;
}, {});

// Fallback entry for an unknown label so the UI never crashes.
export const UNKNOWN_CLASS = {
  label: "Unknown",
  emoji: "❔",
  binColor: "Grey",
  colorHex: "#94a3b8",
  colorSoft: "#f1f5f9",
  instruction: "We couldn't match this to a known waste bin.",
  examples: [],
};

export function classInfo(label) {
  return CLASS_BY_LABEL[label] || UNKNOWN_CLASS;
}
