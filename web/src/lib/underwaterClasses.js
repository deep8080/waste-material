// Underwater debris classes — mirrors `src/underwater_classes.py` for UI defaults.

export const UNDERWATER_CLASSES = [
  {
    label: "Mask",
    emoji: "🤿",
    binColor: "Debris",
    colorHex: "#0ea5e9",
    colorSoft: "#e0f2fe",
    instruction:
      "Underwater mask / PPE litter — remove & recycle ashore if possible.",
    examples: [],
  },
  {
    label: "can",
    emoji: "🥫",
    binColor: "Metal",
    colorHex: "#64748b",
    colorSoft: "#f1f5f9",
    instruction:
      "Metal can — coastal cleanup; recycle as scrap where facilities exist.",
    examples: [],
  },
  {
    label: "cellphone",
    emoji: "📱",
    binColor: "E-waste",
    colorHex: "#a855f7",
    colorSoft: "#f3e8ff",
    instruction:
      "Electronics — specialist e-waste handling; do not discard at sea.",
    examples: [],
  },
  {
    label: "electronics",
    emoji: "🔌",
    binColor: "E-waste",
    colorHex: "#9333ea",
    colorSoft: "#ede9fe",
    instruction:
      "Electronic debris — hazardous components possible; shore collection.",
    examples: [],
  },
  {
    label: "gbottle",
    emoji: "🍾",
    binColor: "Glass",
    colorHex: "#38bdf8",
    colorSoft: "#e0f2fe",
    instruction:
      "Glass bottle — sharp hazard; recover carefully during cleanup.",
    examples: [],
  },
  {
    label: "glove",
    emoji: "🧤",
    binColor: "Plastic",
    colorHex: "#f97316",
    colorSoft: "#ffedd5",
    instruction:
      "Rubber / plastic glove — bundle with plastics for proper disposal.",
    examples: [],
  },
  {
    label: "metal",
    emoji: "⚙️",
    binColor: "Metal",
    colorHex: "#78716c",
    colorSoft: "#f5f5f4",
    instruction:
      "Metal object — scrap / sharp risk; use appropriate salvage bins.",
    examples: [],
  },
  {
    label: "misc",
    emoji: "📦",
    binColor: "Mixed",
    colorHex: "#94a3b8",
    colorSoft: "#f1f5f9",
    instruction:
      "Miscellaneous debris — sort ashore per local marine litter protocols.",
    examples: [],
  },
  {
    label: "net",
    emoji: "🪢",
    binColor: "Ghost gear",
    colorHex: "#15803d",
    colorSoft: "#dcfce7",
    instruction:
      "Fishing net — entanglement risk; report ghost gear when required.",
    examples: [],
  },
  {
    label: "pbag",
    emoji: "🛍️",
    binColor: "Film plastic",
    colorHex: "#ec4899",
    colorSoft: "#fce7f3",
    instruction:
      "Plastic bag — film plastics often need dedicated collection.",
    examples: [],
  },
  {
    label: "pbottle",
    emoji: "🧴",
    binColor: "Rigid plastic",
    colorHex: "#22d3ee",
    colorSoft: "#cffafe",
    instruction:
      "Plastic bottle — compress & recycle where rigid plastics accepted.",
    examples: [],
  },
  {
    label: "plastic",
    emoji: "♳",
    binColor: "Plastic",
    colorHex: "#06b6d4",
    colorSoft: "#cffafe",
    instruction:
      "General plastic fragment — reduce fragmentation; recycle grade permitting.",
    examples: [],
  },
  {
    label: "rod",
    emoji: "🪝",
    binColor: "Metal",
    colorHex: "#57534e",
    colorSoft: "#f5f5f4",
    instruction:
      "Rod / tackle — metal or composite; dispose via hazardous / metal stream if needed.",
    examples: [],
  },
  {
    label: "sunglasses",
    emoji: "🕶️",
    binColor: "Mixed",
    colorHex: "#6366f1",
    colorSoft: "#e0e7ff",
    instruction:
      "Sunglasses — mixed materials; shoreline collection / general waste.",
    examples: [],
  },
  {
    label: "tire",
    emoji: "⭕",
    binColor: "Rubber",
    colorHex: "#1e293b",
    colorSoft: "#e2e8f0",
    instruction:
      "Tire — bulky rubber waste; specialist recycling or controlled disposal.",
    examples: [],
  },
];

export const UNDERWATER_BY_LABEL = UNDERWATER_CLASSES.reduce((out, c) => {
  out[c.label] = c;
  return out;
}, {});

// Fallback when label is missing from the map (API casing drift, etc.)
const UW_UNKNOWN = {
  label: "Unknown",
  emoji: "❔",
  binColor: "Debris",
  colorHex: "#94a3b8",
  colorSoft: "#f1f5f9",
  instruction: "Marine debris class not in the local map.",
  examples: [],
};

export function underwaterClassInfo(label) {
  return UNDERWATER_BY_LABEL[label] || UW_UNKNOWN;
}
