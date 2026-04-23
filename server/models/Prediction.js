import mongoose from "mongoose";

const PredictionSchema = new mongoose.Schema(
  {
    imageUrl: { type: String, required: true },
    originalName: { type: String },
    /** Municipal: Organic | Recyclable | Hazardous. Underwater: dataset labels (e.g. pbottle). */
    label: { type: String, required: true, index: true },
    confidence: { type: Number, required: true, min: 0, max: 1 },
    /** Full softmax map from the API (3 keys for municipal, 15 for underwater). */
    probabilities: { type: mongoose.Schema.Types.Mixed },
    binColor: { type: String },
    classifierProfile: {
      type: String,
      enum: ["municipal", "underwater"],
      default: "municipal",
      index: true,
    },
    /** Optional overlay PNG from legacy flows; served from /images/* when set */
    heatmapUrl: { type: String },
    inferenceMs: { type: Number },
    /** Secondary contamination layer (dry-recycling QC) */
    contaminationScore: { type: Number, min: 0, max: 1 },
    contaminationThreshold: { type: Number },
    contaminated: { type: Boolean },
    rejectSpecialHandling: { type: Boolean },
    routingNote: { type: String },
    source: { type: String, enum: ["upload", "camera", "unknown"], default: "unknown" },
    createdAt: { type: Date, default: Date.now, index: true },
  },
  {
    versionKey: false,
    toJSON: {
      virtuals: true,
      transform: (_doc, ret) => {
        ret.id = ret._id;
        delete ret._id;
        return ret;
      },
    },
  },
);

export default mongoose.model("Prediction", PredictionSchema);
