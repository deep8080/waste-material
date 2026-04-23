import mongoose from "mongoose";

const BinFillSnapshotSchema = new mongoose.Schema(
  {
    binType: {
      type: String,
      required: true,
      enum: ["Organic", "Recyclable", "Hazardous"],
      index: true,
    },
    fillPercent: { type: Number, required: true, min: 0, max: 100 },
    ultrasonicCm: { type: Number },
    volumeDeltaLiters: { type: Number },
    currentLitersAfter: { type: Number },
    binFull: { type: Boolean, default: false },
    predictionId: { type: mongoose.Schema.Types.ObjectId, ref: "Prediction", default: null },
    at: { type: Date, default: Date.now, index: true },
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

export default mongoose.model("BinFillSnapshot", BinFillSnapshotSchema);
