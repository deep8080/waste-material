import mongoose from "mongoose";

const SmartBinSchema = new mongoose.Schema(
  {
    binType: {
      type: String,
      required: true,
      enum: ["Organic", "Recyclable", "Hazardous"],
      unique: true,
      index: true,
    },
    capacityLiters: { type: Number, required: true, default: 240 },
    currentLiters: { type: Number, required: true, default: 0, min: 0 },
    /** Derived from volume; also what “ultrasonic” would imply after noise */
    fillPercent: { type: Number, required: true, default: 0, min: 0, max: 100 },
    /** Last simulated HC-SR04 style reading (cm) */
    ultrasonicCm: { type: Number, default: null },
    binFull: { type: Boolean, default: false },
    depositCount: { type: Number, default: 0 },
    lastDepositAt: { type: Date, default: null },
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

export default mongoose.model("SmartBin", SmartBinSchema);
