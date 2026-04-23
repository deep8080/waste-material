import { Router } from "express";
import mongoose from "mongoose";
import BinFillSnapshot from "../models/BinFillSnapshot.js";
import Prediction from "../models/Prediction.js";
import SmartBin from "../models/SmartBin.js";
import {
  BIN_TYPES,
  BIN_FULL_THRESHOLD,
  DEFAULT_CAPACITY_L,
  LABEL_TO_BIN,
  computeFillPercent,
  isBinFull,
  randomDepositVolumeLiters,
  syntheticUltrasonicCm,
} from "../lib/binIoTSim.js";

const router = Router();

async function ensureBinsSeeded() {
  await Promise.all(
    BIN_TYPES.map((binType) =>
      SmartBin.findOneAndUpdate(
        { binType },
        {
          $setOnInsert: {
            binType,
            capacityLiters: DEFAULT_CAPACITY_L,
            currentLiters: 0,
            fillPercent: 0,
            ultrasonicCm: syntheticUltrasonicCm(0),
            binFull: false,
            depositCount: 0,
            lastDepositAt: null,
          },
        },
        { upsert: true, new: true },
      ),
    ),
  );
}

function serializeBin(doc) {
  const j = doc.toJSON();
  return {
    id: j.id,
    binType: j.binType,
    capacityLiters: j.capacityLiters,
    currentLiters: j.currentLiters,
    fillPercent: j.fillPercent,
    ultrasonicCm: j.ultrasonicCm,
    binFull: j.binFull,
    depositCount: j.depositCount,
    lastDepositAt: j.lastDepositAt,
  };
}

/** GET /bins — current state of all smart bins + active alerts */
router.get("/", async (_req, res, next) => {
  try {
    await ensureBinsSeeded();
    const bins = await SmartBin.find({}).sort({ binType: 1 }).lean();
    const normalized = bins.map((b) => ({
      id: String(b._id),
      binType: b.binType,
      capacityLiters: b.capacityLiters,
      currentLiters: b.currentLiters,
      fillPercent: b.fillPercent,
      ultrasonicCm: b.ultrasonicCm,
      binFull: b.binFull,
      depositCount: b.depositCount,
      lastDepositAt: b.lastDepositAt,
    }));
    const alerts = normalized
      .filter((b) => b.binFull)
      .map((b) => ({
        severity: "critical",
        code: "BIN_FULL",
        binType: b.binType,
        message: `${b.binType} bin at or above ${BIN_FULL_THRESHOLD}% — schedule collection.`,
        fillPercent: b.fillPercent,
      }));
    res.json({ bins: normalized, alerts, thresholdPercent: BIN_FULL_THRESHOLD });
  } catch (err) {
    next(err);
  }
});

/**
 * POST /bins/deposit
 * Body: { label: "Organic"|"Recyclable"|"Hazardous", predictionId?: string }
 * Called after a successful classification + history save to route waste virtually.
 */
router.post("/deposit", async (req, res, next) => {
  try {
    await ensureBinsSeeded();
    const { label, predictionId } = req.body || {};
    const binType = LABEL_TO_BIN[label];
    if (!binType) {
      return res.status(400).json({
        error: "label must be one of: Organic, Recyclable, Hazardous",
      });
    }

    let predOid = null;
    if (predictionId) {
      if (!mongoose.isValidObjectId(predictionId)) {
        return res.status(400).json({ error: "invalid predictionId" });
      }
      predOid = new mongoose.Types.ObjectId(predictionId);
      const exists = await Prediction.exists({ _id: predOid });
      if (!exists) {
        return res.status(404).json({ error: "prediction not found" });
      }
    }

    const vol = randomDepositVolumeLiters();
    const bin = await SmartBin.findOne({ binType });
    if (!bin) return res.status(500).json({ error: "bin missing" });

    const nextLiters = Math.min(bin.capacityLiters, bin.currentLiters + vol);
    const fillPct = computeFillPercent(nextLiters, bin.capacityLiters);
    const ultra = syntheticUltrasonicCm(fillPct / 100);
    const full = isBinFull(fillPct);

    bin.currentLiters = nextLiters;
    bin.fillPercent = fillPct;
    bin.ultrasonicCm = ultra;
    bin.binFull = full;
    bin.depositCount += 1;
    bin.lastDepositAt = new Date();
    await bin.save();

    await BinFillSnapshot.create({
      binType,
      fillPercent: fillPct,
      ultrasonicCm: ultra,
      volumeDeltaLiters: vol,
      currentLitersAfter: nextLiters,
      binFull: full,
      predictionId: predOid,
    });

    const all = await SmartBin.find({}).sort({ binType: 1 });
    const bins = all.map(serializeBin);
    const alerts = bins
      .filter((b) => b.binFull)
      .map((b) => ({
        severity: "critical",
        code: "BIN_FULL",
        binType: b.binType,
        message: `${b.binType} bin at or above ${BIN_FULL_THRESHOLD}% — schedule collection.`,
        fillPercent: b.fillPercent,
      }));

    res.json({
      deposited: { binType, volumeDeltaLiters: vol, fillPercent: fillPct, binFull: full },
      bins,
      alerts,
      thresholdPercent: BIN_FULL_THRESHOLD,
    });
  } catch (err) {
    next(err);
  }
});

/** GET /bins/history — time series for charts */
router.get("/history", async (req, res, next) => {
  try {
    const limit = Math.min(Number(req.query.limit) || 200, 2000);
    const binType = req.query.binType;
    const q = {};
    if (binType && BIN_TYPES.includes(binType)) q.binType = binType;

    const snapshots = await BinFillSnapshot.find(q)
      .sort({ at: -1 })
      .limit(limit)
      .lean();

    const items = snapshots.reverse().map((s) => ({
      id: String(s._id),
      binType: s.binType,
      fillPercent: s.fillPercent,
      ultrasonicCm: s.ultrasonicCm,
      volumeDeltaLiters: s.volumeDeltaLiters,
      currentLitersAfter: s.currentLitersAfter,
      binFull: s.binFull,
      at: s.at,
    }));

    res.json({ items, limit });
  } catch (err) {
    next(err);
  }
});

/** POST /bins/reset — zero all bins and clear fill history (demo) */
router.post("/reset", async (_req, res, next) => {
  try {
    await BinFillSnapshot.deleteMany({});
    await SmartBin.updateMany(
      {},
      {
        $set: {
          currentLiters: 0,
          fillPercent: 0,
          ultrasonicCm: syntheticUltrasonicCm(0),
          binFull: false,
          depositCount: 0,
          lastDepositAt: null,
        },
      },
    );
    await ensureBinsSeeded();
    const all = await SmartBin.find({}).sort({ binType: 1 });
    res.json({
      ok: true,
      bins: all.map(serializeBin),
      thresholdPercent: BIN_FULL_THRESHOLD,
    });
  } catch (err) {
    next(err);
  }
});

export default router;
