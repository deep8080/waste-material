import { randomUUID } from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Router } from "express";
import multer from "multer";
import { HttpError } from "../lib/errors.js";
import { profileMatch } from "../lib/classifierProfile.js";
import { buildPredictionCreatePayload } from "../lib/predictionPayload.js";
import Prediction from "../models/Prediction.js";

const __filename = fileURLToPath(import.meta.url);
const UPLOAD_DIR = path.resolve(path.dirname(__filename), "..", "uploads");

const storage = multer.diskStorage({
  destination: (_req, _file, cb) => cb(null, UPLOAD_DIR),
  filename: (_req, file, cb) => {
    const ext = path.extname(file.originalname) || ".jpg";
    cb(null, `${randomUUID()}${ext.toLowerCase()}`);
  },
});

const upload = multer({
  storage,
  limits: { fileSize: 10 * 1024 * 1024 }, // 10 MB
  fileFilter: (_req, file, cb) => {
    if (!file.mimetype.startsWith("image/")) {
      return cb(new Error("Only image uploads are allowed."));
    }
    cb(null, true);
  },
});

const router = Router();

// POST /history  —  multipart form: file + label + confidence + probabilities + inferenceMs + source
router.post("/", upload.single("file"), async (req, res, next) => {
  try {
    if (!req.file) {
      throw new HttpError(400, "No image file uploaded.", "no_file");
    }
    const { label, confidence } = req.body;
    if (!label || confidence == null) {
      throw new HttpError(
        400,
        "label and confidence are required.",
        "missing_fields",
      );
    }

    const payload = buildPredictionCreatePayload(req.body, req.file);
    const doc = await Prediction.create(payload);

    res.status(201).json(doc);
  } catch (err) {
    next(err);
  }
});

// GET /history?limit=20&skip=0&label=Recyclable&classifierProfile=municipal|underwater
router.get("/", async (req, res, next) => {
  try {
    const limit = Math.min(Number(req.query.limit) || 20, 100);
    const skip = Math.max(Number(req.query.skip) || 0, 0);
    const query = {};
    if (req.query.label) query.label = req.query.label;
    const prof = req.query.classifierProfile;
    if (prof === "municipal" || prof === "underwater") {
      Object.assign(query, profileMatch(prof));
    }

    const [items, total] = await Promise.all([
      Prediction.find(query).sort({ createdAt: -1 }).skip(skip).limit(limit),
      Prediction.countDocuments(query),
    ]);

    res.json({ items, total, limit, skip });
  } catch (err) {
    next(err);
  }
});

// GET /history/stats?classifierProfile=municipal|underwater
router.get("/stats", async (req, res, next) => {
  try {
    const stages = [];
    const prof = req.query.classifierProfile;
    if (prof === "municipal" || prof === "underwater") {
      stages.push({ $match: profileMatch(prof) });
    }
    stages.push({
      $group: {
        _id: "$label",
        count: { $sum: 1 },
        avgConfidence: { $avg: "$confidence" },
      },
    });
    const agg = await Prediction.aggregate(stages);
    const stats = agg.reduce((out, row) => {
      out[row._id] = { count: row.count, avgConfidence: row.avgConfidence };
      return out;
    }, {});
    const total = agg.reduce((n, r) => n + r.count, 0);
    res.json({ total, byClass: stats });
  } catch (err) {
    next(err);
  }
});

// DELETE /history/:id  —  removes a single entry + its image file
router.delete("/:id", async (req, res, next) => {
  try {
    const doc = await Prediction.findByIdAndDelete(req.params.id);
    if (!doc) throw new HttpError(404, "Not found.", "not_found");

    const filename = path.basename(doc.imageUrl);
    fs.unlink(path.join(UPLOAD_DIR, filename)).catch(() => {});
    if (doc.heatmapUrl) {
      const hf = path.basename(doc.heatmapUrl);
      fs.unlink(path.join(UPLOAD_DIR, hf)).catch(() => {});
    }

    res.json({ ok: true, id: doc.id });
  } catch (err) {
    next(err);
  }
});

// DELETE /history?classifierProfile=municipal|underwater  —  clear only that profile; omit param to wipe DB + uploads
router.delete("/", async (req, res, next) => {
  try {
    const prof = req.query.classifierProfile;
    if (prof === "municipal" || prof === "underwater") {
      const filter = profileMatch(prof);
      const toDelete = await Prediction.find(filter).select("imageUrl heatmapUrl").lean();
      await Prediction.deleteMany(filter);
      const unlinkSet = new Set();
      for (const doc of toDelete) {
        if (doc.imageUrl) unlinkSet.add(path.basename(doc.imageUrl));
        if (doc.heatmapUrl) unlinkSet.add(path.basename(doc.heatmapUrl));
      }
      await Promise.all(
        [...unlinkSet].map((f) => fs.unlink(path.join(UPLOAD_DIR, f)).catch(() => {})),
      );
    } else {
      await Prediction.deleteMany({});
      const files = await fs.readdir(UPLOAD_DIR).catch(() => []);
      await Promise.all(
        files
          .filter((f) => f !== ".gitkeep")
          .map((f) => fs.unlink(path.join(UPLOAD_DIR, f)).catch(() => {})),
      );
    }
    res.json({ ok: true });
  } catch (err) {
    next(err);
  }
});

export default router;
