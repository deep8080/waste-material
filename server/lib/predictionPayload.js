/**
 * Build Mongoose fields for POST /history from multipart body + multer file.
 */

import { HttpError } from "./errors.js";

const LABEL_TO_BIN = { Organic: "Green", Recyclable: "Blue", Hazardous: "Red" };

function optionalNumber(v) {
  if (v == null || v === "") return undefined;
  const n = Number(v);
  return Number.isFinite(n) ? n : undefined;
}

function optionalBool(v) {
  if (v === "true" || v === true) return true;
  if (v === "false" || v === false) return false;
  return undefined;
}

/**
 * @param {Record<string, string>} body
 * @param {import("multer").File} file
 */
const SOURCE_VALUES = new Set(["upload", "camera", "unknown"]);

export function buildPredictionCreatePayload(body, file) {
  const effectiveBin = body.binColor || LABEL_TO_BIN[body.label];
  let probabilities;
  if (body.probabilities) {
    try {
      probabilities = JSON.parse(body.probabilities);
    } catch {
      throw new HttpError(400, "Invalid probabilities JSON", "invalid_probabilities");
    }
  }

  const classifierProfile =
    body.classifierProfile === "underwater" ? "underwater" : "municipal";

  const rawConf = Number(body.confidence);
  if (!Number.isFinite(rawConf)) {
    throw new HttpError(400, "confidence must be a number.", "invalid_confidence");
  }
  const confidence = Math.min(1, Math.max(0, rawConf));

  const rawSource = (body.source || "unknown").trim();
  const source = SOURCE_VALUES.has(rawSource) ? rawSource : "unknown";

  return {
    imageUrl: `/images/${file.filename}`,
    originalName: body.originalName || file.originalname,
    label: body.label,
    confidence,
    probabilities,
    classifierProfile,
    inferenceMs:
      body.inferenceMs != null && body.inferenceMs !== ""
        ? Number(body.inferenceMs)
        : undefined,
    source,
    binColor: effectiveBin,
    contaminationScore: optionalNumber(body.contaminationScore),
    contaminationThreshold: optionalNumber(body.contaminationThreshold),
    contaminated: optionalBool(body.contaminated),
    rejectSpecialHandling: optionalBool(body.rejectSpecialHandling),
    routingNote: body.routingNote || undefined,
  };
}
