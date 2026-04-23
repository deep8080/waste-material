/**
 * Virtual ultrasonic sensor + fill simulation for smart waste bins.
 * Physical model: sensor at lid measures distance (cm) to waste surface.
 * Empty bin → reading ≈ depthCm; full bin → reading → minCm.
 */

export const BIN_TYPES = ["Organic", "Recyclable", "Hazardous"];

export const LABEL_TO_BIN = {
  Organic: "Organic",
  Recyclable: "Recyclable",
  Hazardous: "Hazardous",
};

/** Default wheelie-bin style capacity for demo */
export const DEFAULT_CAPACITY_L = 240;

/** Bin interior height used only for synthetic ultrasonic (cm) */
export const ULTRASONIC_DEPTH_CM = 85;

/** Alert when simulated fill reaches or exceeds this (%) */
export const BIN_FULL_THRESHOLD = 90;

/** Per-deposit volume jitter (liters) — simulates variable item sizes */
export function randomDepositVolumeLiters() {
  const u = Math.random();
  return 2.5 + u * 7.5; // ~2.5–10 L
}

/**
 * Given true fill ratio [0,1], return a noisy distance reading (cm).
 */
export function syntheticUltrasonicCm(fillRatio, depthCm = ULTRASONIC_DEPTH_CM) {
  const r = Math.min(1, Math.max(0, fillRatio));
  const ideal = depthCm * (1 - r);
  const noise = (Math.random() - 0.5) * 2.8;
  const minCm = 4;
  const maxCm = depthCm - 2;
  return Math.round((Math.min(maxCm, Math.max(minCm, ideal + noise)) * 10)) / 10;
}

/**
 * Optional cross-check: map reading back to implied fill % (noise-free).
 */
export function distanceToImpliedFillPercent(cm, depthCm = ULTRASONIC_DEPTH_CM) {
  const p = 100 * (1 - cm / depthCm);
  return Math.min(100, Math.max(0, p));
}

export function computeFillPercent(currentLiters, capacityLiters) {
  if (capacityLiters <= 0) return 0;
  return Math.min(
    100,
    Math.round(((currentLiters / capacityLiters) * 100 + Number.EPSILON) * 10) / 10,
  );
}

export function isBinFull(fillPercent) {
  return fillPercent >= BIN_FULL_THRESHOLD;
}
