/** @typedef {{ binType: string, fillPercent: number, ultrasonicCm?: number|null, lastDepositAt?: string|null }} BinState */

/**
 * Smart-bins API base (no trailing slash). Express mounts routes at `/bins`.
 * If you set VITE_BINS_URL to a bare origin (e.g. http://127.0.0.1:3001), `/bins` is appended.
 */
function normalizeBinsBaseUrl(raw) {
  const v = raw?.trim();
  if (!v) return "/bins";
  let s = v.replace(/\/+$/, "");
  if (s.endsWith("/bins")) return s;
  if (s.startsWith("/")) {
    const p = s.replace(/\/+$/, "") || "/";
    return p.endsWith("/bins") ? p : "/bins";
  }
  try {
    const u = new URL(s);
    const path = (u.pathname || "/").replace(/\/+$/, "") || "/";
    if (path === "/" || path === "") {
      u.pathname = "/bins";
      return `${u.origin}${u.pathname}`;
    }
    return s;
  } catch {
    return "/bins";
  }
}

export const BINS_URL = normalizeBinsBaseUrl(import.meta.env.VITE_BINS_URL);

/** Dispatched on `window` after a successful virtual bin deposit (for dashboard sync). */
export const SMARTBIN_DEPOSIT_EVENT = "smartbin-deposit";

export const BIN_META = {
  Organic: { color: "#f59e0b", emoji: "🟢", accent: "var(--organic)" },
  Recyclable: { color: "#10b981", emoji: "🔵", accent: "var(--recyclable)" },
  Hazardous: { color: "#f87171", emoji: "🔴", accent: "var(--error)" },
};

/**
 * @param {{ at: string, binType: string, fillPercent: number }[]} snapshots
 */
export function snapshotsToChartRows(snapshots) {
  if (!snapshots.length) return [];
  const sorted = [...snapshots].sort(
    (a, b) => new Date(a.at).getTime() - new Date(b.at).getTime(),
  );
  const carry = { Organic: 0, Recyclable: 0, Hazardous: 0 };
  return sorted.map((s) => {
    carry[s.binType] = s.fillPercent;
    const d = new Date(s.at);
    return {
      at: s.at,
      tick: d.toLocaleTimeString(undefined, {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      }),
      Organic: carry.Organic,
      Recyclable: carry.Recyclable,
      Hazardous: carry.Hazardous,
    };
  });
}
