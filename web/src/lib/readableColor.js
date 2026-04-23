/**
 * sRGB relative luminance (WCAG).
 * @param {number} r 0–255
 * @param {number} g 0–255
 * @param {number} b 0–255
 */
function luminance(r, g, b) {
  const lin = (c) => {
    const s = c / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
}

/**
 * Hex fill colour for legend titles on dark UI backgrounds. Dark brand colours
 * are lightened so they stay hue-distinct but meet readable contrast.
 * @param {string} hex
 * @returns {string}
 */
export function readableOnDarkBg(hex) {
  const raw = String(hex || "").trim();
  const m = /^#?([0-9a-f]{6})$/i.exec(raw);
  if (!m) return "#e2e8f0";
  const n = parseInt(m[1], 16);
  const r = (n >> 16) & 255;
  const g = (n >> 8) & 255;
  const b = n & 255;
  const L = luminance(r, g, b);
  if (L >= 0.42) return `#${m[1]}`;
  const t = 0.68;
  const mix = (ch) => Math.min(255, Math.round(ch + (255 - ch) * t));
  const h = (x) => x.toString(16).padStart(2, "0");
  return `#${h(mix(r))}${h(mix(g))}${h(mix(b))}`;
}

/**
 * Ink colour for small pills on a light/neutral background (history cards, etc.).
 * Pastels and light greys become dark slate; saturated colours stay as-is.
 * @param {string} hex
 * @returns {string}
 */
export function readableOnLightChip(hex) {
  const raw = String(hex || "").trim();
  const m = /^#?([0-9a-f]{6})$/i.exec(raw);
  if (!m) return "#0f172a";
  const n = parseInt(m[1], 16);
  const r = (n >> 16) & 255;
  const g = (n >> 8) & 255;
  const b = n & 255;
  const L = luminance(r, g, b);
  if (L >= 0.48) return "#0f172a";
  return `#${m[1]}`;
}

/**
 * Text colour on a solid badge filled with ``hex`` (photo overlay pills).
 * @param {string} hex
 * @returns {string}
 */
export function badgeTextOnColor(hex) {
  const raw = String(hex || "").trim();
  const m = /^#?([0-9a-f]{6})$/i.exec(raw);
  if (!m) return "#fff";
  const n = parseInt(m[1], 16);
  const r = (n >> 16) & 255;
  const g = (n >> 8) & 255;
  const b = n & 255;
  const L = luminance(r, g, b);
  return L >= 0.45 ? "#0f172a" : "#fff";
}
