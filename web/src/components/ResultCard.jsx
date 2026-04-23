import { CLASSES, classInfo } from "../lib/classes.js";

/**
 * ResultCard
 * ----------
 * Shows the classifier's winning class, the matching colour-coded bin
 * the user should throw the item in, plus a per-class probability bar
 * chart (supports 2-class legacy models and the new 3-class model).
 *
 * @param {{ result: object, displayClasses?: typeof CLASSES, uiProfile?: string }} props
 */
export default function ResultCard({ result, displayClasses, uiProfile }) {
  const { label, confidence, probabilities, top3, inference_ms, bin, contamination } =
    result;

  const underwaterUiButMunicipalApi =
    uiProfile === "underwater" && result.classifier_profile === "municipal";
  const legend = displayClasses ?? CLASSES;

  const resolveInfo = (lbl) => {
    if (displayClasses) {
      const fromLegend = legend.find((c) => c.label === lbl);
      if (fromLegend) return fromLegend;
    }
    return classInfo(lbl);
  };

  const info = resolveInfo(label);
  const c = contamination;

  // Prefer the API-supplied bin info (always fresh) and fall back to the
  // static front-end table so the UI still works if the API is older.
  const binColorName = bin?.color || info.binColor;
  const binColorHex = bin?.colorHex || info.colorHex;
  const instruction = bin?.instruction || info.instruction;
  const emoji = bin?.emoji || info.emoji;

  // Always render every canonical class (0 % when the model didn't produce
  // one) so users can see at a glance that all three bins exist -- even
  // when a legacy 2-class model is loaded.
  const probs = probabilities || {};
  const known = legend.map((c) => c.label);
  const orderedEntries = [
    ...legend.map((c) => [c.label, probs[c.label] ?? 0]),
    ...Object.entries(probs).filter(([l]) => !known.includes(l)),
  ];

  return (
    <div
      className="result"
      style={{
        borderColor: binColorHex,
        background: `linear-gradient(180deg, ${info.colorSoft || "#fff"} 0%, #ffffff 100%)`,
      }}
    >
      {underwaterUiButMunicipalApi && (
        <div className="result-model-mismatch" role="alert">
          <strong>Wrong model on the server.</strong> You chose underwater debris, but
          the API ran the <strong>municipal 3-bin</strong> classifier — that is why
          labels like <code>cellphone</code> stay at 0% and you see Organic / Recyclable /
          Hazardous instead. Restart the FastAPI app from the project root, free port
          8000 (or fix the proxy), and ensure{" "}
          <code>GET /health</code> shows{" "}
          <code>underwater_model_loaded: true</code>.
        </div>
      )}

      <div className="result-header">
        <span className="result-emoji" aria-hidden="true">{emoji}</span>
        <div>
          <div className="result-label" style={{ color: binColorHex }}>
            {label}
          </div>
          <div className="result-confidence">
            {(confidence * 100).toFixed(1)}% confidence
          </div>
        </div>
      </div>

      {c && (
        <div className="contamination-block">
          <div className="contamination-metrics">
            <span
              className={`contamination-badge ${
                c.reject_special_handling
                  ? "contamination-badge--reject"
                  : c.contaminated
                    ? "contamination-badge--warn"
                    : "contamination-badge--ok"
              }`}
            >
              {c.reject_special_handling
                ? "Reject / special handling"
                : c.contaminated
                  ? "Contamination risk"
                  : "Contamination: low"}
            </span>
            <span className="contamination-score" title="Model + vision QC layer">
              Score {(c.contamination_score * 100).toFixed(1)}%
              <span className="contamination-threshold">
                {" "}
                (threshold {(c.contamination_threshold * 100).toFixed(0)}%)
              </span>
            </span>
          </div>
          {c.reject_special_handling && (
            <p className="contamination-reject-copy">
              This stream looks <strong>contaminated</strong> for clean recycling
              (e.g. grease, food residue, or wet fibre). Do{" "}
              <strong>not</strong> place in the blue dry-recycling bin — use{" "}
              <strong>reject / special handling</strong> per local rules.
            </p>
          )}
          {!c.reject_special_handling && c.contaminated && (
            <p className="contamination-warn-copy">
              Elevated contamination signals — verify before single-stream
              recycling.
            </p>
          )}
        </div>
      )}

      {/* Big colour-coded bin call-to-action */}
      <div
        className="bin-callout"
        style={{
          borderColor: binColorHex,
          background: `${binColorHex}14`, // ~8% alpha
        }}
      >
        <div className="bin-icon" style={{ background: binColorHex }}>
          <span aria-hidden="true">🗑️</span>
        </div>
        <div className="bin-text">
          <div
            className="bin-color-chip"
            style={{ color: binColorHex, borderColor: binColorHex }}
          >
            {binColorName.toUpperCase()} BIN
          </div>
          <div className="bin-instruction">{instruction}</div>
        </div>
      </div>

      {Array.isArray(top3) && top3.length > 0 && (
        <div className="top3-chips top3-chips--card">
          <span className="top3-title">Top predictions</span>
          <div className="top3-chip-row">
            {top3.map((row, i) => (
              <span key={`${row.label}-${i}`} className="top3-chip">
                {i + 1}. {row.label}{" "}
                <strong>{(row.probability * 100).toFixed(1)}%</strong>
              </span>
            ))}
          </div>
        </div>
      )}

      <div className="bars">
        {orderedEntries.map(([cls, p]) => {
          const clsInfo = resolveInfo(cls);
          return (
            <div key={cls} className="bar-row">
              <div className="bar-label">
                <span>
                  <span style={{ marginRight: 6 }}>{clsInfo.emoji}</span>
                  {cls}
                </span>
                <span>{(p * 100).toFixed(1)}%</span>
              </div>
              <div className="bar-track">
                <div
                  className="bar-fill"
                  style={{
                    width: `${p * 100}%`,
                    background: clsInfo.colorHex,
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>

      <div className="result-meta">
        Inference: {inference_ms?.toFixed?.(1) ?? inference_ms} ms
      </div>
    </div>
  );
}
