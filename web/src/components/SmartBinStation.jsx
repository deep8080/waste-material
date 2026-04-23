import { BIN_META } from "../lib/smartBins.js";

/**
 * Animated smart-bin visual: lid opens when `lidOpen` is true; fill level as liquid column.
 */
export default function SmartBinStation({ bin, lidOpen }) {
  const meta = BIN_META[bin.binType] || BIN_META.Organic;
  const pct = Math.min(100, Math.max(0, bin.fillPercent ?? 0));
  const ultra =
    bin.ultrasonicCm != null && !Number.isNaN(Number(bin.ultrasonicCm))
      ? `${bin.ultrasonicCm} cm`
      : "—";

  return (
    <div
      className={`smart-bin-station ${bin.binFull ? "smart-bin-station--full" : ""}`}
      data-bin={bin.binType}
    >
      <div className="smart-bin-station-header">
        <span className="smart-bin-emoji" aria-hidden="true">
          {meta.emoji}
        </span>
        <div>
          <h3 className="smart-bin-title">{bin.binType}</h3>
          <p className="smart-bin-sub">
            {bin.currentLiters != null && bin.capacityLiters != null
              ? `${bin.currentLiters.toFixed(1)} / ${bin.capacityLiters} L`
              : "IoT simulation"}
          </p>
        </div>
        {bin.binFull && (
          <span className="smart-bin-full-pill" title="Threshold ≥ 90%">
            Bin full
          </span>
        )}
      </div>

      <div
        className="smart-bin-3d"
        style={{ "--bin-accent": meta.color }}
      >
        <div
          className={`smart-bin-lid ${lidOpen ? "smart-bin-lid--open" : ""}`}
          aria-hidden="true"
        >
          <span className="smart-bin-lid-panel" />
        </div>
        <div className="smart-bin-trunk">
          <div
            className="smart-bin-fill"
            style={{
              height: `${pct}%`,
              background: `linear-gradient(180deg, ${meta.color}cc, ${meta.color}66)`,
            }}
          />
          <div className="smart-bin-rim" />
        </div>
        <div className="smart-bin-ultra" title="Simulated HC-SR04 style reading">
          <span className="smart-bin-ultra-label">Ultrasonic</span>
          <strong>{ultra}</strong>
        </div>
      </div>

      <div className="smart-bin-meter">
        <div className="smart-bin-meter-label">
          <span>Fill level</span>
          <strong>{pct.toFixed(1)}%</strong>
        </div>
        <div className="smart-bin-meter-track">
          <div
            className="smart-bin-meter-fill"
            style={{
              width: `${pct}%`,
              background: meta.color,
            }}
          />
        </div>
      </div>
    </div>
  );
}
