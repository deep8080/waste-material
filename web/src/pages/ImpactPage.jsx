import { useCallback, useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { UNDERWATER_CLASSES } from "../lib/underwaterClasses.js";
import { getApiErrorMessage } from "../lib/apiClient.js";

const IMPACT_URL = import.meta.env.VITE_IMPACT_URL || "/impact";

// Static fallback used when the Node server isn't running.
const FALLBACK_SDGS = {
  primary: {
    id: 14,
    title: "Life Below Water",
    tagline:
      "Conserve and sustainably use the oceans, seas and marine resources.",
    color: "#0A97D9",
  },
  secondary: [
    {
      id: 11,
      title: "Sustainable Cities and Communities",
      tagline: "Make cities inclusive, safe, resilient and sustainable.",
      color: "#F99D26",
    },
    {
      id: 12,
      title: "Responsible Consumption and Production",
      tagline: "Ensure sustainable consumption and production patterns.",
      color: "#BF8B2E",
    },
  ],
};

function SdgCard({ goal, primary = false }) {
  return (
    <article
      className={`sdg-card ${primary ? "sdg-card-primary" : ""}`}
      style={{ "--sdg-color": goal.color }}
    >
      <div className="sdg-number">SDG {goal.id}</div>
      <h3 className="sdg-title">{goal.title}</h3>
      <p className="sdg-tagline">{goal.tagline}</p>
      {primary && <span className="sdg-badge">Primary goal</span>}
    </article>
  );
}

function ImpactStat({ icon, value, unit, label, caption, accent }) {
  return (
    <div className="impact-stat" style={{ "--stat-color": accent }}>
      <div className="impact-stat-icon">{icon}</div>
      <div className="impact-stat-value">
        {value}
        {unit && <span className="impact-stat-unit">{unit}</span>}
      </div>
      <div className="impact-stat-label">{label}</div>
      <div className="impact-stat-caption">{caption}</div>
    </div>
  );
}

export default function ImpactPage() {
  const [searchParams] = useSearchParams();
  const [classProfile, setClassProfile] = useState(() => {
    const p = searchParams.get("profile");
    return p === "underwater" ? "underwater" : "municipal";
  });
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    const p = searchParams.get("profile");
    if (p === "underwater" || p === "municipal") {
      setClassProfile(p);
    }
  }, [searchParams]);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    setData(null);
    try {
      const q = new URLSearchParams({ classifierProfile: classProfile });
      const res = await fetch(`${IMPACT_URL}?${q}`);
      const json = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(getApiErrorMessage(json, res.status));
      }
      setData(json);
    } catch (err) {
      setError(err.message || "Couldn't fetch impact data.");
    } finally {
      setLoading(false);
    }
  }, [classProfile]);

  useEffect(() => {
    load();
  }, [load]);

  const switchProfile = (next) => {
    if (next === classProfile) return;
    setClassProfile(next);
  };

  const sdgs = data?.sdgs || FALLBACK_SDGS;

  return (
    <>
      <header className="page-header">
        <div>
          <h1 className="page-title">Environmental impact</h1>
          <p className="page-subtitle">
            {classProfile === "municipal" ? (
              <>
                Every image the classifier labels as{" "}
                <strong>Recyclable</strong> is a real-world diversion from
                landfill — and, statistically, from the ocean. Track municipal
                runs against the UN Sustainable Development Goals below.
              </>
            ) : (
              <>
                Underwater debris classifications highlight{" "}
                <strong>marine litter</strong> patterns — especially
                plastic-dominant items — and tie directly to{" "}
                <strong>SDG 14</strong> (Life Below Water).
              </>
            )}
          </p>
          <div
            className="profile-tabs profile-tabs--page"
            role="tablist"
            aria-label="Impact profile"
          >
            <button
              type="button"
              role="tab"
              aria-selected={classProfile === "municipal"}
              className={`tab ${classProfile === "municipal" ? "tab-active" : ""}`}
              onClick={() => switchProfile("municipal")}
            >
              🏙️ Municipal bins
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={classProfile === "underwater"}
              className={`tab ${classProfile === "underwater" ? "tab-active" : ""}`}
              onClick={() => switchProfile("underwater")}
            >
              🌊 Underwater debris
            </button>
          </div>
        </div>
        <button className="btn btn-secondary" onClick={load} disabled={loading}>
          {loading ? "Refreshing…" : "↻ Refresh"}
        </button>
      </header>

      {error && (
        <div className="notice notice-warn">
          ⚠️ {error} — showing placeholder SDG cards. Start the Node history
          service (<code>npm run dev:memory</code>) to get live numbers.
        </div>
      )}

      <section className="sdg-grid">
        <SdgCard goal={sdgs.primary} primary />
        {sdgs.secondary.map((g) => (
          <SdgCard key={g.id} goal={g} />
        ))}
      </section>

      {data && classProfile === "municipal" && (
        <>
          <section className="stat-row">
            <div
              className="stat-card"
              style={{ borderLeft: "4px solid #22c55e" }}
            >
              <div className="stat-label" style={{ color: "#22c55e" }}>
                🌱 Organic · Green bin
              </div>
              <div className="stat-value">{data.organic_count ?? 0}</div>
            </div>
            <div
              className="stat-card"
              style={{ borderLeft: "4px solid #3b82f6" }}
            >
              <div className="stat-label" style={{ color: "#3b82f6" }}>
                ♻️ Recyclable · Blue bin
              </div>
              <div className="stat-value">{data.recyclable_count ?? 0}</div>
            </div>
            <div
              className="stat-card"
              style={{ borderLeft: "4px solid #ef4444" }}
            >
              <div className="stat-label" style={{ color: "#ef4444" }}>
                ⚠️ Hazardous · Red bin
              </div>
              <div className="stat-value">{data.hazardous_count ?? 0}</div>
            </div>
          </section>

          <section className="impact-stats">
            <ImpactStat
              icon="♻️"
              value={data.recyclable_count}
              label="Recyclable items detected"
              caption="Each one is a win for SDG 12 (responsible consumption)."
              accent="#3b82f6"
            />
            <ImpactStat
              icon="🗑️"
              value={data.plastic_diverted_grams}
              unit=" g"
              label="Waste diverted from landfill"
              caption="Estimated mass based on avg 15 g per recyclable item."
              accent="#22d3ee"
            />
            <ImpactStat
              icon="🌊"
              value={data.plastic_kept_from_ocean_grams}
              unit=" g"
              label="Kept from reaching the ocean"
              caption="Using a 30 % mismanaged-to-marine leakage factor (SDG 14)."
              accent="#0A97D9"
            />
            <ImpactStat
              icon="⚠️"
              value={data.hazardous_diverted_grams ?? 0}
              unit=" g"
              label="Hazardous waste handled safely"
              caption="Batteries, e-waste and chemicals sent to specialised facilities."
              accent="#ef4444"
            />
            <ImpactStat
              icon="🌍"
              value={data.co2_saved_kg}
              unit=" kg"
              label="CO₂-equivalent avoided"
              caption="Combined savings from recycling + safe hazardous handling (SDG 11)."
              accent="#F99D26"
            />
          </section>
        </>
      )}

      {data && classProfile === "underwater" && (
        <>
          <section className="stat-row stat-row--scroll">
            <div className="stat-card">
              <div className="stat-label">Total</div>
              <div className="stat-value">{data.total_predictions ?? 0}</div>
            </div>
            {UNDERWATER_CLASSES.map((c) => {
              const n = data.by_class?.[c.label] ?? 0;
              return (
                <div
                  key={c.label}
                  className="stat-card"
                  style={{ borderLeft: `4px solid ${c.colorHex}` }}
                >
                  <div className="stat-label" style={{ color: c.colorHex }}>
                    {c.emoji} {c.label}
                  </div>
                  <div className="stat-value">{n}</div>
                </div>
              );
            })}
          </section>

          <section className="impact-stats">
            <ImpactStat
              icon="🌊"
              value={data.total_predictions ?? 0}
              label="Marine debris images classified"
              caption="Whole-image labels from the underwater / marine-litter model."
              accent="#0ea5e9"
            />
            <ImpactStat
              icon="♳"
              value={data.plastic_debris_items ?? 0}
              label="Plastic-type debris (demo subset)"
              caption="Counts masks, bottles, bags, film, nets, gloves — rough SDG-14 proxy."
              accent="#06b6d4"
            />
            <ImpactStat
              icon="⚖️"
              value={data.estimated_debris_mass_grams ?? 0}
              unit=" g"
              label="Estimated mass catalogued"
              caption="~22 g average per classified image (illustrative classroom coefficient)."
              accent="#38bdf8"
            />
            <ImpactStat
              icon="🐟"
              value={data.plastic_kept_from_ocean_grams ?? 0}
              unit=" g"
              label="Leakage pathway (plastic subset)"
              caption="Same 30 % marine-leakage factor applied to plastic-track mass only."
              accent="#0A97D9"
            />
            <ImpactStat
              icon="🌍"
              value={data.co2_saved_kg ?? 0}
              unit=" kg"
              label="CO₂-equivalent (recovery sketch)"
              caption="If a share of recovered plastic were recycled instead of open dumping."
              accent="#F99D26"
            />
          </section>
        </>
      )}

      <section className="impact-explainer">
        <h2>How your predictions help</h2>

        {classProfile === "municipal" ? (
          <>
            <div className="explainer-row">
              <div className="explainer-icon">🏙️</div>
              <div>
                <h3>1. Waste mismanagement → ocean pollution</h3>
                <p>
                  An estimated <strong>8–12 million tonnes</strong> of plastic
                  enter the world&rsquo;s oceans every year. Most of it starts as
                  regular household or commercial waste that was never sorted.
                  Mixed in with organics, recyclables end up in open landfills
                  where wind, storm drains, and rivers carry them to the sea.
                </p>
              </div>
            </div>

            <div className="explainer-row">
              <div className="explainer-icon">♻️</div>
              <div>
                <h3>2. Classification breaks the chain</h3>
                <p>
                  Splitting waste into <em>Organic</em> and <em>Recyclable</em>{" "}
                  at the source means plastics, paper and metals enter a recovery
                  stream instead of a landfill. That single act removes them from
                  the pipeline that feeds ocean plastic pollution — the core of{" "}
                  <strong>SDG 14 (Life Below Water)</strong>.
                </p>
              </div>
            </div>

            <div className="explainer-row">
              <div className="explainer-icon">🧠</div>
              <div>
                <h3>3. Role of recycling</h3>
                <p>
                  Recycling a single PET bottle avoids about <strong>25 g of
                  CO₂-equivalent emissions</strong> and prevents on average{" "}
                  <strong>~5 g of plastic</strong> per bottle from drifting into
                  the sea. Scale that up across a city — the ambition of{" "}
                  <strong>SDG 11</strong> — and the numbers become meaningful
                  fast.
                </p>
              </div>
            </div>
          </>
        ) : (
          <>
            <div className="explainer-row">
              <div className="explainer-icon">🌊</div>
              <div>
                <h3>1. Marine litter is a land problem too</h3>
                <p>
                  Most debris in coastal waters and the open ocean began as
                  mismanaged waste on land. Classifying underwater or shoreline
                  imagery makes the problem visible and helps prioritise cleanup
                  and prevention — central to <strong>SDG 14</strong>.
                </p>
              </div>
            </div>

            <div className="explainer-row">
              <div className="explainer-icon">♳</div>
              <div>
                <h3>2. Plastic dominates what we can see</h3>
                <p>
                  Bags, bottles, films, nets, and PPE often float or foul habitats.
                  Tracking how often those classes appear informs recovery
                  campaigns and policy — a practical angle on{" "}
                  <strong>SDG 12</strong> (responsible consumption).
                </p>
              </div>
            </div>

            <div className="explainer-row">
              <div className="explainer-icon">🤿</div>
              <div>
                <h3>3. Demo coefficients</h3>
                <p>
                  Mass and CO₂ figures here are <strong>illustrative</strong>,
                  mirroring the municipal dashboard so you can discuss trade-offs
                  in class. Swap in local litter surveys or beach-cleanup weights
                  for real deployments.
                </p>
              </div>
            </div>
          </>
        )}
      </section>

      <div className="cta-row">
        <Link to="/" className="btn btn-primary">
          Make a prediction
        </Link>
        <Link
          to={
            classProfile === "underwater"
              ? "/history?profile=underwater"
              : "/history"
          }
          className="btn btn-ghost"
        >
          View history →
        </Link>
      </div>
    </>
  );
}
