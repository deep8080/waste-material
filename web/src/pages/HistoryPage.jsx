import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { CLASSES, classInfo } from "../lib/classes.js";
import {
  UNDERWATER_CLASSES,
  underwaterClassInfo,
} from "../lib/underwaterClasses.js";
import { getApiErrorMessage } from "../lib/apiClient.js";
import { badgeTextOnColor, readableOnLightChip } from "../lib/readableColor.js";

const HISTORY_URL = import.meta.env.VITE_HISTORY_URL || "/history";
const PAGE_SIZE = 12;

function formatAbsolute(iso) {
  const d = new Date(iso);
  return d.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function formatRelative(iso) {
  const diffMs = Date.now() - new Date(iso).getTime();
  const mins = Math.round(diffMs / 60000);
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins} min ago`;
  const hours = Math.round(mins / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.round(hours / 24);
  if (days < 30) return `${days}d ago`;
  return formatAbsolute(iso);
}

function sourceIcon(source) {
  if (source === "camera") return "📷";
  if (source === "upload") return "📁";
  return "❔";
}

export default function HistoryPage() {
  const [searchParams] = useSearchParams();
  const [classProfile, setClassProfile] = useState(() => {
    const p = searchParams.get("profile");
    return p === "underwater" ? "underwater" : "municipal";
  });
  const [items, setItems] = useState([]);
  const [stats, setStats] = useState(null);
  const [total, setTotal] = useState(0);
  const [skip, setSkip] = useState(0);
  const [labelFilter, setLabelFilter] = useState("all");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const profileClasses =
    classProfile === "underwater" ? UNDERWATER_CLASSES : CLASSES;

  useEffect(() => {
    const p = searchParams.get("profile");
    if (p === "underwater" || p === "municipal") {
      setClassProfile(p);
      setSkip(0);
      setLabelFilter("all");
    }
  }, [searchParams]);

  const resolveClassInfo = (label) =>
    classProfile === "underwater"
      ? underwaterClassInfo(label)
      : classInfo(label);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const params = new URLSearchParams({
        limit: String(PAGE_SIZE),
        skip: String(skip),
        classifierProfile: classProfile,
      });
      if (labelFilter !== "all") params.set("label", labelFilter);

      const statsParams = new URLSearchParams({
        classifierProfile: classProfile,
      });

      const [listRes, statsRes] = await Promise.all([
        fetch(`${HISTORY_URL}?${params}`),
        fetch(`${HISTORY_URL}/stats?${statsParams}`),
      ]);
      const listJson = await listRes.json().catch(() => ({}));
      if (!listRes.ok) {
        throw new Error(getApiErrorMessage(listJson, listRes.status));
      }
      setItems(listJson.items || []);
      setTotal(listJson.total || 0);
      if (statsRes.ok) setStats(await statsRes.json());
    } catch (err) {
      let msg = err.message || "Couldn't load history.";
      if (/failed to fetch|networkerror|load failed/i.test(msg)) {
        msg +=
          " Start the history API on port 3001 (e.g. cd server && npm run dev:memory) and restart Vite.";
      }
      setError(msg);
    } finally {
      setLoading(false);
    }
  }, [skip, labelFilter, classProfile]);

  useEffect(() => {
    load();
  }, [load]);

  const removeOne = async (id) => {
    const prev = items;
    setItems((xs) => xs.filter((x) => x.id !== id));
    try {
      const res = await fetch(`${HISTORY_URL}/${id}`, { method: "DELETE" });
      const delJson = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(getApiErrorMessage(delJson, res.status));
      }
      load();
    } catch (err) {
      setItems(prev);
      setError(err.message || "Couldn't delete entry.");
    }
  };

  const clearAll = async () => {
    const scope =
      classProfile === "municipal" ? "municipal" : "underwater debris";
    if (
      !window.confirm(
        `Delete all ${scope} predictions in history? This cannot be undone.`,
      )
    ) {
      return;
    }
    try {
      const q = new URLSearchParams({ classifierProfile: classProfile });
      const res = await fetch(`${HISTORY_URL}?${q}`, { method: "DELETE" });
      const clr = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(getApiErrorMessage(clr, res.status));
      }
      setSkip(0);
      load();
    } catch (err) {
      setError(err.message || "Couldn't clear history.");
    }
  };

  const pageInfo = useMemo(() => {
    if (total === 0) return "";
    const start = skip + 1;
    const end = Math.min(skip + items.length, total);
    return `${start}–${end} of ${total}`;
  }, [items.length, skip, total]);

  const hasPrev = skip > 0;
  const hasNext = skip + PAGE_SIZE < total;

  const filterWith = (next) => {
    setSkip(0);
    setLabelFilter(next);
  };

  const switchProfile = (next) => {
    if (next === classProfile) return;
    setClassProfile(next);
    setSkip(0);
    setLabelFilter("all");
  };

  return (
    <>
      <header className="page-header">
        <div>
          <h1 className="page-title">Prediction history</h1>
          <p className="page-subtitle">
            {classProfile === "municipal" ? (
              <>
                Municipal bin classifications (Green / Blue / Red) — browse,
                filter, or clean up past runs here.
              </>
            ) : (
              <>
                Underwater debris runs (marine-litter classes) — same history
                store, filtered to underwater profile only.
              </>
            )}
          </p>
          <div
            className="profile-tabs profile-tabs--page"
            role="tablist"
            aria-label="History profile"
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
        <Link to="/" className="btn btn-secondary">
          + New prediction
        </Link>
      </header>

      {stats && (
        <section className="stat-row stat-row--scroll">
          <div className="stat-card">
            <div className="stat-label">Total</div>
            <div className="stat-value">{stats.total}</div>
          </div>
          {profileClasses.map((c) => {
            const bucket = stats.byClass?.[c.label];
            return (
              <div
                key={c.label}
                className="stat-card"
                style={{
                  borderLeft: `4px solid ${c.colorHex}`,
                }}
              >
                <div className="stat-label" style={{ color: c.colorHex }}>
                  {c.emoji} {c.label}
                </div>
                <div className="stat-value">{bucket?.count ?? 0}</div>
                <div className="stat-sub">
                  avg{" "}
                  {bucket?.avgConfidence != null
                    ? `${(bucket.avgConfidence * 100).toFixed(1)}%`
                    : "—"}
                </div>
              </div>
            );
          })}
        </section>
      )}

      <section className="toolbar">
        <div className="filter-group" role="tablist" aria-label="Filter by label">
          {[
            { id: "all", label: "All", color: "#64748b" },
            ...profileClasses.map((c) => ({
              id: c.label,
              label: `${c.emoji} ${c.label}`,
              color: c.colorHex,
            })),
          ].map((opt) => (
            <button
              key={opt.id}
              role="tab"
              aria-selected={labelFilter === opt.id}
              className={`chip ${labelFilter === opt.id ? "chip-active" : ""}`}
              onClick={() => filterWith(opt.id)}
              style={
                labelFilter === opt.id
                  ? { borderColor: opt.color, color: opt.color }
                  : undefined
              }
            >
              {opt.label}
            </button>
          ))}
        </div>
        <div className="toolbar-actions">
          <button className="btn btn-ghost" onClick={load} disabled={loading}>
            {loading ? "Loading…" : "↻ Refresh"}
          </button>
          {total > 0 && (
            <button className="btn btn-danger" onClick={clearAll} disabled={loading}>
              Clear all
            </button>
          )}
        </div>
      </section>

      {error && <div className="error">⚠️ {error}</div>}

      {!loading && items.length === 0 && !error && (
        <div className="empty-state">
          <div className="empty-icon">🗂️</div>
          <h2>No predictions{labelFilter !== "all" ? ` for ${labelFilter}` : " yet"}</h2>
          <p>
            {labelFilter !== "all" ? (
              <>
                Try a different filter, or{" "}
                <button className="link" onClick={() => filterWith("all")}>
                  show all
                </button>
                .
              </>
            ) : (
              <>
                Head back to the <Link to="/">classifier</Link>, select{" "}
                {classProfile === "underwater" ? (
                  <>🌊 Underwater debris</>
                ) : (
                  <>🏙️ Municipal bins</>
                )}
                , run a prediction — it&rsquo;ll show up in this tab.
              </>
            )}
          </p>
        </div>
      )}

      <div className="history-cards">
        {items.map((item) => {
          const pct = (item.confidence * 100).toFixed(1);
          const info = resolveClassInfo(item.label);
          return (
            <article
              key={item.id}
              className="history-card"
              style={{ borderTop: `4px solid ${info.colorHex}` }}
            >
              <div className="history-card-image">
                <img
                  src={item.imageUrl}
                  alt={item.originalName || "prediction"}
                  loading="lazy"
                />
                <button
                  className="history-card-delete"
                  onClick={() => removeOne(item.id)}
                  aria-label="Delete this entry"
                  title="Delete"
                >
                  ✕
                </button>
                <span
                  className="badge history-card-badge"
                  style={{
                    background: info.colorHex,
                    color: badgeTextOnColor(info.colorHex),
                  }}
                >
                  {info.emoji} {item.label}
                </span>
              </div>

              <div className="history-card-body">
                <div className="history-card-top">
                  <div
                    className="history-card-filename"
                    title={item.originalName}
                  >
                    {item.originalName || "prediction"}
                  </div>
                  <div
                    className="history-card-source"
                    title={`Captured via ${item.source}`}
                  >
                    {sourceIcon(item.source)}
                  </div>
                </div>

                <div
                  className="bin-color-chip bin-color-chip--history"
                  style={{
                    color: readableOnLightChip(info.colorHex),
                    borderColor: info.colorHex,
                    display: "inline-block",
                    marginBottom: 8,
                  }}
                >
                  {classProfile === "municipal"
                    ? `${(item.binColor || info.binColor).toUpperCase()} BIN`
                    : `${info.binColor.toUpperCase()} · marine class`}
                </div>

                {classProfile === "municipal" &&
                  (item.rejectSpecialHandling ||
                    item.contaminated ||
                    item.contaminationScore != null) && (
                  <div className="history-contamination-row">
                    {item.rejectSpecialHandling && (
                      <span className="contamination-badge contamination-badge--reject">
                        Reject / special handling
                      </span>
                    )}
                    {!item.rejectSpecialHandling && item.contaminated && (
                      <span className="contamination-badge contamination-badge--warn">
                        Contamination risk
                      </span>
                    )}
                    {item.contaminationScore != null && (
                      <span className="history-contamination-score" title="QC score">
                        {(item.contaminationScore * 100).toFixed(0)}% contam.
                      </span>
                    )}
                  </div>
                )}

                <div className="history-card-confidence">
                  <div className="confidence-label">
                    <span>Confidence</span>
                    <strong>{pct}%</strong>
                  </div>
                  <div className="progress">
                    <div
                      className="progress-fill"
                      style={{
                        width: `${pct}%`,
                        background: info.colorHex,
                      }}
                    />
                  </div>
                </div>

                {item.probabilities && (
                  <div className="history-card-probs">
                    {profileClasses
                      .filter((c) => item.probabilities[c.label] != null)
                      .map((c) => (
                      <span key={c.label} style={{ color: c.colorHex }}>
                        {c.emoji}{" "}
                        {(item.probabilities[c.label] * 100).toFixed(1)}%
                      </span>
                    ))}
                  </div>
                )}

                <footer className="history-card-footer">
                  <time
                    dateTime={item.createdAt}
                    title={formatAbsolute(item.createdAt)}
                  >
                    🕒 {formatRelative(item.createdAt)}
                  </time>
                  {item.inferenceMs != null && (
                    <span title="Inference latency">
                      ⚡ {item.inferenceMs.toFixed(0)} ms
                    </span>
                  )}
                </footer>
              </div>
            </article>
          );
        })}
      </div>

      {total > PAGE_SIZE && (
        <nav className="pagination" aria-label="History pagination">
          <button
            className="btn btn-ghost"
            onClick={() => setSkip((s) => Math.max(s - PAGE_SIZE, 0))}
            disabled={!hasPrev || loading}
          >
            ← Previous
          </button>
          <span className="pagination-info">{pageInfo}</span>
          <button
            className="btn btn-ghost"
            onClick={() => setSkip((s) => s + PAGE_SIZE)}
            disabled={!hasNext || loading}
          >
            Next →
          </button>
        </nav>
      )}
    </>
  );
}
