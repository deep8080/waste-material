import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import SmartBinStation from "../components/SmartBinStation.jsx";
import { getApiErrorMessage } from "../lib/apiClient.js";
import {
  BIN_META,
  BINS_URL,
  SMARTBIN_DEPOSIT_EVENT,
  snapshotsToChartRows,
} from "../lib/smartBins.js";

const POLL_MS = 4000;
const LID_ANIM_MS = 2200;

export default function SmartBinsPage() {
  const [classProfile, setClassProfile] = useState("municipal"); // "municipal" | "underwater"
  const [bins, setBins] = useState([]);
  const [alerts, setAlerts] = useState([]);
  const [thresholdPercent, setThresholdPercent] = useState(90);
  const [chartRows, setChartRows] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [resetting, setResetting] = useState(false);
  const [lidOpenByType, setLidOpenByType] = useState({
    Organic: false,
    Recyclable: false,
    Hazardous: false,
  });

  const lastDepositRef = useRef({});
  const lidTimersRef = useRef({});

  const triggerLid = useCallback((binType) => {
    if (!binType) return;
    if (lidTimersRef.current[binType]) {
      clearTimeout(lidTimersRef.current[binType]);
    }
    setLidOpenByType((prev) => ({ ...prev, [binType]: true }));
    lidTimersRef.current[binType] = setTimeout(() => {
      setLidOpenByType((prev) => ({ ...prev, [binType]: false }));
      delete lidTimersRef.current[binType];
    }, LID_ANIM_MS);
  }, []);

  const loadBins = useCallback(async () => {
    try {
      const res = await fetch(`${BINS_URL}`);
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        const base = getApiErrorMessage(data, res.status);
        if (res.status === 404) {
          throw new Error(
            `${base} Start the Node history service on port 3001 (e.g. cd server && npm run dev:memory). ` +
              "If you run `npm run preview`, the preview server now proxies /bins like dev. " +
              "If you set VITE_BINS_URL, use the full bins path (e.g. http://127.0.0.1:3001/bins) or just the origin.",
          );
        }
        throw new Error(base);
      }
      setBins(data.bins || []);
      setAlerts(data.alerts || []);
      if (data.thresholdPercent != null) setThresholdPercent(data.thresholdPercent);

      for (const b of data.bins || []) {
        const prev = lastDepositRef.current[b.binType];
        const cur = b.lastDepositAt;
        if (cur && cur !== prev) {
          triggerLid(b.binType);
        }
        lastDepositRef.current[b.binType] = cur || prev;
      }
      setError(null);
    } catch (err) {
      setError(err.message || "Could not load smart bins.");
    } finally {
      setLoading(false);
    }
  }, [triggerLid]);

  const loadHistory = useCallback(async () => {
    try {
      const res = await fetch(`${BINS_URL}/history?limit=500`);
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(getApiErrorMessage(data, res.status));
      }
      setChartRows(snapshotsToChartRows(data.items || []));
    } catch {
      /* non-fatal */
    }
  }, []);

  useEffect(() => {
    if (classProfile !== "municipal") {
      setLoading(false);
      return undefined;
    }
    setLoading(true);
    loadBins();
    loadHistory();
    const t = setInterval(loadBins, POLL_MS);
    return () => clearInterval(t);
  }, [loadBins, loadHistory, classProfile]);

  useEffect(() => {
    const onDeposit = (e) => {
      const binType = e.detail?.binType;
      triggerLid(binType);
      loadBins();
      loadHistory();
    };
    window.addEventListener(SMARTBIN_DEPOSIT_EVENT, onDeposit);
    return () => window.removeEventListener(SMARTBIN_DEPOSIT_EVENT, onDeposit);
  }, [triggerLid, loadBins, loadHistory]);

  const handleReset = async () => {
    if (
      !window.confirm(
        "Reset all virtual bins to empty and clear fill history? This cannot be undone.",
      )
    ) {
      return;
    }
    setResetting(true);
    try {
      const res = await fetch(`${BINS_URL}/reset`, { method: "POST" });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(getApiErrorMessage(body, res.status));
      }
      lastDepositRef.current = {};
      await loadBins();
      await loadHistory();
    } catch (err) {
      setError(err.message || "Reset failed.");
    } finally {
      setResetting(false);
    }
  };

  const orderedBins = ["Organic", "Recyclable", "Hazardous"].map(
    (t) => bins.find((b) => b.binType === t) || { binType: t, fillPercent: 0 },
  );

  const switchProfile = (next) => {
    if (next === classProfile) return;
    setClassProfile(next);
    setError(null);
  };

  return (
    <>
      <header className="page-header smart-bins-header">
        <div>
          <h1>Smart bin IoT lab</h1>
          <p className="page-subtitle">
            {classProfile === "municipal" ? (
              <>
                Simulated intelligent bins with ultrasonic fill sensing. Each{" "}
                <strong>municipal</strong> classification on the Classify page
                routes waste into the matching virtual Green / Blue / Red bin.
                Bins trigger a <strong>Bin full</strong> alert at{" "}
                {thresholdPercent}% capacity.
              </>
            ) : (
              <>
                Underwater debris mode uses the marine-litter classifier only —
                it does <strong>not</strong> deposit into municipal smart bins.
                Review those runs under Prediction history (underwater tab).
              </>
            )}
          </p>
          <div
            className="profile-tabs profile-tabs--page"
            role="tablist"
            aria-label="Smart bins profile"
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
        {classProfile === "municipal" && (
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={handleReset}
            disabled={resetting || loading}
          >
            {resetting ? "Resetting…" : "Reset simulation"}
          </button>
        )}
      </header>

      {classProfile === "municipal" && error && (
        <div className="error">⚠️ {error}</div>
      )}

      {classProfile === "municipal" && alerts.length > 0 && (
        <div className="smart-bins-alert-banner" role="alert">
          <strong>Collection needed:</strong>{" "}
          {alerts.map((a) => a.binType).join(", ")} bin(s) are at or above{" "}
          {thresholdPercent}%.
        </div>
      )}

      {classProfile === "municipal" && (
        <>
          {loading && !bins.length ? (
            <div className="card muted-card">Loading bin telemetry…</div>
          ) : (
            <section className="smart-bins-grid">
              {orderedBins.map((b) => (
                <div key={b.binType} className="card smart-bin-card">
                  <SmartBinStation
                    bin={b}
                    lidOpen={!!lidOpenByType[b.binType]}
                  />
                </div>
              ))}
            </section>
          )}

          <section className="card smart-bins-chart-card">
            <h2 className="smart-bins-chart-title">Fill level history</h2>
            <p className="smart-bins-chart-hint">
              Cumulative snapshots after each routed deposit (carry-forward lines
              per bin).
            </p>
            {chartRows.length === 0 ? (
              <p className="muted-p">
                No deposits yet — classify an image (municipal mode) to build
                history.
              </p>
            ) : (
              <div className="smart-bins-chart-wrap">
                <ResponsiveContainer
                  width="100%"
                  height={320}
                >
                  <LineChart
                    data={chartRows}
                    margin={{ top: 8, right: 16, left: 0, bottom: 0 }}
                  >
                    <CartesianGrid
                      stroke="rgba(148,163,184,0.2)"
                      strokeDasharray="3 3"
                    />
                    <XAxis
                      dataKey="tick"
                      tick={{ fill: "#94a3b8", fontSize: 11 }}
                    />
                    <YAxis
                      domain={[0, 100]}
                      tick={{ fill: "#94a3b8", fontSize: 11 }}
                      label={{
                        value: "% full",
                        angle: -90,
                        position: "insideLeft",
                        fill: "#94a3b8",
                        fontSize: 11,
                      }}
                    />
                    <Tooltip
                      contentStyle={{
                        background: "#1e293b",
                        border: "1px solid rgba(148,163,184,0.3)",
                        borderRadius: 8,
                      }}
                      labelStyle={{ color: "#e2e8f0" }}
                    />
                    <Legend />
                    <ReferenceLine
                      y={thresholdPercent}
                      stroke="rgba(248, 113, 113, 0.85)"
                      strokeDasharray="5 5"
                      label={{
                        value: `Full ≥${thresholdPercent}%`,
                        fill: "#f87171",
                        fontSize: 11,
                        position: "insideTopRight",
                      }}
                    />
                    <Line
                      type="stepAfter"
                      dataKey="Organic"
                      stroke={BIN_META.Organic.color}
                      strokeWidth={2}
                      dot={false}
                      name="Organic"
                    />
                    <Line
                      type="stepAfter"
                      dataKey="Recyclable"
                      stroke={BIN_META.Recyclable.color}
                      strokeWidth={2}
                      dot={false}
                      name="Recyclable"
                    />
                    <Line
                      type="stepAfter"
                      dataKey="Hazardous"
                      stroke={BIN_META.Hazardous.color}
                      strokeWidth={2}
                      dot={false}
                      name="Hazardous"
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            )}
          </section>
        </>
      )}

      {classProfile === "underwater" && (
        <section className="card smart-bins-underwater-note">
          <h2 className="smart-bins-chart-title">Municipal bin simulation</h2>
          <p className="page-subtitle" style={{ maxWidth: "52ch" }}>
            Smart-bin fill levels and the chart only reflect deposits from{" "}
            <strong>Municipal bins</strong> mode on the Classify page. Switch
            back to the municipal tab above to run the IoT lab, or open
            underwater predictions in history.
          </p>
          <div style={{ marginTop: 16 }}>
            <Link
              to="/history?profile=underwater"
              className="btn btn-secondary"
            >
              Open underwater prediction history →
            </Link>
          </div>
        </section>
      )}
    </>
  );
}
