import { useCallback, useEffect, useMemo, useState } from "react";
import { MapContainer, Marker, Popup, TileLayer, useMap } from "react-leaflet";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import {
  BIN_TYPES,
  formatDistance,
  generateDummyBins,
} from "../data/dummyBins.js";

// Default centre if geolocation is denied or unavailable.
// Pari Chowk, Greater Noida, Uttar Pradesh, India - a well-known central
// landmark that anchors the demo data for Indian users out of the box.
const GREATER_NOIDA = { lat: 28.4744, lng: 77.5040 };
const FALLBACK_CENTER = GREATER_NOIDA;

// Free dark tile provider: CARTO Dark Matter. No API key needed.
// Attribution is required by their ToS — rendered at the map's bottom-right.
const TILE_URL =
  "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png";
const TILE_ATTRIBUTION =
  '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>';

// -- Custom marker icons ------------------------------------------------------

const userIcon = L.divIcon({
  className: "leaflet-div-transparent",
  html: `
    <div class="user-marker">
      <div class="user-marker-dot"></div>
      <div class="user-marker-pulse"></div>
    </div>`,
  iconSize: [22, 22],
  iconAnchor: [11, 11],
});

function makeBinIcon(bin) {
  return L.divIcon({
    className: "leaflet-div-transparent",
    html: `<div class="bin-pin" style="--pin-color:${bin.color}">${bin.emoji}</div>`,
    iconSize: [32, 32],
    iconAnchor: [16, 16],
    popupAnchor: [0, -18],
  });
}

// -- Hooks --------------------------------------------------------------------

function useUserLocation() {
  const [location, setLocation] = useState(null);
  const [accuracy, setAccuracy] = useState(null);
  const [status, setStatus] = useState("idle"); // idle | loading | ok | denied | unsupported | fallback
  const [error, setError] = useState(null);

  const request = useCallback(() => {
    if (!("geolocation" in navigator)) {
      setStatus("unsupported");
      setLocation(FALLBACK_CENTER);
      return;
    }
    setStatus("loading");
    setError(null);
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        setLocation({ lat: pos.coords.latitude, lng: pos.coords.longitude });
        setAccuracy(pos.coords.accuracy);
        setStatus("ok");
      },
      (err) => {
        setError(err.message);
        setStatus(err.code === err.PERMISSION_DENIED ? "denied" : "fallback");
        setLocation(FALLBACK_CENTER);
      },
      { enableHighAccuracy: true, timeout: 10000, maximumAge: 60000 },
    );
  }, []);

  useEffect(() => {
    request();
  }, [request]);

  return { location, accuracy, status, error, request };
}

// -- Components ---------------------------------------------------------------

function LegendChips({ visible, onToggle }) {
  return (
    <div className="map-legend">
      {BIN_TYPES.map((t) => {
        const on = visible.has(t.type);
        return (
          <button
            key={t.type}
            className={`legend-chip ${on ? "" : "legend-chip-off"}`}
            onClick={() => onToggle(t.type)}
            style={{ "--chip-color": t.color }}
          >
            <span className="legend-dot" style={{ background: t.color }} />
            {t.emoji} {t.type}
          </button>
        );
      })}
    </div>
  );
}

/**
 * Injects custom buttons into the live Leaflet map via L.Control. Mirrors the
 * Google Maps pattern of pushing a DOM node into the map's control layer —
 * only with Leaflet's API (`L.Control.extend({ onAdd })`) instead.
 */
function MapControls({ center, bins }) {
  const map = useMap();

  useEffect(() => {
    if (!map) return;

    const Control = L.Control.extend({
      onAdd() {
        const bar = L.DomUtil.create("div", "map-control-bar leaflet-bar");
        // Prevent map drag/zoom when interacting with the button bar.
        L.DomEvent.disableClickPropagation(bar);
        L.DomEvent.disableScrollPropagation(bar);

        const makeButton = (label, title, onClick) => {
          const btn = L.DomUtil.create("button", "map-control-btn", bar);
          btn.type = "button";
          btn.title = title;
          btn.textContent = label;
          L.DomEvent.on(btn, "click", onClick);
          return btn;
        };

        makeButton("📍 My location", "Recenter on your location", () => {
          map.flyTo([center.lat, center.lng], 15, { duration: 0.8 });
        });

        makeButton("📐 Fit all bins", "Zoom to show every bin", () => {
          if (bins.length === 0) return;
          const bounds = L.latLngBounds([
            [center.lat, center.lng],
            ...bins.map((b) => [b.position.lat, b.position.lng]),
          ]);
          map.flyToBounds(bounds, { padding: [40, 40], duration: 0.8 });
        });

        makeButton("🇮🇳 Greater Noida", "Jump to Greater Noida, India", () => {
          map.flyTo([GREATER_NOIDA.lat, GREATER_NOIDA.lng], 14, {
            duration: 1.0,
          });
        });

        return bar;
      },
    });

    const control = new Control({ position: "topright" });
    control.addTo(map);

    return () => {
      control.remove();
    };
  }, [map, center, bins]);

  return null;
}

/**
 * React-Leaflet caches the map instance once mounted; when the user triggers a
 * new geolocation fix we want the map to smoothly recenter without remounting.
 */
function RecenterOnChange({ center }) {
  const map = useMap();
  useEffect(() => {
    map.flyTo([center.lat, center.lng], map.getZoom(), { duration: 0.6 });
  }, [map, center.lat, center.lng]);
  return null;
}

// -- Page ---------------------------------------------------------------------

export default function MapPage() {
  const { location, accuracy, status, error, request } = useUserLocation();

  const bins = useMemo(
    () => (location ? generateDummyBins(location, { count: 14 }) : []),
    [location],
  );

  const [visibleTypes, setVisibleTypes] = useState(
    () => new Set(BIN_TYPES.map((t) => t.type)),
  );
  const toggleType = (type) => {
    setVisibleTypes((prev) => {
      const next = new Set(prev);
      if (next.has(type)) next.delete(type);
      else next.add(type);
      return next;
    });
  };
  const visibleBins = useMemo(
    () => bins.filter((b) => visibleTypes.has(b.type)),
    [bins, visibleTypes],
  );

  return (
    <>
      <header className="page-header">
        <div>
          <h1 className="page-title">Nearby waste bins</h1>
          <p className="page-subtitle">
            Your location is fetched from the browser and we surface the
            closest bins by category. Colour coding follows the 3-bin
            convention used by the classifier:{" "}
            <strong style={{ color: "#22c55e" }}>Green · Organic</strong>,{" "}
            <strong style={{ color: "#3b82f6" }}>Blue · Recyclable</strong>,{" "}
            <strong style={{ color: "#ef4444" }}>Red · Hazardous</strong>.
          </p>
        </div>
        <button
          className="btn btn-secondary"
          onClick={request}
          disabled={status === "loading"}
        >
          {status === "loading" ? "Locating…" : "📍 Update location"}
        </button>
      </header>

      {status === "denied" && (
        <div className="notice notice-warn">
          ⚠️ Location permission denied. Showing the map centred on a default
          city. Click <strong>Update location</strong> after enabling access in
          your browser settings.
        </div>
      )}
      {status === "fallback" && (
        <div className="notice notice-warn">
          ⚠️ Couldn&rsquo;t get a precise fix ({error}). Using default centre.
        </div>
      )}
      {status === "unsupported" && (
        <div className="notice notice-warn">
          Your browser doesn&rsquo;t support geolocation. Using a default
          centre.
        </div>
      )}

      {!location && status === "loading" && (
        <div className="map-frame map-loading">Requesting your location…</div>
      )}

      {location && (
        <>
          <LegendChips visible={visibleTypes} onToggle={toggleType} />
          <div className="map-frame">
            <MapContainer
              center={[location.lat, location.lng]}
              zoom={15}
              scrollWheelZoom
              zoomControl
              style={{ width: "100%", height: "100%" }}
            >
              <TileLayer url={TILE_URL} attribution={TILE_ATTRIBUTION} />
              <RecenterOnChange center={location} />
              <MapControls center={location} bins={bins} />

              <Marker position={[location.lat, location.lng]} icon={userIcon}>
                <Popup>You are here</Popup>
              </Marker>

              {visibleBins.map((bin) => (
                <Marker
                  key={bin.id}
                  position={[bin.position.lat, bin.position.lng]}
                  icon={makeBinIcon(bin)}
                >
                  <Popup>
                    <div className="info-window">
                      <div className="info-header">
                        <span
                          className="bin-emoji"
                          style={{
                            background: `${bin.color}22`,
                            color: bin.color,
                          }}
                        >
                          {bin.emoji}
                        </span>
                        <div>
                          <div className="info-name">{bin.name}</div>
                          <div className="info-type">
                            <span
                              className="bin-color-chip"
                              style={{
                                color: bin.color,
                                borderColor: bin.color,
                                padding: "1px 6px",
                                fontSize: "0.7rem",
                                marginRight: 6,
                              }}
                            >
                              {bin.binColor?.toUpperCase() || "BIN"}
                            </span>
                            {bin.type} bin
                          </div>
                        </div>
                      </div>
                      <div className="info-row">
                        <span>Distance</span>
                        <strong>{formatDistance(bin.distance)}</strong>
                      </div>
                      <div className="info-row">
                        <span>Fill level</span>
                        <strong>{bin.capacityPct}%</strong>
                      </div>
                    </div>
                  </Popup>
                </Marker>
              ))}
            </MapContainer>
          </div>

          {accuracy != null && (
            <div className="map-accuracy">
              Location accuracy ±{Math.round(accuracy)} m
            </div>
          )}

          <section className="bin-list-section">
            <h2 className="section-title">
              {visibleBins.length} of {bins.length} bins within 800 m, nearest
              first
            </h2>
            <ul className="bin-list">
              {visibleBins.map((bin) => (
                <li key={bin.id} className="bin-row">
                  <span
                    className="bin-emoji"
                    style={{ background: `${bin.color}22`, color: bin.color }}
                  >
                    {bin.emoji}
                  </span>
                  <div className="bin-info">
                    <div className="bin-name">{bin.name}</div>
                    <div className="bin-sub">
                      {bin.type} · {formatDistance(bin.distance)} ·{" "}
                      {bin.capacityPct}% full
                    </div>
                  </div>
                </li>
              ))}
            </ul>
          </section>
        </>
      )}
    </>
  );
}
