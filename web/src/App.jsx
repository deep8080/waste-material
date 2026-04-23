import { lazy, Suspense } from "react";
import { NavLink, Route, Routes } from "react-router-dom";
import { ErrorBoundary } from "./components/ErrorBoundary.jsx";
import PageLoading from "./components/PageLoading.jsx";

const ClassifierPage = lazy(() => import("./pages/ClassifierPage.jsx"));
const HistoryPage = lazy(() => import("./pages/HistoryPage.jsx"));
const SmartBinsPage = lazy(() => import("./pages/SmartBinsPage.jsx"));
const MapPage = lazy(() => import("./pages/MapPage.jsx"));
const ImpactPage = lazy(() => import("./pages/ImpactPage.jsx"));

export default function App() {
  return (
    <ErrorBoundary>
      <div className="app">
        <nav className="navbar">
          <div className="navbar-brand">
            <span className="navbar-logo" aria-hidden="true">♻️</span>
            <span className="navbar-title">Waste Classifier</span>
          </div>
          <div className="navbar-links">
            <NavLink
              to="/"
              end
              className={({ isActive }) =>
                `navlink ${isActive ? "navlink-active" : ""}`
              }
            >
              Classify
            </NavLink>
            <NavLink
              to="/history"
              className={({ isActive }) =>
                `navlink ${isActive ? "navlink-active" : ""}`
              }
            >
              History
            </NavLink>
            <NavLink
              to="/bins"
              className={({ isActive }) =>
                `navlink ${isActive ? "navlink-active" : ""}`
              }
            >
              Smart bins
            </NavLink>
            <NavLink
              to="/map"
              className={({ isActive }) =>
                `navlink ${isActive ? "navlink-active" : ""}`
              }
            >
              Map
            </NavLink>
            <NavLink
              to="/impact"
              className={({ isActive }) =>
                `navlink ${isActive ? "navlink-active" : ""}`
              }
            >
              Impact
            </NavLink>
          </div>
        </nav>

        <Suspense fallback={<PageLoading />}>
          <Routes>
            <Route path="/" element={<ClassifierPage />} />
            <Route path="/history" element={<HistoryPage />} />
            <Route path="/bins" element={<SmartBinsPage />} />
            <Route path="/map" element={<MapPage />} />
            <Route path="/impact" element={<ImpactPage />} />
            <Route
              path="*"
              element={
                <div className="empty-state">
                  <div className="empty-icon">🚧</div>
                  <h2>Page not found</h2>
                  <p>
                    The route you followed doesn&rsquo;t exist. Try{" "}
                    <NavLink to="/">the classifier</NavLink> instead.
                  </p>
                </div>
              }
            />
          </Routes>
        </Suspense>

        <footer className="footer">
          <span>
            MobileNetV2 · TensorFlow · FastAPI · Node.js · MongoDB · React ·
            OpenStreetMap &nbsp;|&nbsp; Aligned with UN SDGs 14, 11 &amp; 12
          </span>
        </footer>
      </div>
    </ErrorBoundary>
  );
}
