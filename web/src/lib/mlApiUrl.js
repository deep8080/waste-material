/**
 * Base URL for the FastAPI ML service (`POST /predict`; underwater uses the same route with
 * `?profile=underwater` / form `profile`, with fallbacks to `POST /underwater` and `POST /api/underwater`).
 *
 * - Default **`/api`** — Vite dev/preview proxy strips this prefix and forwards to :8000,
 *   so the backend receives `/predict`.
 * - **`VITE_API_URL=http://127.0.0.1:8000`** — browser talks to FastAPI directly; paths must be
 *   **root-relative on that host** (`/predict`), not `/api/predict`.
 *
 * If someone sets `VITE_API_URL=http://127.0.0.1:8000/api`, requests become `.../api/predict`,
 * which FastAPI does not define → **404 Not Found**. We normalize that case.
 */
export const ML_API_URL = (() => {
  const raw = import.meta.env.VITE_API_URL?.trim();
  if (!raw) return "/api";
  if (!/^https?:\/\//i.test(raw)) {
    const s = raw.replace(/\/+$/, "");
    return s || "/api";
  }
  try {
    const u = new URL(raw);
    const path = (u.pathname || "/").replace(/\/+$/, "") || "/";
    if (path === "/api") {
      return u.origin;
    }
    return raw.replace(/\/+$/, "");
  } catch {
    return "/api";
  }
})();
