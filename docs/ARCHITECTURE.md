# Waste Material — System architecture

This document describes the refactored layout after adding smart bins, contamination QC, and the Flutter client. It is the companion to the mermaid overview in the root [README](../README.md).

## 1. Runtime components

| Component | Tech | Port | Role |
|-----------|------|------|------|
| **ML API** | FastAPI, TensorFlow | 8000 | Whole-image MobileNetV2, contamination layer |
| **Data API** | Express, Mongoose | 3001 | Prediction history, uploads, impact aggregation, IoT bin simulation |
| **Web UI** | React, Vite | 5173 | Classifier, history, map, impact, smart-bin dashboard |
| **Mobile** | Flutter, TFLite | — | On-device classifier (optional; see `mobile/waste_classifier`) |

Vite proxies `/api` → ML API and `/history`, `/bins`, `/impact`, `/images` → Node.

## 2. Python API layout (`api/`)

- **`main.py`** — Application factory (`create_app()`), CORS, global exception handlers, route registration. Importing `app` calls `model_registry.init_models()` once.
- **`config.py`** — `IMG_SIZE`, upload limits, `ALLOWED_CONTENT_TYPES`, `API_VERSION`, `CORS_ORIGINS` (comma-separated; default `*`).
- **`schemas.py`** — Pydantic models shared by OpenAPI and responses.
- **`errors.py`** — `WasteApiError` → JSON `{ "error": { "code", "message", "detail?" } }`.
- **`services/model_registry.py`** — Loads Keras classifier.
- **`services/uploads.py`** — Async upload validation (type, size, non-empty).
- **`services/mobilenet_pipeline.py`** — `prepare_image_batch`, `prob_dict_from_preds`, `run_mobilenet`, `bin_info`, `mobilenet_to_prediction_response` (`/predict`).

### Error contract (production)

Clients should read errors in this order:

1. `error.message` (new structured shape)
2. `detail` (FastAPI/legacy validation)

HTTP status codes: `400` invalid image, `413` payload too large, `415` unsupported media type, `422` validation, `503` model unavailable, `500` model mismatch.

### Environment

| Variable | Purpose |
|----------|---------|
| `CORS_ORIGINS` | e.g. `https://app.example.com` (comma-separated). Use real origins in production; `allow_credentials` is disabled when `*` is used. |
| `CONTAMINATION_THRESHOLD` | Passed through to `src/contamination.py` |

## 3. Node service (`server/`)

- **`middleware/errorHandler.js`** — Normalises Multer, Mongoose cast errors, and `HttpError` into `{ error: { code, message } }`.
- **`lib/errors.js`** — `HttpError` for route handlers.
- **`lib/predictionPayload.js`** — Single place to map multipart fields → Mongoose document (reduces duplication in `routes/history.js`).
- **`routes/`** — `history`, `bins`, `impact`.

## 4. Frontend (`web/`)

- **`lib/apiClient.js`** — `getApiErrorMessage`, `postFormData`, `postJson` for consistent ML/Data API error parsing.
- **`components/ErrorBoundary.jsx`** — Catches render errors in lazy-loaded routes.
- **`App.jsx`** — `React.lazy` + `Suspense` for all pages except the shell (smaller initial bundle, faster first paint).

## 5. Canonical data

- **Classes / colours** — `src/classes.py` is the source of truth; FastAPI `/classes` and `web/src/lib/classes.js` should stay aligned.
- **Contamination** — Secondary scorer in `src/contamination.py`; does not replace the 3-way softmax label.

## 6. Security & operations (checklist)

- Restrict `CORS_ORIGINS` and use HTTPS in production.
- Do not expose MongoDB without authentication on a public network.
- Cap upload size (already 10 MB) and consider rate limiting on `/predict`.
- TensorFlow `safe_mode=False` is only for **your** trained `.keras` artefacts.

## 7. Troubleshooting

### MobileNet classifier will not load (`/predict` 503 or import errors)

Existing `models/*.keras` graphs target **TensorFlow 2.16** and **Python 3.10–3.11**; `Lambda` preprocessing is not portable across arbitrary Python versions. Use **`environment-classifier-tf216.yml`** or follow **[CLASSIFIER_RUNTIME.md](CLASSIFIER_RUNTIME.md)**.

### Smart bins page shows “Request failed (404)”

1. **Run the Node service** on port **3001** (`cd server && npm run dev:memory` or `npm run dev`). The `/bins` routes live there, not on Vite or FastAPI.
2. **`vite preview`**: The Vite config mirrors dev **proxy** rules under `preview`, so `/bins` is forwarded to `localhost:3001`. Without the Node process, you still get a bad gateway or connection error.
3. **`VITE_BINS_URL`**: If set to a bare origin (`http://127.0.0.1:3001`), the app appends **`/bins`**. Prefer `http://127.0.0.1:3001/bins` or omit the variable and use the default **`/bins`** with the proxy.

## 8. Extension points

- Replace heuristic contamination with a trained binary head or second model; plug in inside `mobilenet_pipeline.contamination_info`.
- Add Redis caching for `/impact` if history grows large.
- Split `api/routers/*.py` if the route file grows further (current size is manageable).
