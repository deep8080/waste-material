# Waste Classifier — Web Frontend

A React + Vite single-page app that lets users upload an image and displays the model's prediction (Organic vs. Recyclable) from the FastAPI backend.

## Quick Start

### 1. Start the backend (in a separate terminal)

```bash
# From project root
pip install -r api/requirements.txt
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

API will be live at `http://localhost:8000` (docs at `http://localhost:8000/docs`).

### 2. Start the frontend

```bash
cd web
npm install
npm run dev
```

App opens at `http://localhost:5173`. Vite proxies `/api/*` → `http://127.0.0.1:8000/*`.

## Environment Variables

Optional: to point at a deployed API, create `web/.env`:

```
VITE_API_URL=https://my-deployed-api.example.com
```

## Build for Production

```bash
npm run build         # outputs to dist/
npm run preview       # serves the built bundle locally
```

## Features

- Drag-and-drop OR click-to-browse image upload
- Client-side validation (type + 10 MB size limit)
- In-browser preview
- Live classification via `POST /predict`
- Animated confidence bars per class
- Inference-time display
- Responsive, dark glassmorphism UI (no CSS framework needed)
