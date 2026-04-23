# History Service (Node.js + Express + MongoDB)

Stores every prediction made by the waste classifier so the React app can show a history panel.

## Schema (`Prediction`)

| Field           | Type                                   | Notes                                 |
| --------------- | -------------------------------------- | ------------------------------------- |
| `imageUrl`      | string                                 | Served at `/images/<uuid>.jpg`        |
| `originalName`  | string                                 | Original client-side filename         |
| `label`         | `"Organic"` \| `"Recyclable"`          | Predicted class                       |
| `confidence`    | number (0–1)                           | Top-class probability                 |
| `probabilities` | `{ Organic: number, Recyclable: number }` | Full softmax output                |
| `inferenceMs`   | number                                 | Latency reported by the ML API        |
| `source`        | `"upload"` \| `"camera"` \| `"unknown"` | Where the image came from             |
| `createdAt`     | Date                                   | Indexed, used for sort order          |

## Endpoints

| Method  | Path                   | Purpose                                     |
| ------- | ---------------------- | ------------------------------------------- |
| GET     | `/healthz`             | Liveness + DB status                        |
| POST    | `/history`             | `multipart/form-data` — save image + result |
| GET     | `/history`             | `?limit=20&skip=0&label=Recyclable`         |
| GET     | `/history/stats`       | Counts + avg confidence per class           |
| DELETE  | `/history/:id`         | Remove a single entry + its image file      |
| DELETE  | `/history`             | Clear everything (dev helper)               |
| GET     | `/images/<filename>`   | Serves stored images (static)               |

## Run it

```bash
cd server
npm install
```

### Option A — zero setup (recommended for development)

Boots an embedded MongoDB inside the Node process. No Docker, no install.
The first run downloads MongoDB binaries to a local cache (~200 MB) — subsequent runs are instant.

```bash
npm run dev:memory
```

**Note:** data only lives for the life of the process. Restart the server → empty history.

### Option B — real MongoDB (persistent)

```bash
# Docker:   docker run -d --name waste-mongo -p 27017:27017 mongo:7
# Windows:  https://www.mongodb.com/try/download/community
# Atlas:    copy the connection string into .env as MONGO_URI

cp .env.example .env
npm run dev              # or:  npm start
```

The server listens on `http://localhost:3001`. The Vite dev server proxies `/history` and `/images` here, so the React app can just call `fetch("/history")` as if it were a single origin.
