import "dotenv/config";
import path from "node:path";
import { fileURLToPath } from "node:url";
import fs from "node:fs";
import cors from "cors";
import express from "express";
import mongoose from "mongoose";
import { errorHandler } from "./middleware/errorHandler.js";
import binsRoutes from "./routes/bins.js";
import historyRoutes from "./routes/history.js";
import impactRoutes from "./routes/impact.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3001;
const MONGO_URI =
  process.env.MONGO_URI || "mongodb://127.0.0.1:27017/waste-classifier";

const UPLOAD_DIR = path.join(__dirname, "uploads");
if (!fs.existsSync(UPLOAD_DIR)) fs.mkdirSync(UPLOAD_DIR, { recursive: true });

const app = express();
app.use(cors());
app.use(express.json({ limit: "2mb" }));

app.use(
  "/images",
  express.static(UPLOAD_DIR, {
    maxAge: "7d",
    fallthrough: false,
  }),
);

app.get("/healthz", (_req, res) => {
  const states = ["disconnected", "connected", "connecting", "disconnecting"];
  res.json({
    ok: true,
    db: states[mongoose.connection.readyState] || "unknown",
  });
});

app.use("/history", historyRoutes);
app.use("/bins", binsRoutes);
app.use("/impact", impactRoutes);

app.use(errorHandler);

async function resolveMongoUri() {
  // Opt-in embedded MongoDB for zero-setup development.
  // Triggered by MONGO_URI=memory or USE_MEMORY_MONGO=1.
  const wantsMemory =
    MONGO_URI === "memory" || process.env.USE_MEMORY_MONGO === "1";
  if (!wantsMemory) return MONGO_URI;

  const { MongoMemoryServer } = await import("mongodb-memory-server");
  console.log("[db] starting embedded MongoDB (first run downloads binaries)...");
  const mem = await MongoMemoryServer.create({
    instance: { dbName: "waste-classifier" },
  });
  const uri = mem.getUri();
  console.log(`[db] embedded MongoDB ready at ${uri}`);
  // Clean up on exit
  const stop = async () => {
    try { await mongoose.disconnect(); } catch {}
    try { await mem.stop(); } catch {}
    process.exit(0);
  };
  process.on("SIGINT", stop);
  process.on("SIGTERM", stop);
  return uri;
}

async function start() {
  const uri = await resolveMongoUri();
  await mongoose.connect(uri);
  console.log(`[db] connected`);
  app.listen(PORT, () => {
    console.log(`[server] history API listening on http://localhost:${PORT}`);
  });
}

start().catch((err) => {
  console.error("[fatal]", err.message);
  if (/ECONNREFUSED|MongoServerSelectionError|querySrv|getaddrinfo/i.test(String(err.message))) {
    console.error(
      "[fatal] Cannot reach MongoDB. For dev without installing MongoDB: cd server && npm run dev:memory (or USE_MEMORY_MONGO=1 in server/.env). See server/.env.example.",
    );
  }
  process.exit(1);
});
