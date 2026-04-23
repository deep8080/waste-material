import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

/**
 * Proxies for dev + preview so /api, /history, /bins, etc. reach backend services.
 * Without this, `vite preview` returns 404 for API routes (only `vite dev` had proxy before).
 */
const backendProxy = {
  "/api": {
    // Match `uvicorn --host 127.0.0.1 --port 8000` (localhost can resolve to ::1 on Windows).
    target: "http://127.0.0.1:8000",
    changeOrigin: true,
    rewrite: (path) => path.replace(/^\/api/, ""),
  },
  // Use 127.0.0.1 (not localhost) so Windows does not prefer ::1 while Node listens on IPv4.
  "/history": {
    target: "http://127.0.0.1:3001",
    changeOrigin: true,
  },
  "/impact": {
    target: "http://127.0.0.1:3001",
    changeOrigin: true,
  },
  "/bins": {
    target: "http://127.0.0.1:3001",
    changeOrigin: true,
  },
  "/images": {
    target: "http://127.0.0.1:3001",
    changeOrigin: true,
  },
};

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: backendProxy,
  },
  preview: {
    port: 4173,
    proxy: backendProxy,
  },
});
