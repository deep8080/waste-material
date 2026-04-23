// Cross-platform launcher: boots server.js with an embedded MongoDB.
// Avoids needing `cross-env` just for this one-line env setting.
process.env.MONGO_URI = "memory";
await import("../server.js");
