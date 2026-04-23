/**
 * Central Express error handler — stable JSON for clients and logs.
 *
 * @param {Error & { status?: number; statusCode?: number; code?: string }} err
 */
export function errorHandler(err, _req, res, _next) {
  let status = err.status ?? err.statusCode ?? 500;
  let code = err.code;
  let message = err.message || "Server error";

  if (err.name === "MulterError") {
    if (err.code === "LIMIT_FILE_SIZE") {
      status = 413;
      code = "payload_too_large";
      message = "File too large";
    } else {
      status = 400;
      code = err.code || "upload_error";
    }
  }

  if (err.name === "CastError" && err.path === "_id") {
    status = 400;
    code = "invalid_id";
    message = "Invalid document id";
  }

  if (err.name === "ValidationError" && err.errors) {
    status = 400;
    code = "validation_error";
    message = Object.values(err.errors)
      .map((e) => e.message)
      .join(" ");
  }

  if (!code) {
    code = status >= 500 ? "internal_error" : "request_error";
  }

  if (status >= 500) {
    console.error("[error]", err);
  } else {
    console.warn("[client error]", status, message);
  }

  res.status(status).json({
    error: {
      code,
      message,
    },
  });
}
