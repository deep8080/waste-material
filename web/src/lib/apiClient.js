/**
 * Parse FastAPI / Node error bodies: { error: { message } } or { detail } (legacy).
 * @param {unknown} body
 * @param {number} [status]
 */
export function getApiErrorMessage(body, status) {
  if (body == null || typeof body !== "object") {
    return status ? `Request failed (${status})` : "Request failed";
  }
  const o = /** @type {Record<string, unknown>} */ (body);
  const err = o.error;
  if (err && typeof err === "object" && "message" in err) {
    const m = /** @type {{ message?: string }} */ (err).message;
    if (typeof m === "string" && m) return m;
  }
  if (typeof o.detail === "string") return o.detail;
  if (Array.isArray(o.detail)) {
    return o.detail.map((d) => (typeof d === "object" && d && "msg" in d ? d.msg : String(d))).join(" ");
  }
  if (typeof o.error === "string") return o.error;
  return status ? `Request failed (${status})` : "Request failed";
}

/**
 * POST multipart FormData; throws Error with parsed message on failure.
 * Do not set `Content-Type` in `init.headers` — the browser must add the boundary.
 * @param {string} url
 * @param {FormData} formData
 * @param {RequestInit & { headers?: Record<string, string> }} [init]
 */
export async function postFormData(url, formData, init = {}) {
  const { headers: extraHeaders, ...rest } = init;
  const res = await fetch(url, {
    method: "POST",
    body: formData,
    ...rest,
    ...(extraHeaders ? { headers: extraHeaders } : {}),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(getApiErrorMessage(data, res.status));
  }
  return data;
}

/**
 * POST JSON body.
 * @param {string} url
 * @param {unknown} json
 */
export async function postJson(url, json) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(json),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(getApiErrorMessage(data, res.status));
  }
  return data;
}
