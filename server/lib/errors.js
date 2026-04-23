/**
 * Typed HTTP errors for consistent JSON: { error: { code, message } }.
 */
export class HttpError extends Error {
  /**
   * @param {number} status - HTTP status
   * @param {string} message
   * @param {string} [code]
   */
  constructor(status, message, code = "error") {
    super(message);
    this.name = "HttpError";
    this.status = status;
    this.code = code;
  }
}
