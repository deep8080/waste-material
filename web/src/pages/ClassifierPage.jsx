import { useState } from "react";
import { Link } from "react-router-dom";
import ImageUploader from "../components/ImageUploader.jsx";
import ResultCard from "../components/ResultCard.jsx";
import WebcamCapture from "../components/WebcamCapture.jsx";
import { CLASSES } from "../lib/classes.js";
import { UNDERWATER_CLASSES } from "../lib/underwaterClasses.js";
import { getApiErrorMessage, postFormData } from "../lib/apiClient.js";
import { ML_API_URL } from "../lib/mlApiUrl.js";
import { readableOnDarkBg } from "../lib/readableColor.js";
import { BINS_URL, SMARTBIN_DEPOSIT_EVENT } from "../lib/smartBins.js";

const API_URL = ML_API_URL;
const HISTORY_URL = import.meta.env.VITE_HISTORY_URL || "/history";

function isNotFoundError(message) {
  if (!message || typeof message !== "string") return false;
  const m = message.toLowerCase();
  return m.includes("not found") || /\b404\b/.test(m);
}

/**
 * Underwater inference: same entry as municipal (`POST /predict`) plus profile hints,
 * then fallbacks for stacks that only expose dedicated marine routes.
 */
async function postUnderwaterPrediction(apiUrl, file) {
  const predictWithProfile = () => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("profile", "underwater");
    return postFormData(`${apiUrl}/predict?profile=underwater`, fd, {
      headers: { "X-Waste-Profile": "underwater" },
    });
  };

  try {
    return await predictWithProfile();
  } catch (e) {
    if (!isNotFoundError(e.message)) throw e;
  }

  for (const path of [
    "/underwater",
    "/api/underwater",
    "/predict/underwater",
  ]) {
    try {
      const fd = new FormData();
      fd.append("file", file);
      return await postFormData(`${apiUrl}${path}`, fd);
    } catch (e) {
      if (!isNotFoundError(e.message)) throw e;
    }
  }

  return predictWithProfile();
}

export default function ClassifierPage() {
  const [classProfile, setClassProfile] = useState("municipal"); // "municipal" | "underwater"
  const [mode, setMode] = useState("upload"); // "upload" | "camera"
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleFileSelected = (selectedFile) => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(selectedFile);
    setPreviewUrl(selectedFile ? URL.createObjectURL(selectedFile) : null);
    setResult(null);
    setError(null);
  };

  /** @returns {Promise<string|null>} new Mongo document id, or null */
  const saveToHistory = async (predictedFile, prediction) => {
    try {
      const form = new FormData();
      form.append("file", predictedFile);
      form.append("label", prediction.label);
      form.append("confidence", String(prediction.confidence));
      form.append("source", mode);
      if (prediction.probabilities) {
        form.append("probabilities", JSON.stringify(prediction.probabilities));
      }
      if (prediction.inference_ms != null) {
        form.append("inferenceMs", String(prediction.inference_ms));
      }
      if (predictedFile.name) form.append("originalName", predictedFile.name);
      if (prediction.bin?.color) form.append("binColor", prediction.bin.color);
      if (prediction.classifier_profile) {
        form.append("classifierProfile", prediction.classifier_profile);
      }
      const c = prediction.contamination;
      if (c) {
        if (c.contamination_score != null) {
          form.append("contaminationScore", String(c.contamination_score));
        }
        if (c.contamination_threshold != null) {
          form.append("contaminationThreshold", String(c.contamination_threshold));
        }
        if (c.contaminated != null) {
          form.append("contaminated", String(c.contaminated));
        }
        if (c.reject_special_handling != null) {
          form.append("rejectSpecialHandling", String(c.reject_special_handling));
        }
        if (c.routing_note) form.append("routingNote", c.routing_note);
      }

      const res = await fetch(HISTORY_URL, { method: "POST", body: form });
      const doc = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(getApiErrorMessage(doc, res.status));
      }
      return doc.id ?? null;
    } catch (err) {
      console.warn("[history] could not save:", err);
      return null;
    }
  };

  /** Route classified waste into the virtual smart bin (MongoDB + ultrasonic sim). */
  const depositToSmartBin = async (label, predictionId) => {
    try {
      const res = await fetch(`${BINS_URL}/deposit`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          label,
          ...(predictionId ? { predictionId } : {}),
        }),
      });
      if (!res.ok) {
        const j = await res.json().catch(() => ({}));
        throw new Error(getApiErrorMessage(j, res.status));
      }
      window.dispatchEvent(
        new CustomEvent(SMARTBIN_DEPOSIT_EVENT, { detail: { binType: label } }),
      );
    } catch (err) {
      console.warn("[bins] deposit skipped:", err);
    }
  };

  const handlePredict = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);

    const form = new FormData();
    form.append("file", file);

    try {
      let prediction;
      if (classProfile === "underwater") {
        prediction = await postUnderwaterPrediction(API_URL, file);
      } else {
        prediction = await postFormData(`${API_URL}/predict`, form);
      }
      setResult(prediction);
      const hid = await saveToHistory(file, prediction);
      if (
        classProfile === "municipal" &&
        !prediction.contamination?.reject_special_handling
      ) {
        await depositToSmartBin(prediction.label, hid ?? undefined);
      }
    } catch (err) {
      setError(err.message || "Prediction failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError(null);
  };

  const switchMode = (newMode) => {
    if (newMode === mode) return;
    handleReset();
    setMode(newMode);
  };

  const switchProfile = (next) => {
    if (next === classProfile) return;
    handleReset();
    setClassProfile(next);
  };

  const legendClasses =
    classProfile === "underwater" ? UNDERWATER_CLASSES : CLASSES;

  return (
    <>
      <header className="hero">
        <div className="logo" aria-hidden="true">♻️</div>
        <h1>Waste Classifier</h1>
        <p className="tagline">
          {classProfile === "municipal" ? (
            <>
              Upload a photo or use your webcam &mdash; classify the{" "}
              <strong>whole image</strong> with MobileNetV2 and see the suggested
              Green / Blue / Red bin.
            </>
          ) : (
            <>
              Underwater debris mode &mdash; classify the <strong>whole image</strong>{" "}
              with a 15-class marine-litter model (masks, nets, plastics, tires,
              …).
            </>
          )}
        </p>

        <div className="profile-tabs" role="tablist" aria-label="Classifier profile">
          <button
            type="button"
            role="tab"
            aria-selected={classProfile === "municipal"}
            className={`tab ${classProfile === "municipal" ? "tab-active" : ""}`}
            onClick={() => switchProfile("municipal")}
          >
            🏙️ Municipal bins
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={classProfile === "underwater"}
            className={`tab ${classProfile === "underwater" ? "tab-active" : ""}`}
            onClick={() => switchProfile("underwater")}
          >
            🌊 Underwater debris
          </button>
        </div>

        <div className="bin-legend" role="list">
          {legendClasses.map((c) => (
            <div
              key={c.label}
              role="listitem"
              className="bin-legend-item"
              style={{
                borderColor: c.colorHex,
                background: `${c.colorHex}14`,
              }}
            >
              <span
                className="bin-legend-dot"
                style={{ background: c.colorHex }}
                aria-hidden="true"
              />
              <div>
                <div
                  className="bin-legend-title"
                  style={{ color: readableOnDarkBg(c.colorHex) }}
                >
                  {c.binColor} · {c.label}
                </div>
                {c.examples[0] ? (
                  <div className="bin-legend-sub">{c.examples[0]}</div>
                ) : null}
              </div>
            </div>
          ))}
        </div>
      </header>

      <main className="card">
        {!previewUrl && (
          <>
            <div className="tabs" role="tablist">
              <button
                role="tab"
                aria-selected={mode === "upload"}
                className={`tab ${mode === "upload" ? "tab-active" : ""}`}
                onClick={() => switchMode("upload")}
              >
                📁 Upload
              </button>
              <button
                role="tab"
                aria-selected={mode === "camera"}
                className={`tab ${mode === "camera" ? "tab-active" : ""}`}
                onClick={() => switchMode("camera")}
              >
                📷 Camera
              </button>
            </div>

            {mode === "upload" && (
              <ImageUploader onFileSelected={handleFileSelected} />
            )}
            {mode === "camera" && (
              <WebcamCapture onCapture={handleFileSelected} />
            )}
          </>
        )}

        {previewUrl && (
          <div className="preview">
            <img src={previewUrl} alt="Uploaded preview" />
            <div className="preview-meta">
              <div className="filename">{file?.name}</div>
              <div className="filesize">
                {(file?.size / 1024).toFixed(1)} KB
              </div>
            </div>

            <div className="actions actions-split">
              <button
                className="btn btn-primary"
                onClick={handlePredict}
                disabled={loading}
              >
                {loading ? "Classifying…" : "Classify whole image"}
              </button>
              <button
                className="btn btn-secondary"
                onClick={handleReset}
                disabled={loading}
              >
                Reset
              </button>
            </div>
          </div>
        )}

        {error && <div className="error">⚠️ {error}</div>}
        {result && (
          <>
            <ResultCard
              result={result}
              uiProfile={classProfile}
              displayClasses={
                classProfile === "underwater" ? UNDERWATER_CLASSES : undefined
              }
            />
            <div className="cta-row cta-row--split">
              <Link to="/history" className="btn btn-ghost">
                View prediction history →
              </Link>
              <Link to="/bins" className="btn btn-ghost">
                Smart bins dashboard →
              </Link>
            </div>
          </>
        )}
      </main>
    </>
  );
}
