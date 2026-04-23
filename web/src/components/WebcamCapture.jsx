import { useCallback, useRef, useState } from "react";
import Webcam from "react-webcam";

const VIDEO_CONSTRAINTS = {
  width: 1280,
  height: 720,
  facingMode: "environment",
};

// Turn a base64 data URL into a File the API can accept.
function dataUrlToFile(dataUrl, filename) {
  const [meta, base64] = dataUrl.split(",");
  const mime = meta.match(/:(.*?);/)[1];
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return new File([bytes], filename, { type: mime });
}

export default function WebcamCapture({ onCapture }) {
  const webcamRef = useRef(null);
  const [ready, setReady] = useState(false);
  const [error, setError] = useState(null);

  const snap = useCallback(() => {
    if (!webcamRef.current) return;
    const dataUrl = webcamRef.current.getScreenshot();
    if (!dataUrl) {
      setError("Couldn't capture a frame. Is the camera ready?");
      return;
    }
    const file = dataUrlToFile(dataUrl, `webcam-${Date.now()}.jpg`);
    onCapture(file);
  }, [onCapture]);

  return (
    <div className="webcam">
      <div className="webcam-frame">
        <Webcam
          ref={webcamRef}
          audio={false}
          screenshotFormat="image/jpeg"
          screenshotQuality={0.92}
          videoConstraints={VIDEO_CONSTRAINTS}
          onUserMedia={() => {
            setError(null);
            setReady(true);
          }}
          onUserMediaError={(e) => {
            setReady(false);
            setError(
              e?.message ||
                "Camera access was denied. Check browser permissions."
            );
          }}
        />
        {!ready && !error && (
          <div className="webcam-overlay">Starting camera…</div>
        )}
      </div>

      {error && <div className="dropzone-error">⚠️ {error}</div>}

      <button
        className="btn btn-primary"
        onClick={snap}
        disabled={!ready}
      >
        📸 Snap photo
      </button>
    </div>
  );
}
