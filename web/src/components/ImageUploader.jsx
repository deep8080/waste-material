import { useRef, useState } from "react";

const ACCEPTED_TYPES = [
  "image/jpeg",
  "image/jpg",
  "image/png",
  "image/bmp",
  "image/webp",
];
const MAX_BYTES = 10 * 1024 * 1024;

export default function ImageUploader({ onFileSelected }) {
  const inputRef = useRef(null);
  const [isDragging, setIsDragging] = useState(false);
  const [message, setMessage] = useState(null);

  const validate = (file) => {
    if (!ACCEPTED_TYPES.includes(file.type)) {
      return "Please select a JPG, PNG, BMP, or WEBP image.";
    }
    if (file.size > MAX_BYTES) {
      return "File is larger than 10 MB.";
    }
    return null;
  };

  const handle = (file) => {
    if (!file) return;
    const err = validate(file);
    if (err) {
      setMessage(err);
      return;
    }
    setMessage(null);
    onFileSelected(file);
  };

  const onDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    handle(e.dataTransfer.files?.[0]);
  };

  return (
    <div
      className={`dropzone ${isDragging ? "dragging" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setIsDragging(true);
      }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={onDrop}
      onClick={() => inputRef.current?.click()}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") inputRef.current?.click();
      }}
    >
      <input
        ref={inputRef}
        type="file"
        accept={ACCEPTED_TYPES.join(",")}
        onChange={(e) => handle(e.target.files?.[0])}
        hidden
      />
      <div className="dropzone-icon">📷</div>
      <div className="dropzone-title">Drop an image here</div>
      <div className="dropzone-subtitle">or click to browse</div>
      <div className="dropzone-hint">JPG · PNG · WEBP · max 10 MB</div>
      {message && <div className="dropzone-error">{message}</div>}
    </div>
  );
}
