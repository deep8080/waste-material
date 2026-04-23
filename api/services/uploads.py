"""Validate and read image uploads."""

from __future__ import annotations

from fastapi import UploadFile

from api.config import ALLOWED_CONTENT_TYPES, MAX_UPLOAD_BYTES
from api.errors import WasteApiError


async def read_validated_image_bytes(file: UploadFile) -> bytes:
    """Ensure content type and size, return raw bytes."""
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise WasteApiError(
            f"Unsupported content type: {file.content_type}",
            status_code=415,
            code="unsupported_media_type",
        )
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise WasteApiError(
            f"File too large (max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)",
            status_code=413,
            code="payload_too_large",
        )
    if not raw:
        raise WasteApiError(
            "Empty file",
            status_code=400,
            code="empty_upload",
        )
    return raw
