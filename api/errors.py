"""Structured errors for consistent JSON error responses in production."""

from __future__ import annotations

from typing import Any, Dict, Optional


class WasteApiError(Exception):
    """Application-level error with HTTP status and machine-readable code."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        code: str = "error",
        detail: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.detail = detail or {}

    def as_body(self) -> Dict[str, Any]:
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                **({"detail": self.detail} if self.detail else {}),
            }
        }
