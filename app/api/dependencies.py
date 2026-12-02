"""FastAPI dependency providers."""

from __future__ import annotations

from fastapi import Request

from app.services.runtime import FileMindRuntime


def get_runtime(request: Request) -> FileMindRuntime:
    """Return the active FileMindRuntime bound to FastAPI app.state."""
    return request.app.state.runtime
