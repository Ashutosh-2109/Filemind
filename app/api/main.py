"""FastAPI application factory, exception mapping, CORS, and static frontend support."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import duplicates_topics, indexing, search_chat, system
from app.core.approval import ApprovalDeniedError
from app.core.path_guard import PathSecurityError
from app.document_processing.extractors import ExtractionError
from app.mcp.client import MCPExecutionError, MCPToolPolicyError
from app.services.runtime import FileMindRuntime

logger = logging.getLogger("filemind.api")


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(PathSecurityError)
    async def _handle_path_security(_req: Request, exc: PathSecurityError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_403_FORBIDDEN, content={"detail": str(exc)})

    @app.exception_handler(ApprovalDeniedError)
    async def _handle_approval_denied(_req: Request, exc: ApprovalDeniedError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_403_FORBIDDEN, content={"detail": str(exc)})

    @app.exception_handler(MCPToolPolicyError)
    async def _handle_mcp_policy(_req: Request, exc: MCPToolPolicyError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_403_FORBIDDEN, content={"detail": str(exc)})

    @app.exception_handler(FileNotFoundError)
    async def _handle_not_found(_req: Request, exc: FileNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_404_NOT_FOUND, content={"detail": str(exc)})

    @app.exception_handler(FileExistsError)
    async def _handle_exists(_req: Request, exc: FileExistsError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_409_CONFLICT, content={"detail": str(exc)})

    @app.exception_handler(ValueError)
    async def _handle_value_error(_req: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"detail": str(exc)})

    @app.exception_handler(ExtractionError)
    async def _handle_extraction_error(_req: Request, exc: ExtractionError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": str(exc)},
        )

    @app.exception_handler(MCPExecutionError)
    async def _handle_mcp_exec(_req: Request, exc: MCPExecutionError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_502_BAD_GATEWAY, content={"detail": str(exc)})


def create_app(
    runtime: FileMindRuntime | None = None,
    *,
    frontend_dist_dir: Path | None = None,
) -> FastAPI:
    """Create the FileMind FastAPI backend application cleanly."""
    owns_runtime = runtime is None

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        if owns_runtime:
            fastapi_app.state.runtime = FileMindRuntime.from_default_config()
        else:
            fastapi_app.state.runtime = runtime
        try:
            yield
        finally:
            active: FileMindRuntime | None = getattr(fastapi_app.state, "runtime", None)
            if owns_runtime and active is not None:
                active.shutdown()

    fastapi_app = FastAPI(
        title="FileMind API",
        description="Local-first AI File Discovery & Knowledge Management Agent backend.",
        version="2.0.0",
        lifespan=lifespan,
    )
    if runtime is not None:
        fastapi_app.state.runtime = runtime

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:3000",
            "http://localhost:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    _register_exception_handlers(fastapi_app)

    fastapi_app.include_router(system.router)
    fastapi_app.include_router(indexing.router)
    fastapi_app.include_router(search_chat.router)
    fastapi_app.include_router(duplicates_topics.router)

    dist = frontend_dist_dir or (
        Path(__file__).resolve().parents[2] / "frontend" / "dist"
    )
    if dist.is_dir():
        fastapi_app.mount("/", StaticFiles(directory=str(dist), html=True), name="frontend")

    return fastapi_app


app = create_app()
