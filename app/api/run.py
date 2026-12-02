"""Uvicorn runner for FileMind's FastAPI backend server."""

from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FileMind FastAPI backend server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run("app.api.main:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
