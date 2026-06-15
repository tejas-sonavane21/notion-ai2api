"""Runtime configuration, loaded from environment (.env supported).

Dependency-light on purpose: only stdlib + python-dotenv, so this module can be
imported and unit-tested without FastAPI/uvicorn installed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - dotenv optional at import time
    def load_dotenv(*_args, **_kwargs):  # type: ignore[no-redef]
        return False


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    notion_client_version: str
    log_level: str
    default_model: str
    allowed_origins: tuple[str, ...]
    request_timeout: int


def _split_origins(raw: str) -> tuple[str, ...]:
    return tuple(o.strip() for o in raw.split(",") if o.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv()
    return Settings(
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8787")),
        notion_client_version=os.getenv(
            "NOTION_CLIENT_VERSION", "3.5.23.13.20260615.0903"
        ),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        default_model=os.getenv("DEFAULT_MODEL", "gemini-3.1-pro"),
        allowed_origins=_split_origins(os.getenv("ALLOWED_ORIGINS", "*")),
        request_timeout=int(os.getenv("REQUEST_TIMEOUT", "120")),
    )
