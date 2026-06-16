"""Runtime configuration, loaded from environment (.env supported).

Dependency-light on purpose: only stdlib + python-dotenv, so this module can be
imported and unit-tested without FastAPI/uvicorn installed.
"""
from __future__ import annotations

import os
import re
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
    # NOTE: the persona-instructions page id is NO LONGER a global setting. It is
    # carried per-account in the API key (`cp=` segment, see auth/credentials.py)
    # so a single proxy serves many accounts without cross-wiring page ids. The
    # `normalize_page_id` helper below is still used to canonicalize that value.


_HEX32 = re.compile(r"[0-9a-fA-F]{32}")


def normalize_page_id(raw: str | None) -> str | None:
    """Canonicalize a Notion page id to dashed 8-4-4-4-12 UUID form.

    Accepts a dashed UUID, a dashless 32-hex id, or a full notion.so URL (the
    trailing 32-hex run is used). Returns None for empty/None input. Raises
    ValueError on a non-empty value that has no 32-hex id -- we fail loudly
    rather than silently disabling persona injection. (Used to validate the
    per-key `cp=` context-page id; see auth/credentials.py.)
    """
    if not raw:
        return None
    s = str(raw).strip()
    compact = s.replace("-", "")
    if len(compact) == 32 and _HEX32.fullmatch(compact):
        h = compact.lower()
    else:
        runs = _HEX32.findall(compact)
        if not runs:
            raise ValueError(
                f"not a valid Notion page id: {raw!r}"
            )
        h = runs[-1].lower()
    return f"{h[0:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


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
