"""HTTP/TLS transport with Chrome impersonation (curl_cffi).

Replaces notion2api's cloudscraper and notion_manager's uTLS+http2 stack with a
single dependency. curl_cffi mimics a real Chrome TLS/JA3 + HTTP2 fingerprint,
which Notion's edge checks before it even looks at the cookie.

Design notes
------------
* curl_cffi is imported lazily inside build_session() so that the pure header /
  cookie builders below stay importable (and unit-testable) without the native
  dependency installed.
* Header set + cookie shape are ported from notion_manager's setNotionHeadersJSON
  (internal/proxy/notion.go). The Chrome client-hint / User-Agent headers that
  the Go code sets by hand are supplied automatically by curl_cffi's
  impersonation, so we only set the Notion-specific headers here.
"""
from __future__ import annotations

import uuid
from typing import Optional

from ..auth.credentials import AccountCredential
from ..config import get_settings

NOTION_API_BASE = "https://www.notion.so/api/v3"
NOTION_ORIGIN = "https://www.notion.so"

# curl_cffi impersonation target. "chrome" tracks a recent stable Chrome.
IMPERSONATE = "chrome"


def _stable_uuid(seed: str) -> str:
    """Deterministic UUIDv5 so a given account reuses the same browser/device id
    across requests (Notion ties some signals to a stable browser identity).
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))


def build_cookie_header(cred: AccountCredential) -> str:
    """Build the minimal Cookie header Notion expects.

    token_v2 is the only secret; the rest are identity/telemetry cookies that
    the web client always sends. notion_user_id must match the active user.
    """
    browser_id = _stable_uuid("browser:" + cred.user_id)
    device_id = _stable_uuid("device:" + cred.user_id)
    return "; ".join(
        [
            f"notion_browser_id={browser_id}",
            f"device_id={device_id}",
            f"notion_user_id={cred.user_id}",
            "notion_locale=en-US/legacy",
            f'notion_users=["{cred.user_id}"]',
            f"token_v2={cred.token_v2}",
        ]
    )


def notion_headers(cred: AccountCredential, *, streaming: bool = False) -> dict:
    """Headers for a Notion /api/v3 call.

    streaming=True flips Accept to ndjson for runInferenceTranscript; JSON APIs
    such as getAvailableModels use the default.
    """
    settings = get_settings()
    accept = "application/x-ndjson" if streaming else "application/json"
    return {
        "Content-Type": "application/json",
        "Accept": accept,
        "Accept-Language": "en-US,en;q=0.9",
        "x-notion-active-user-header": cred.user_id,
        "x-notion-space-id": cred.space_id,
        "notion-client-version": settings.notion_client_version,
        "notion-audit-log-platform": "web",
        "Origin": NOTION_ORIGIN,
        "Referer": f"{NOTION_ORIGIN}/{cred.space_id}",
        "Cookie": build_cookie_header(cred),
    }


def build_session(cred: AccountCredential, *, streaming: bool = False):
    """Return a curl_cffi Session preloaded with Notion headers for this account.

    Raises RuntimeError (not ImportError) with an actionable message if the
    native dependency is missing, so callers can surface a clean error.
    """
    try:
        from curl_cffi import requests as cffi_requests
    except ImportError as exc:  # pragma: no cover - depends on install env
        raise RuntimeError(
            "curl_cffi is required for the Notion transport. "
            "Install it via `pip install -r requirements.txt`."
        ) from exc

    session = cffi_requests.Session(impersonate=IMPERSONATE)
    session.headers.update(notion_headers(cred, streaming=streaming))
    return session
