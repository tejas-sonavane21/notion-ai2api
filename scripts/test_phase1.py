"""Phase 1 OFFLINE test: pure logic, no network, no curl_cffi, no key.

Covers the parts of Phase 1 that can be verified without live credentials:
  * composite-key round-trip (format <-> parse), full and minimal
  * transport cookie-header builder (token_v2 present, deterministic, user id)
  * transport notion_headers (required Notion headers + values)

The LIVE path (real getAvailableModels) is exercised separately by
scripts/probe_models.py, which needs network + a real key.

Run:
    python scripts/test_phase1.py
Expected: prints each check and ends with ALL_PHASE1_OFFLINE_OK.
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from notionai2api.auth.credentials import (  # noqa: E402
    AccountCredential,
    format_composite_key,
    parse_composite_key,
)
from notionai2api.notion import transport  # noqa: E402


def test_composite_roundtrip() -> None:
    full = AccountCredential(
        token_v2="v02:user_token_v2:abc",
        space_id="space-123",
        user_id="user-456",
        space_view_id="sv-789",
        user_name="Arjun",
        user_email="a@b.com",
    )
    key = format_composite_key(full)
    assert key == "v02:user_token_v2:abc|space-123|user-456|sv-789|Arjun|a@b.com", key
    assert parse_composite_key(key) == full

    minimal = AccountCredential(
        token_v2="v02:tok", space_id="s1", user_id="u1"
    )
    key2 = format_composite_key(minimal)
    assert key2 == "v02:tok|s1|u1", key2
    assert parse_composite_key(key2) == minimal
    print("composite round-trip OK")


def test_cookie_header() -> None:
    cred = AccountCredential(token_v2="v02:secret", space_id="s1", user_id="u-1")
    cookie = transport.build_cookie_header(cred)
    assert "token_v2=v02:secret" in cookie
    assert "notion_user_id=u-1" in cookie
    # deterministic for a given user
    assert cookie == transport.build_cookie_header(cred)
    print("cookie header OK")


def test_notion_headers() -> None:
    cred = AccountCredential(token_v2="v02:secret", space_id="space-9", user_id="u-9")
    h = transport.notion_headers(cred)
    assert h["x-notion-space-id"] == "space-9"
    assert h["x-notion-active-user-header"] == "u-9"
    assert h["Accept"] == "application/json"
    assert h["notion-client-version"]  # populated from settings
    assert h["Origin"] == transport.NOTION_ORIGIN
    assert "token_v2=v02:secret" in h["Cookie"]
    # streaming flips Accept
    hs = transport.notion_headers(cred, streaming=True)
    assert hs["Accept"] == "application/x-ndjson"
    print("notion headers OK")


def main() -> int:
    test_composite_roundtrip()
    test_cookie_header()
    test_notion_headers()
    print("ALL_PHASE1_OFFLINE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
