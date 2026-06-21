"""Overwrite the account's Notion instruction page via the OFFICIAL Notion API.

SEPARATION OF CONCERN: this is the ONLY module that talks to the official
`api.notion.com` REST surface using a Bearer `ntn_` integration token. The
inference path (transport.py / client.py) uses the INTERNAL Notion API with
`token_v2`; the two never mix.

Its single job: replace a page's content with arbitrary text so a per-request
system prompt can be injected as Notion AI's persona (the `surface:"ai_module"`
+ `context_page_id` lever). Proven byte-exact on the live API by
`scripts/notion_write_smoke_test.py` (dev plan section 10.4).

v1 is deliberately dead-simple (per design decision): `erase_content` then
append ONE paragraph block whose rich_text holds the text split into
<=2000-UTF-16-unit pieces. We TRUST the API's 200 OK -- no read-back or sha
verification.

Pure stdlib (urllib): the notion-client SDK silently drops `erase_content`.
"""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

# Official Notion REST API (NOT the internal inference endpoint in transport.py).
OFFICIAL_API_BASE = "https://api.notion.com/v1"
NOTION_VERSION = "2026-03-11"

# Notion hard limits (verified live).
RT_LIMIT = 2000                          # max UTF-16 code units per rich_text text.content
RT_PER_BLOCK = 100                       # max rich_text objects per block
MAX_ONE_BLOCK = RT_LIMIT * RT_PER_BLOCK  # ~200k units: single-block byte-exact ceiling


class InstructionPageWriteError(RuntimeError):
    """Raised when overwriting the instruction page fails (network or HTTP)."""

    def __init__(self, message: str, *, status_code: Optional[int] = None,
                 body_excerpt: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body_excerpt = body_excerpt


# --------------------------------------------------------------------------
# Per-page write lock.
# There is ONE shared instruction page per account, so two concurrent
# system-prompt requests could interleave (A writes, B overwrites, A then infers
# on B's text). A process-local lock keyed by page id serializes write->inference
# per page. NOTE: in-process only -- a multi-worker deployment would need a
# shared/distributed lock (documented limitation).
# --------------------------------------------------------------------------
_LOCKS: Dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def page_lock(page_id: str) -> threading.Lock:
    with _LOCKS_GUARD:
        lock = _LOCKS.get(page_id)
        if lock is None:
            lock = threading.Lock()
            _LOCKS[page_id] = lock
        return lock


# --------------------------------------------------------------------------
# Text splitting (UTF-16 aware -- Notion measures the 2000 limit in UTF-16
# code units, so one astral char like an emoji counts as 2).
# --------------------------------------------------------------------------
def utf16_len(s: str) -> int:
    return sum(2 if ord(ch) > 0xFFFF else 1 for ch in s)


def segments(text: str, size: int = RT_LIMIT) -> List[str]:
    """Split into pieces each <= `size` UTF-16 units, never splitting a char.

    Dynamic: works for any length. Exact: "".join(segments(t)) == t.
    """
    segs: List[str] = []
    cur: List[str] = []
    units = 0
    for ch in text:
        u = 2 if ord(ch) > 0xFFFF else 1
        if units + u > size and cur:
            segs.append("".join(cur))
            cur, units = [ch], u
        else:
            cur.append(ch)
            units += u
    if cur:
        segs.append("".join(cur))
    return segs


def _paragraph_block(text: str) -> Dict[str, Any]:
    """ONE paragraph block holding `text` as multiple <=2000-unit rich_text pieces."""
    segs = segments(text) if text else []
    if len(segs) > RT_PER_BLOCK:
        raise InstructionPageWriteError(
            f"system prompt too large: {len(segs)} pieces > {RT_PER_BLOCK} "
            f"rich_text/block ({utf16_len(text)} UTF-16 units > {MAX_ONE_BLOCK}). "
            f"A multi-block strategy would be needed for a prompt this large."
        )
    return {
        "object": "block",
        "type": "paragraph",
        "paragraph": {
            "rich_text": [{"type": "text", "text": {"content": s}} for s in segs]
        },
    }


# --------------------------------------------------------------------------
# Official-API calls.
# --------------------------------------------------------------------------
def _api(method: str, path: str, token: str,
         body: Optional[dict] = None) -> Dict[str, Any]:
    url = f"{OFFICIAL_API_BASE}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Notion-Version", NOTION_VERSION)
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req) as r:
            raw = r.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        excerpt = ""
        try:
            excerpt = e.read().decode("utf-8", "replace")[:1200]
        except Exception:
            pass
        raise InstructionPageWriteError(
            f"official API HTTP {e.code} on {method} {path}",
            status_code=e.code, body_excerpt=excerpt,
        ) from e
    except urllib.error.URLError as e:
        raise InstructionPageWriteError(
            f"official API network error on {method} {path}: {e}"
        ) from e


def overwrite_page(token: str, page_id: str, text: str) -> None:
    """Replace ALL content of `page_id` with `text` as ONE paragraph block.

    Order: validate the block (size cap) FIRST, then erase_content, then append
    -- so we never clear the page only to fail on the write. Relies on the 200
    OK; no read-back (by design).
    """
    block = _paragraph_block(text)  # validate BEFORE erasing
    _api("PATCH", f"/pages/{page_id}", token, {"erase_content": True})
    if block["paragraph"]["rich_text"]:
        _api("PATCH", f"/blocks/{page_id}/children", token, {"children": [block]})
