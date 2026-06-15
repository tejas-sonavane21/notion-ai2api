#!/usr/bin/env python3
"""Phase 5 + 7 LIVE test using the STOCK `openai` SDK against the proxy.

Proves, end-to-end and entirely through the OpenAI SDK (no curl):

  [Phase 5 - auth]
    * a bad / malformed Bearer key is rejected with 401 (openai AuthenticationError)
    * a valid composite key is accepted

  [Phase 7 - opt-in server-side history]
    * activate history via extra_body={"notion_history": True}
    * READ BACK the thread id from resp.model_extra["notion_thread"] (non-stream)
      and from the final empty-choices chunk's model_extra (streaming)
    * CONTINUE the same chat by sending ONLY the new user turn plus
      extra_body={"notion_thread": {"thread_id": <id>}} -- the proxy appends it
      to the existing Notion thread (partial transcript)
    * the SYSTEM PROMPT persists across turns WITHOUT being resent (it was folded
      into turn 1 and lives server-side)
    * DELETE the session via DELETE /v1/threads/{id} (httpx -- an openai dep)

--------------------------------------------------------------------------
HOW TO USE  (on YOUR machine -- this sandbox has no network)
--------------------------------------------------------------------------
  1. Start the server:   python run.py            # http://127.0.0.1:8787
  2. pip install openai  (httpx ships with it)
  3. Put your composite key in API_KEY below (or export NOTIONAI2API_KEY),
     then run:           python scripts/test_phase57_live.py

The composite key is the SAME Bearer string you already use:
    v03:<token>|<space_id>|<user_id>[|<space_view_id>|<name>|<email>]

Use a workflow model (gemini-3.1-pro / opus-4.8 / kimi-k2.6). Do NOT use a
markdown-chat-only model (gemini-2.5-flash) -- parked, KI-1.
"""
from __future__ import annotations

import os
import sys

# ----------------------------------------------------------------------
# CONFIG  (edit here, or override via env vars)
# ----------------------------------------------------------------------
API_KEY = "api_key"   # v03:...|space|user|...
MODEL = "gemini-3.1-pro"
BASE_URL = "http://127.0.0.1:8787/v1"

# A fact the model can only know from server-side history (turn 1 -> turn 2).
CODEWORD = "BLUEFALCON"
# A tiny persona we set ONCE on turn 1 and never resend, to prove persistence.
SYSTEM_PROMPT = (
    "You are Cortex, a terse security-assessment assistant. Always begin your "
    "reply with the exact tag [CORTEX] and keep answers short."
)

API_KEY = os.getenv("NOTIONAI2API_KEY", API_KEY)
MODEL = os.getenv("NOTIONAI2API_MODEL", MODEL)
BASE_URL = os.getenv("BASE_URL", BASE_URL)

_RULE = "=" * 74
_SUB = "-" * 74
_results: list[tuple[str, bool]] = []


def record(name: str, ok: bool, detail: str = "") -> bool:
    _results.append((name, ok))
    tag = "ok  " if ok else "FAIL"
    print(f"  [{tag}] {name}" + (f" :: {detail}" if detail else ""))
    return ok


def _extra(obj, name):
    """Robustly read a non-standard field from an openai SDK model."""
    val = getattr(obj, name, None)
    if val:
        return val
    extra = getattr(obj, "model_extra", None)
    if isinstance(extra, dict) and extra.get(name):
        return extra[name]
    try:
        dumped = obj.model_dump()
    except Exception:
        dumped = None
    if isinstance(dumped, dict):
        return dumped.get(name)
    return None


def _client(api_key: str):
    from openai import OpenAI
    return OpenAI(api_key=api_key, base_url=BASE_URL, max_retries=0, timeout=180.0)


# ----------------------------------------------------------------------
# Phase 5 -- auth
# ----------------------------------------------------------------------
def test_auth_rejects_bad_key():
    print("\n" + _RULE + "\n PHASE 5  auth: a malformed Bearer key must 401\n" + _RULE)
    from openai import AuthenticationError, APIStatusError
    bad = _client("not-a-valid-composite-key")
    try:
        bad.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": "hi"}], max_tokens=8)
        record("malformed key rejected", False, "request unexpectedly succeeded")
    except AuthenticationError as exc:
        record("malformed key -> 401", getattr(exc, "status_code", 401) == 401,
               f"status={getattr(exc, 'status_code', '?')}")
    except APIStatusError as exc:
        record("malformed key -> 401", exc.status_code == 401, f"status={exc.status_code}")
    except Exception as exc:
        record("malformed key rejected", False, f"unexpected error: {exc!r}")


# ----------------------------------------------------------------------
# Phase 7 -- non-streaming history round-trip
# ----------------------------------------------------------------------
def test_history_non_streaming(client):
    print("\n" + _RULE + "\n PHASE 7  non-streaming: open history -> continue -> delete\n" + _RULE)

    # --- Turn 1: open a kept-alive thread; system persona set ONCE here. ---
    turn1 = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",
             "content": f"My secret project codename is {CODEWORD}. "
                        f"Acknowledge it in one short line."},
        ],
        max_tokens=256,
        extra_body={"notion_history": True},   # <-- activates server-side history
    )
    nt = _extra(turn1, "notion_thread") or {}
    tid = (nt or {}).get("thread_id")
    a1 = (turn1.choices[0].message.content or "")
    print(_SUB + f"\n turn 1 answer: {a1.strip()[:200]}\n" + _SUB)
    record("turn 1 returned a notion_thread.thread_id", bool(tid), f"thread_id={tid}")
    record("turn 1 persona applied ([CORTEX] tag)", "[CORTEX]" in a1)
    if not tid:
        record("non-streaming history", False, "no thread id -> cannot continue")
        return None

    # --- Turn 2: CONTINUE. Send ONLY the new turn + the thread id.
    #     No system message, no prior turns -> proves server-side persistence. ---
    turn2 = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user",
             "content": "What is my secret project codename, and who are you? "
                        "Answer in one short line."},
        ],
        max_tokens=256,
        extra_body={"notion_thread": {"thread_id": tid}},   # <-- reconnect
    )
    a2 = (turn2.choices[0].message.content or "")
    print(_SUB + f"\n turn 2 answer: {a2.strip()[:200]}\n" + _SUB)
    record("turn 2 recalled the codeword from server-side history",
           CODEWORD.lower() in a2.lower())
    record("turn 2 persona persisted WITHOUT resending system", "[CORTEX]" in a2)
    tid2 = (_extra(turn2, "notion_thread") or {}).get("thread_id")
    record("turn 2 echoed the same thread id", tid2 == tid, f"thread_id={tid2}")
    return tid


# ----------------------------------------------------------------------
# Phase 7 -- streaming reconnect-id surfacing
# ----------------------------------------------------------------------
def test_history_streaming(client):
    print("\n" + _RULE + "\n PHASE 7  streaming: thread id arrives on the final chunk\n" + _RULE)
    stream = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Say hello in 3 words."}],
        max_tokens=64,
        stream=True,
        extra_body={"notion_history": True},
    )
    tid = None
    chunks = 0
    answer = ""
    for chunk in stream:
        chunks += 1
        nt = _extra(chunk, "notion_thread")
        if nt:
            tid = (nt or {}).get("thread_id")
        if chunk.choices:
            answer += (chunk.choices[0].delta.content or "")
    print(_SUB + f"\n streamed answer: {answer.strip()[:120]}  (chunks={chunks})\n" + _SUB)
    record("streaming surfaced a thread id on a trailing chunk", bool(tid),
           f"thread_id={tid}")
    return tid


# ----------------------------------------------------------------------
# Phase 7 -- delete endpoint (httpx; openai dependency, not curl)
# ----------------------------------------------------------------------
def test_delete(thread_id: str):
    print("\n" + _RULE + "\n PHASE 7  DELETE /v1/threads/{id}\n" + _RULE)
    if not thread_id:
        record("delete endpoint", False, "no thread id to delete")
        return
    import httpx
    url = f"{BASE_URL}/threads/{thread_id}"
    resp = httpx.request("DELETE", url,
                         headers={"Authorization": f"Bearer {API_KEY}"}, timeout=30.0)
    ok = resp.status_code == 200
    body = {}
    try:
        body = resp.json()
    except Exception:
        pass
    print(_SUB + f"\n DELETE {url} -> {resp.status_code} {body}\n" + _SUB)
    record("delete returned 200", ok, f"status={resp.status_code}")
    record("delete body object == thread.deleted", body.get("object") == "thread.deleted")
    record("delete reported deleted=true", body.get("deleted") is True)
    record("delete echoed the thread id", body.get("id") == thread_id)


def main():
    if "PASTE-YOUR" in API_KEY:
        print("ERROR: set API_KEY (your composite key) or export NOTIONAI2API_KEY.")
        sys.exit(2)
    try:
        import openai  # noqa: F401
    except Exception as exc:
        print(f"ERROR: openai SDK not installed ({exc}). Run: pip install openai")
        sys.exit(2)

    test_auth_rejects_bad_key()
    client = _client(API_KEY)
    tid = test_history_non_streaming(client)
    stream_tid = test_history_streaming(client)
    # Clean up BOTH kept-alive threads we opened.
    test_delete(tid)
    if stream_tid and stream_tid != tid:
        test_delete(stream_tid)

    print("\n" + _RULE)
    passed = sum(1 for _, ok in _results if ok)
    failed = [n for n, ok in _results if not ok]
    print(f" RESULT: {passed}/{len(_results)} checks passed")
    if failed:
        print(" FAILED: " + "; ".join(failed))
        print("PHASE_5_7_LIVE_FAILED")
        sys.exit(1)
    print("ALL_PHASE_5_7_LIVE_OK")


if __name__ == "__main__":
    main()
