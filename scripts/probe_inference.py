"""Phase 3 LIVE test: run ONE real completion end-to-end and clean up.

This is the Phase 3 exit check: a single non-streaming answer from a real model
(default Opus 4.8) via the workflow surface, with the Notion thread deleted
afterwards so nothing is left on your Notion home.

Usage:
    python scripts/probe_inference.py "<composite-key>" [model] [prompt...]

Examples:
    python scripts/probe_inference.py "<key>"
    python scripts/probe_inference.py "<key>" opus-4.8 "Say hello in exactly five words."
    python scripts/probe_inference.py "<key>" gemini-2.5-flash "Ping?"   # markdown-chat surface

What to expect:
  * surface = workflow (for opus-4.8) or markdown-chat (for gemini-2.5-flash)
  * a coherent answer printed
  * thread_deleted = True
  * then open Notion -> the temporary thread should NOT appear on your home

Thinking and answer text may be interleaved in this Phase 3 build (full
thinking/content separation is Phase 4); the goal here is only to prove the
inference + thread-delete pipeline works against the real API.
"""
from __future__ import annotations

import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from notionai2api.auth.credentials import parse_composite_key  # noqa: E402
from notionai2api.config import get_settings  # noqa: E402
from notionai2api.models.registry import (  # noqa: E402
    ModelNotFoundError,
    ModelNotUsableError,
)
from notionai2api.notion.client import NotionClient, NotionInferenceError  # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) < 2 or not argv[1].strip():
        print('usage: python scripts/probe_inference.py "<composite-key>" [model] [prompt...]')
        return 2

    # Optional diagnostic flag: --surface workflow | markdown-chat  (forces the
    # surface so we can test, e.g., opus-4.8 down markdown-chat to isolate
    # whether a 400 is a surface-shape problem vs. a model/beta problem).
    surface_override = None
    rest: list[str] = []
    i = 1
    while i < len(argv):
        tok = argv[i]
        if tok == "--surface" and i + 1 < len(argv):
            surface_override = argv[i + 1]
            i += 2
            continue
        if tok.startswith("--surface="):
            surface_override = tok.split("=", 1)[1]
            i += 1
            continue
        rest.append(tok)
        i += 1

    cred = parse_composite_key(rest[0])
    model = rest[1] if len(rest) > 1 else "opus-4.8"
    prompt = " ".join(rest[2:]) if len(rest) > 2 else "Say hello in exactly five words."

    print(f"space={cred.space_id}")
    print(f"model={model}")
    print(f"surface_override={surface_override}")
    print(f"prompt={prompt!r}")
    print(f"default_model(setting)={get_settings().default_model}\n")

    client = NotionClient(cred)
    started = time.time()
    try:
        result = client.complete(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            use_read_only_mode=True,
            delete_thread=True,
            surface_override=surface_override,
            debug_raw=bool(os.environ.get("PROBE_DUMP_RAW")),
        )
    except ValueError as exc:
        print(f"BAD ARG: {exc}")
        return 2
    except ModelNotUsableError as exc:
        print(f"REJECTED (not callable): {exc}")
        return 1
    except ModelNotFoundError as exc:
        print(f"UNKNOWN MODEL: {exc}")
        return 1
    except NotionInferenceError as exc:
        print(f"UPSTREAM ERROR: {exc} (status={exc.status_code})")
        if exc.body_excerpt:
            print("body:", exc.body_excerpt)
        return 1

    elapsed = time.time() - started
    print(f"resolved   : {result['model']}  (codename {result['codename']})")
    print(f"surface    : {result['surface']}")
    print(f"thread_id  : {result['thread_id']}")
    print(f"thread_del : {result['thread_deleted']}")
    print(f"events     : {result['events']}  used_record_map={result['used_record_map']}")
    print(f"elapsed    : {elapsed:.1f}s")
    print("\n----- ANSWER -----")
    print(result["text"] or "(empty -- inspect events; the stream may use an unseen shape)")
    print("------------------")
    if os.environ.get("PROBE_DUMP_RAW"):
        raw = result.get("raw_lines") or []
        print(f"\n----- RAW EVENTS ({len(raw)}) -----")
        for i, ln in enumerate(raw):
            print(f"[{i}] {str(ln)[:900]}")
        print("----------------------")
    return 0 if result["text"] else 3


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
