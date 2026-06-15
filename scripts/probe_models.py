"""Phase 1 LIVE test: fetch getAvailableModels for one account.

This is the end-to-end check that the curl_cffi transport + Notion headers +
composite-key auth all work against the real API. It needs network and a real
composite key (run tools/login.py first to get one).

Usage:
    python scripts/probe_models.py "<composite-key>"

What it does:
  * builds the transport session for the key
  * POSTs /api/v3/getAvailableModels with {"spaceId": <space_id>}
  * prints the model count, the FULL set of JSON keys on each record (so we
    learn the exact surface field names for Phase 2 parsing -- we do NOT guess
    them here), and a one-line summary per model
  * writes the full raw JSON to probe_models_raw.json for inspection

Expected good output: HTTP 200, ~19 models for your workspace, and a
probe_models_raw.json you can hand back so Phase 2 parsing is built against the
real shape rather than assumptions.
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from notionai2api.auth.credentials import parse_composite_key  # noqa: E402
from notionai2api.notion import transport  # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) < 2 or not argv[1].strip():
        print('usage: python scripts/probe_models.py "<composite-key>"')
        return 2

    try:
        cred = parse_composite_key(argv[1])
    except Exception as exc:
        print(f"bad composite key: {exc}")
        return 2

    session = transport.build_session(cred)
    url = transport.NOTION_API_BASE + "/getAvailableModels"
    print(f"POST {url}")
    print(f"  space_id={cred.space_id}  user_id={cred.user_id}")

    resp = session.post(url, json={"spaceId": cred.space_id},
                        timeout=60)
    print("HTTP", resp.status_code)
    if resp.status_code != 200:
        print(resp.text[:600])
        return 1

    data = resp.json()
    models = data.get("models", []) if isinstance(data, dict) else []
    print(f"\ngot {len(models)} model record(s)\n")

    if models:
        print("keys on first record:", sorted(models[0].keys()))
        print()
    for m in models:
        print(
            f"  {str(m.get('modelMessage', '')):28} "
            f"{str(m.get('model', '')):34} "
            f"disabled={m.get('isDisabled')}"
        )

    out = pathlib.Path("probe_models_raw.json")
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nfull raw JSON -> {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
