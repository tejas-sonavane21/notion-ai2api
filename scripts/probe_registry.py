"""Phase 2 LIVE test: build the registry from the real getAvailableModels call
and show exactly what GET /v1/models would return for your account.

Usage:
    python scripts/probe_registry.py "<composite-key>"

It does NOT need the server running -- it drives the registry directly so you
can verify Phase 2 in isolation. Prints:
  * the content fingerprint for your space
  * the FULL parsed table (name | id | codename | surfaces | chosen surface)
  * the callable list `/v1/models` would expose
  * a routing demo: resolve the default model and one customAgent-only model
    (the latter must be rejected with a clear message)

Expected: ~20 parsed, 11 callable (12 minus disabled Fable 5), and the
customAgent-only model rejected.
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from notionai2api.auth.credentials import parse_composite_key  # noqa: E402
from notionai2api.models.registry import (  # noqa: E402
    ModelNotUsableError,
    pick_surface,
    registry,
)


def main(argv: list[str]) -> int:
    if len(argv) < 2 or not argv[1].strip():
        print('usage: python scripts/probe_registry.py "<composite-key>"')
        return 2

    cred = parse_composite_key(argv[1])
    fp = registry.refresh_for_space(cred.space_id, cred)
    table = registry._table(cred.space_id)

    print(f"space {cred.space_id}")
    print(f"fingerprint: {fp}")
    print(f"parsed {len(table)} model(s)\n")

    print(f"{'name':22}{'id':20}{'codename':26}{'surfaces':32}route")
    print("-" * 110)
    for r in sorted(table.values(), key=lambda x: x.id):
        present = "+".join(s for s in ("workflow", "markdownChat", "customAgent")
                           if r.has_surface(s)) or "(none)"
        try:
            route = pick_surface(r)
        except ModelNotUsableError:
            route = "DISABLED" if r.is_disabled else "unsupported"
        print(f"{r.friendly:22}{r.id:20}{r.codename:26}{present:32}{route}")

    callable_ids = registry.usable_ids(cred.space_id)
    print(f"\n/v1/models would list {len(callable_ids)} model(s):")
    print("  " + ", ".join(callable_ids))

    # routing demo
    print("\nrouting demo:")
    for mid in ("gemini-3.1-pro", "opus-4.6"):
        try:
            rec = registry.resolve(cred.space_id, mid)
            print(f"  {mid:16} -> surface '{pick_surface(rec)}' (codename {rec.codename})")
        except ModelNotUsableError as exc:
            print(f"  {mid:16} -> REJECTED: {exc}")
        except Exception as exc:
            print(f"  {mid:16} -> {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
