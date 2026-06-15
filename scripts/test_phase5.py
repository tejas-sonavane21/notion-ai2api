"""Phase 5 OFFLINE test: composite-key auth parsing + round-trip.

Pure stdlib (no FastAPI, no network). Verifies the Bearer composite key parses
into an AccountCredential, that malformed keys raise CredentialError (which the
FastAPI dependency turns into a friendly 401), and that format_composite_key
round-trips.

Run:
    python scripts/test_phase5.py
Expected: each check prints OK and it ends with ALL_PHASE5_OFFLINE_OK.
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from notionai2api.auth.credentials import (  # noqa: E402
    AccountCredential,
    CredentialError,
    format_composite_key,
    parse_composite_key,
)

_failures = []


def check(name, cond):
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}")
    if not cond:
        _failures.append(name)


def _raises(fn) -> bool:
    try:
        fn()
        return False
    except CredentialError:
        return True
    except Exception:
        return False


print("auth: parse a full composite key")
full = "v03:tok|space-1|user-1|sv-1|Alice|a@example.com"
c = parse_composite_key(full)
check("token_v2 parsed", c.token_v2 == "v03:tok")
check("space_id parsed", c.space_id == "space-1")
check("user_id parsed", c.user_id == "user-1")
check("space_view_id parsed", c.space_view_id == "sv-1")
check("user_name parsed", c.user_name == "Alice")
check("user_email parsed", c.user_email == "a@example.com")

print("auth: minimal 3-field key (optional tail omitted)")
m = parse_composite_key("v02:tok|space-2|user-2")
check("minimal token", m.token_v2 == "v02:tok")
check("minimal optionals are None",
      m.space_view_id is None and m.user_name is None and m.user_email is None)

print("auth: malformed keys raise CredentialError (-> 401)")
check("empty raises", _raises(lambda: parse_composite_key("")))
check("whitespace raises", _raises(lambda: parse_composite_key("   ")))
check("too few fields raises", _raises(lambda: parse_composite_key("v03:tok|space-only")))
check("bad token prefix raises", _raises(lambda: parse_composite_key("xx:tok|space|user")))
check("blank space_id raises", _raises(lambda: parse_composite_key("v03:tok||user")))
check("blank user_id raises", _raises(lambda: parse_composite_key("v03:tok|space|")))

print("auth: format_composite_key round-trips")
check("full round-trip", parse_composite_key(format_composite_key(c)) == c)
check("minimal round-trip", parse_composite_key(format_composite_key(m)) == m)
check("minimal collapses trailing empties",
      format_composite_key(m) == "v02:tok|space-2|user-2")

print()
if _failures:
    print(f"{len(_failures)} CHECK(S) FAILED: {_failures}")
    sys.exit(1)
print("ALL_PHASE5_OFFLINE_OK")
