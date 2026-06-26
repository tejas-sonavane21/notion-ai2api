"""Interactive composite-key builder for notion.ai2api.

Turns the fields you have into the pipe-delimited composite Bearer key the proxy
expects, using the project's OWN parser/formatter as the single source of truth
(``notionai2api.auth.credentials``) -- so the output is guaranteed to match what
the proxy will accept. The built key is validated by parsing it back with
``parse_composite_key`` before it is shown.

It combines TWO input styles in one run:
  1. The "half key set" JSON produced by tools/login.py (``--json``) or the
     browser script tools/extract_notion_info.js:
         token_v2, space_id, user_id, space_view_id, user_name, user_email
  2. The two fields that can NOT be auto-extracted, typed in normally:
         it = integration token (ntn_...)  -- for system-prompt -> instructions page
         cp = context_page_id              -- the AI Instructions page id
     cp is normalized to canonical dashed-UUID form via the proxy's own
     ``normalize_page_id`` (the proxy also self-normalizes, so any accepted form
     works -- dashed, dashless, or a full notion.so URL).

Usage:
    python tools/build_key.py                    # fully interactive
    python tools/build_key.py --json acct.json   # load half-set from a file
    python tools/login.py --json | python tools/build_key.py --json -
    python tools/build_key.py --name "acct (work)" --save   # also store the key
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Optional

# Make both the project package AND this tools/ dir importable, whether run as
# `python tools/build_key.py` or `python -m tools.build_key` from the repo root.
_TOOLS_DIR = pathlib.Path(__file__).resolve().parent
_PROJECT_ROOT = _TOOLS_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_TOOLS_DIR))

from notionai2api.auth.credentials import (  # noqa: E402
    AccountCredential,
    CredentialError,
    TOKEN_PREFIXES,
    format_composite_key,
    parse_composite_key,
)
from notionai2api.config import normalize_page_id  # noqa: E402

try:  # keystore is optional; --save just won't work without it
    import keystore  # noqa: E402
except Exception:  # pragma: no cover - defensive
    keystore = None  # type: ignore


def _load_json_arg(path: str) -> dict:
    """Load the half-key-set JSON from a file path, or stdin when path == '-'."""
    if path == "-":
        data = sys.stdin.read()
    else:
        data = pathlib.Path(path).expanduser().read_text(encoding="utf-8")
    obj = json.loads(data)
    if not isinstance(obj, dict):
        raise SystemExit("extraction JSON must be a JSON object")
    return obj


def _read_json_interactive() -> dict:
    """Let the user paste the extraction JSON, or skip to type fields manually."""
    print("Paste the extraction JSON (from login.py / the browser script).")
    print("Finish with an empty line -- or just press Enter now to type fields "
          "manually:")
    lines: list = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "":
            if not lines:
                return {}  # skipped -> manual entry
            break
        lines.append(line)
        # Opportunistic parse: return as soon as the buffer is valid JSON
        # (handles both single-line and multi-line pasted objects).
        try:
            obj = json.loads("\n".join(lines))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    blob = "\n".join(lines).strip()
    if not blob:
        return {}
    try:
        obj = json.loads(blob)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"could not parse pasted JSON: {exc}")
    if not isinstance(obj, dict):
        raise SystemExit("extraction JSON must be a JSON object")
    return obj


def _prompt(label: str, current: Optional[str] = None,
            required: bool = False) -> Optional[str]:
    """Prompt for one field; Enter keeps `current` (or skips when optional)."""
    suffix = f" [{current}]" if current else ""
    while True:
        raw = input(f"{label}{suffix}: ").strip()
        if not raw:
            if current:
                return current
            if not required:
                return None
            print("  (required)")
            continue
        return raw


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description="Build a notion.ai2api composite API key")
    ap.add_argument("--json", help="path to extraction JSON ('-' for stdin)")
    ap.add_argument("--name", help="account name to save under (implies --save)")
    ap.add_argument("--save", action="store_true", help="save the result to the key store")
    ap.add_argument("--prompt-all", action="store_true",
                    help="re-prompt for every field even when it is already "
                         "present in the extraction JSON")
    args = ap.parse_args(list(argv) if argv is not None else None)

    interactive = sys.stdin.isatty()

    base: dict = {}
    if args.json:
        base = _load_json_arg(args.json)
    elif interactive:
        base = _read_json_interactive()

    def g(key: str) -> Optional[str]:
        v = base.get(key)
        if v is None:
            return None
        v = str(v).strip()
        return v or None

    def fill(label: str, key: str, required: bool = False) -> Optional[str]:
        cur = g(key)
        # If the value already came from the extraction JSON, accept it as-is --
        # no need to make the user press Enter through every prefilled field.
        # Pass --prompt-all to force prompting for everything.
        if cur and not args.prompt_all:
            return cur
        if interactive:
            return _prompt(label, current=cur, required=required)
        if required and not cur:
            raise SystemExit(f"missing required field: {key}")
        return cur

    def will_prompt(*keys: str) -> bool:
        """True only if we'd actually prompt for this field (interactive AND it's
        missing from the JSON, OR --prompt-all). Used to hide empty headers."""
        if not interactive:
            return False
        if args.prompt_all:
            return True
        return not any(g(k) for k in keys)

    def fill_persona(label: str, *keys: str) -> Optional[str]:
        """Like fill(), but a field can arrive under either of two JSON keys
        (e.g. integration_token/it). Present-in-JSON values are used as-is."""
        cur = next((g(k) for k in keys if g(k)), None)
        if cur and not args.prompt_all:
            return cur
        if interactive:
            return _prompt(label, current=cur)
        return cur

    if base:
        loaded = [k for k in ("token_v2", "space_id", "user_id", "space_view_id",
                              "user_name", "user_email") if g(k)]
        if g("integration_token") or g("it"):
            loaded.append("it")
        if g("context_page_id") or g("cp"):
            loaded.append("cp")
        if loaded:
            print("\nLoaded from JSON (used as-is): " + ", ".join(loaded))
            if not args.prompt_all:
                print("(fields already in the JSON are kept as-is; only missing "
                      "fields are prompted. Use --prompt-all to edit everything.)")

    if will_prompt("token_v2") or will_prompt("space_id") or will_prompt("user_id"):
        print("\n-- Required --")
    token_v2 = fill("token_v2", "token_v2", required=True)
    space_id = fill("space_id", "space_id", required=True)
    user_id = fill("user_id", "user_id", required=True)

    if (will_prompt("space_view_id") or will_prompt("user_name")
            or will_prompt("user_email")):
        print("\n-- Optional (from extraction; Enter to keep/skip) --")
    space_view_id = fill("space_view_id (sv=)", "space_view_id")
    user_name = fill("user_name (un=)", "user_name")
    user_email = fill("user_email (ue=)", "user_email")

    if will_prompt("integration_token", "it") or will_prompt("context_page_id", "cp"):
        print("\n-- Persona fields (typed manually; needed only for "
              "system-prompt support) --")
    integration_token = fill_persona("integration token it= (ntn_...)",
                                     "integration_token", "it")
    context_page_id = fill_persona("context_page_id cp= (page id or URL)",
                                   "context_page_id", "cp")

    # Validate the token generation early with a clear, actionable message.
    if not token_v2 or not token_v2.startswith(TOKEN_PREFIXES):
        raise SystemExit(
            f"token_v2 must start with one of {TOKEN_PREFIXES} "
            f"(got {str(token_v2)[:6]!r}). Did you paste a placeholder instead of "
            f"the real cookie value?"
        )

    # Normalize cp= (the proxy self-normalizes too; we canonicalize for a tidy key).
    if context_page_id:
        try:
            context_page_id = normalize_page_id(context_page_id)
        except ValueError as exc:
            raise SystemExit(f"invalid context_page_id (cp=): {exc}")

    cred = AccountCredential(
        token_v2=token_v2,
        space_id=space_id,
        user_id=user_id,
        space_view_id=space_view_id,
        user_name=user_name,
        user_email=user_email,
        context_page_id=context_page_id,
        integration_token=integration_token,
    )
    composite = format_composite_key(cred)

    # Validate by parsing it back with the proxy's OWN parser (must round-trip).
    try:
        parse_composite_key(composite)
    except CredentialError as exc:
        raise SystemExit(f"built key failed validation: {exc}")

    included = ", ".join(
        lbl for lbl, val in (
            ("cp", context_page_id), ("it", integration_token),
            ("sv", space_view_id), ("un", user_name), ("ue", user_email),
        ) if val
    ) or "(required fields only)"

    print("\n" + "=" * 60)
    print("Composite API key (send as: Authorization: Bearer <key>):")
    print("=" * 60)
    print(composite)
    print("=" * 60)
    print("Optional fields included:", included)

    # Optional: save into the key store.
    do_save = bool(args.save or args.name)
    if not do_save and interactive and keystore is not None:
        do_save = input("\nSave to key store? [y/N]: ").strip().lower() in ("y", "yes")
    if do_save:
        if keystore is None:
            print("key store unavailable (keystore.py not importable); not saved",
                  file=sys.stderr)
            return 1
        # The account name defaults to the key's user_name. Only prompt if it is
        # missing (and we're interactive). An explicit --name still wins.
        name = args.name or user_name
        if name:
            print(f"Saving under account name (user_name): {name}")
        elif interactive:
            name = input("Account name to save under: ").strip()
        if not name:
            print("no name given; not saved", file=sys.stderr)
            return 1
        conn = keystore.connect()
        try:
            row_id, action = keystore.add_or_update(conn, name, composite)
        finally:
            conn.close()
        print(f"{action} in key store as #{row_id} ({name!r})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
