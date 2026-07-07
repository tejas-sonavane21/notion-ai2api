"""notion.ai2api login helper -- extract a composite API key.

What it does
------------
1. Open a sign-in browser, then WAIT while you collect the two values that can't
   be auto-extracted -- it= (integration token) and cp= (context page id).
   Entering them is also the "proceed" signal. Two modes:
     * default (automated): launch a throwaway Chrome/Edge window with remote
       debugging. AFTER you enter it=/cp=, pull the *httpOnly* token_v2 cookie
       over the Chrome DevTools Protocol (CDP). Capturing token_v2 LAST means we
       get the freshest value, since signing in and opening pages can rotate it.
       httpOnly cookies are invisible to document.cookie, which is why a
       browser-console script cannot grab token_v2 -- CDP's Network.getCookies
       can. The window is closed automatically once capture finishes.
     * --manual: you paste token_v2 yourself (copied from DevTools > Application
       > Cookies). No Chrome automation, no extra dependency.
2. Enumerate the accounts/workspaces that token can see via /api/v3/getSpaces
   and /api/v3/loadUserContent, and let you choose one.
3. Print the composite key your client sends as the OpenAI Bearer token, and
   write a JSON file (named <user_name>.json) with every extracted field plus
   it=/cp= -- ready to feed straight into tools/build_key.py.

This project stores NOTHING server-side: there is no accounts.json and no
NOTION_ACCOUNTS env. The composite key *is* the credential. Keep it secret.

Ported and simplified from notion2api's login.py. Differences: outputs a single
composite key (not an accounts.json array), uses our credentials.format helper as
the single source of truth for the key format, and drops all pool/profile state.

Dependencies
------------
* requests          (in requirements.txt) -- enumeration calls
* websocket-client  (tools-only, see tools/requirements-tools.txt) -- ONLY for
  the automated CDP path; imported lazily so --manual works without it.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import webbrowser
from dataclasses import dataclass
from typing import Any, Optional, Sequence
from urllib.parse import unquote
from urllib.request import urlopen

import requests

# Make the notionai2api package importable whether run as `python tools/login.py`
# or `python -m tools.login` from the project root.
_TOOLS_DIR = pathlib.Path(__file__).resolve().parent
_PROJECT_ROOT = _TOOLS_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))
from notionai2api.auth.credentials import (  # noqa: E402
    AccountCredential,
    TOKEN_PREFIXES,
    format_composite_key,
)
from notionai2api.config import normalize_page_id  # noqa: E402

BASE_URL = "https://www.notion.so"
LOGIN_URL = "https://www.notion.so/login"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/145.0.0.0 Safari/537.36"
)
DEFAULT_DEBUG_PORT = 9222
DEFAULT_LOGIN_TIMEOUT = 300


@dataclass
class Candidate:
    token_v2: str
    space_id: str
    user_id: str
    space_view_id: str
    user_name: str
    user_email: str
    space_name: str = ""

    def to_credential(self, *, integration_token: Optional[str] = None,
                      context_page_id: Optional[str] = None) -> AccountCredential:
        return AccountCredential(
            token_v2=self.token_v2,
            space_id=self.space_id,
            user_id=self.user_id,
            space_view_id=self.space_view_id or None,
            user_name=self.user_name or None,
            user_email=self.user_email or None,
            context_page_id=context_page_id or None,
            integration_token=integration_token or None,
        )


def _extraction_json(chosen: "Candidate", integration_token: Optional[str] = None,
                     context_page_id: Optional[str] = None) -> str:
    """The full account key set login extracts.

    Includes the auto-captured account fields PLUS the manually collected it=
    (integration_token) and cp= (context_page_id). The shape matches
    tools/extract_notion_info.js and is consumed directly by tools/build_key.py;
    build_key still lets you add/override it=/cp= if either is left blank here.
    """
    return json.dumps({
        "token_v2": chosen.token_v2,
        "space_id": chosen.space_id,
        "user_id": chosen.user_id,
        "space_view_id": chosen.space_view_id,
        "user_name": chosen.user_name,
        "user_email": chosen.user_email,
        "integration_token": integration_token or "",
        "context_page_id": context_page_id or "",
    }, indent=2)


def _save_to_keystore(chosen: "Candidate", integration_token: Optional[str],
                      context_page_id: Optional[str], db_name: str) -> bool:
    """Store the extracted key straight into keys.db by TRIGGERING build_key.py
    exactly as a manual ``build_key.py --json <file> --save`` run would.

    build_key.py stays the single source of truth for key formatting, round-trip
    validation, and the keystore write. We hand it the same extraction JSON we'd
    otherwise save to disk -- via a TEMP file that is always deleted afterward
    (it holds live secrets), whether the store succeeds or fails.

    Runs build_key.py non-interactively (stdin = DEVNULL) so it never re-prompts
    for skipped it=/cp= fields; missing optionals simply stay unset.

    Returns True only if the key was stored; False (with a warning) otherwise, so
    the caller can fall back to writing a normal JSON file.
    """
    tmp_path: Optional[pathlib.Path] = None
    try:
        fd, tmp = tempfile.mkstemp(prefix="notion_acct_", suffix=".json")
        tmp_path = pathlib.Path(tmp)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(_extraction_json(chosen, integration_token, context_page_id))
        cmd = [sys.executable, str(_TOOLS_DIR / "build_key.py"),
               "--json", str(tmp_path), "--save", "--name", db_name]
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True)
        if proc.stdout:
            print(proc.stdout.rstrip())
        if proc.returncode != 0:
            if proc.stderr:
                print(proc.stderr.rstrip(), file=sys.stderr)
            print(f"\nWARNING: could not store the key in keys.db "
                  f"(build_key.py exit {proc.returncode}). "
                  f"Falling back to writing a JSON file.", file=sys.stderr)
            return False
        return True
    except Exception as exc:  # pragma: no cover - defensive
        print(f"\nWARNING: key-store step failed ({exc}). "
              f"Falling back to writing a JSON file.", file=sys.stderr)
        return False
    finally:
        # The temp JSON held live secrets (token_v2, it=) -- always remove it.
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _safe_filename(name: str) -> str:
    """Turn a user_name into a safe, cross-platform .json filename stem.

    Strips characters that are illegal in Windows/Unix filenames and trailing
    dots/spaces (which Windows rejects). Falls back to 'account' if empty.
    """
    name = (name or "").strip()
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)  # illegal fs chars
    name = name.strip(". ")
    return name or "account"


# --------------------------------------------------------------------------- #
# token_v2 capture
# --------------------------------------------------------------------------- #
def _prompt_token() -> dict:
    print("\nSign in at", LOGIN_URL)
    print("Then: DevTools (F12) > Application > Cookies > copy the token_v2 value.")
    token = input("\nPaste token_v2: ").strip()
    if not token:
        raise ValueError("token_v2 is required")
    return {"token_v2": token}


def _find_free_port(start: int = DEFAULT_DEBUG_PORT, end: int = DEFAULT_DEBUG_PORT + 20) -> int:
    for port in range(start, end + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("no free debugging port found")


def _get_json(url: str, timeout: int = 2) -> Any:
    with urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8", errors="replace"))


def _find_chrome() -> Optional[str]:
    env_path = os.getenv("CHROME_PATH")
    if env_path and pathlib.Path(env_path).expanduser().exists():
        return str(pathlib.Path(env_path).expanduser())
    for name in ("chrome", "google-chrome", "google-chrome-stable", "chrome.exe",
                 "msedge", "msedge.exe"):
        resolved = shutil.which(name)
        if resolved:
            return resolved
    for root in (os.getenv("PROGRAMFILES"), os.getenv("PROGRAMFILES(X86)"),
                 os.getenv("LOCALAPPDATA")):
        if not root:
            continue
        for suffix in (r"Google\Chrome\Application\chrome.exe",
                       r"Microsoft\Edge\Application\msedge.exe"):
            candidate = pathlib.Path(root) / suffix
            if candidate.exists():
                return str(candidate)
    return None


def _start_chrome(port: int):
    chrome = _find_chrome()
    if not chrome:
        raise FileNotFoundError(
            "Chrome/Edge not found. Set CHROME_PATH, or use --manual."
        )
    profile_dir = pathlib.Path(tempfile.mkdtemp(prefix="notionai2api-chrome-"))
    args = [
        chrome,
        f"--remote-debugging-port={port}",
        "--remote-allow-origins=*",
        f"--user-data-dir={profile_dir}",
        "--no-first-run",
        "--no-default-browser-check",
        "--new-window",
        LOGIN_URL,
    ]
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return proc, profile_dir


def _collect_cookies(cookie_objs, cookies: dict, token_candidates: list) -> None:
    """Merge CDP cookie objects into `cookies`; gather every token_v2 value seen."""
    for c in cookie_objs or []:
        name = str(c.get("name", "")).strip()
        value = str(c.get("value", "")).strip()
        if not name or not value:
            continue
        if name == "token_v2":
            # Chrome stores the cookie URL-encoded (the value comes back as
            # ``v03%3A...``; ``%3A`` is ':'). Decode it so the stored/printed
            # token is the real ``v03:...`` value the proxy expects -- and so the
            # TOKEN_PREFIXES check below actually matches.
            value = unquote(value)
            token_candidates.append(value)
        # First non-empty value for a name wins; token_v2 is resolved separately
        # from token_candidates below so a prefix-valid value is preferred.
        cookies.setdefault(name, value)


def _cdp_cookies(port: int) -> dict:
    """Pull cookies for notion.so from the debugged Chrome via CDP websocket.

    The session cookie is still named ``token_v2`` even though its value is now a
    v3-generation token (it begins with ``v03:`` instead of ``v02:``). It is
    httpOnly, so a page script (document.cookie) cannot read it -- CDP can. We
    query BOTH ``Network.getCookies`` (scoped to the notion.so URLs) AND
    ``Network.getAllCookies`` (every cookie in the browser) and merge them,
    because the token cookie can be scoped to ``.notion.so`` rather than the exact
    ``www.notion.so`` URL -- in which case the URL-scoped call alone can miss it.
    When several ``token_v2`` values exist we prefer one whose prefix matches a
    known generation (v02:/v03:).
    """
    from websocket import create_connection  # lazy: tools-only dependency

    targets = _get_json(f"http://127.0.0.1:{port}/json/list")
    items = targets if isinstance(targets, list) else []
    target = next((t for t in items if "notion.so" in str(t.get("url", ""))), None)
    target = target or (items[0] if items else None)
    if not target or not target.get("webSocketDebuggerUrl"):
        raise RuntimeError("Chrome debugging target not ready")

    ws = create_connection(target["webSocketDebuggerUrl"], timeout=5)
    try:
        ws.send(json.dumps({"id": 1, "method": "Network.enable"}))
        ws.send(json.dumps({
            "id": 2,
            "method": "Network.getCookies",
            "params": {"urls": [BASE_URL, LOGIN_URL]},
        }))
        ws.send(json.dumps({"id": 3, "method": "Network.getAllCookies"}))

        cookies: dict = {}
        token_candidates: list = []
        seen_ids: set = set()
        deadline = time.time() + 10
        # Read until both cookie responses (ids 2 and 3) have arrived.
        while {2, 3} - seen_ids and time.time() < deadline:
            msg = json.loads(ws.recv())
            mid = msg.get("id")
            if mid in (2, 3):
                seen_ids.add(mid)
                _collect_cookies(
                    msg.get("result", {}).get("cookies", []),
                    cookies, token_candidates,
                )

        # Resolve token_v2: prefer a value with a known generation prefix.
        valid = [t for t in token_candidates if t.startswith(TOKEN_PREFIXES)]
        if valid:
            cookies["token_v2"] = valid[0]
        elif token_candidates:
            cookies["token_v2"] = token_candidates[0]
        return cookies
    finally:
        ws.close()


def _prompt_persona_fields() -> tuple[Optional[str], Optional[str]]:
    """Collect it=/cp= from the user. This is ALSO the 'proceed' signal.

    We intentionally gather these BEFORE capturing token_v2: signing in and
    opening pages (Settings > Connections for the ntn_ token, the AI Instructions
    page for cp=) can rotate/refresh token_v2. By waiting until the user has
    finished here, we capture the freshest token_v2 right at the end.
    """
    print("\n" + "-" * 60)
    print("In the OPEN browser window, sign in and collect:")
    print("  it = your integration token  (Settings > Connections; ntn_...)")
    print("  cp = the context page id     (the AI Instructions page; id or URL)")
    print("Enter both below to continue. Press Enter to skip an optional one --")
    print("either way, token_v2 is captured AFTER you finish here (so it's fresh).")
    print("-" * 60)
    integration_token = input("\nintegration token it= (ntn_...): ").strip() or None
    context_page_id = input("context_page_id cp= (page id or URL): ").strip() or None
    return integration_token, context_page_id


def _launch_browser_for_login() -> tuple[Any, pathlib.Path, int]:
    port = _find_free_port()
    proc, profile_dir = _start_chrome(port)
    print(f"Opened Chrome on debug port {port}. Sign in to Notion in that window.")
    return proc, profile_dir, port


def _capture_token_via_cdp(port: int, timeout_seconds: int) -> dict:
    """Poll CDP for the (now-latest) token_v2.

    Called only AFTER the user has finished collecting it=/cp=, so the captured
    token is as fresh as possible.
    """
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        try:
            cookies = _cdp_cookies(port)
        except Exception as exc:  # pragma: no cover - timing dependent
            cookies = {}
            print(f"  (waiting for DevTools: {exc})")
        if cookies.get("token_v2"):
            print("token_v2 captured (latest).")
            return cookies
        print("  capturing token (make sure you are signed in)...")
        time.sleep(2)
    raise TimeoutError("timed out waiting for token_v2")


def _close_browser(proc: Any, profile_dir: pathlib.Path) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
    shutil.rmtree(profile_dir, ignore_errors=True)


# --------------------------------------------------------------------------- #
# account enumeration
# --------------------------------------------------------------------------- #
def _session(cookies: dict) -> requests.Session:
    session = requests.Session()
    cookie_header = "; ".join(f"{k}={v}" for k, v in cookies.items() if v)
    session.headers.update({
        "Origin": BASE_URL,
        "Referer": BASE_URL,
        "User-Agent": USER_AGENT,
        "Content-Type": "application/json",
        "Cookie": cookie_header,
    })
    for name, value in cookies.items():
        if value:
            session.cookies.set(name, value, domain="www.notion.so", path="/")
    return session


def _unwrap(raw: Any) -> dict:
    """Return the inner fields of a Notion record, regardless of wrap depth.

    Notion record pointers have shifted shape over time. Older endpoints return
    ``{"value": {...fields...}, "role": ...}`` (single wrap), while the current
    API double-wraps as ``{"value": {"value": {...fields...}, "role": ...}}``.
    The previous single-level unwrap returned the *outer* ``value`` on the new
    format, so the record keys (ids) were readable but every inner field
    (name/email/space_id on space_view) came back empty. This mirrors the
    ``n.value?.value || n.value || n`` logic in tools/extract_notion_info.js and
    handles both shapes.
    """
    if not isinstance(raw, dict):
        return {}
    inner = raw.get("value", raw)
    if isinstance(inner, dict) and isinstance(inner.get("value"), dict):
        inner = inner["value"]
    return inner if isinstance(inner, dict) else {}


def _post(session: requests.Session, path: str) -> dict:
    resp = session.post(f"{BASE_URL}/api/v3{path}", json={}, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    return payload if isinstance(payload, dict) else {}


def _enumerate(cookies: dict) -> list[Candidate]:
    token_v2 = cookies.get("token_v2", "").strip()
    if not token_v2:
        raise ValueError("no token_v2 to enumerate with")
    active_user = cookies.get("notion_user_id", "").strip()
    session = _session(cookies)

    users: dict[str, dict] = {}
    spaces: dict[str, dict] = {}
    space_views: dict[str, str] = {}

    def collect(record_map: dict) -> None:
        for uid, raw in (record_map.get("notion_user") or {}).items():
            v = _unwrap(raw)
            users.setdefault(uid, {
                "name": str(v.get("given_name") or v.get("name")
                            or v.get("family_name") or "").strip(),
                "email": str(v.get("email") or "").strip(),
            })
        for sid, raw in (record_map.get("space") or {}).items():
            v = _unwrap(raw)
            spaces.setdefault(sid, {"name": str(v.get("name") or "").strip()})
        for svid, raw in (record_map.get("space_view") or {}).items():
            v = _unwrap(raw)
            sid = str(v.get("space_id") or "").strip()
            if sid:
                space_views.setdefault(sid, svid)

    try:
        get_spaces = _post(session, "/getSpaces")
        for per_user in get_spaces.values():
            if isinstance(per_user, dict):
                collect(per_user)
    except Exception as exc:
        print(f"  getSpaces failed ({exc}); relying on loadUserContent")

    collect(_post(session, "/loadUserContent").get("recordMap", {}))

    if not users:
        raise ValueError("no users returned -- token may be invalid/expired")
    if not spaces:
        raise ValueError("no workspaces returned -- token may be invalid/expired")

    candidates: list[Candidate] = []
    for uid, u in users.items():
        for sid, s in spaces.items():
            candidates.append(Candidate(
                token_v2=token_v2,
                space_id=sid,
                user_id=uid,
                space_view_id=space_views.get(sid, ""),
                user_name=u["name"],
                user_email=u["email"],
                space_name=s["name"],
            ))
    # Prefer the active cookie user, then richer records.
    candidates.sort(key=lambda c: (
        c.user_id == active_user,
        bool(c.space_view_id),
        bool(c.user_email),
    ), reverse=True)
    return candidates


def _choose(candidates: list[Candidate]) -> Candidate:
    if len(candidates) == 1:
        return candidates[0]
    print("\nMultiple account/workspace combinations found:")
    for i, c in enumerate(candidates, 1):
        label = c.user_name or c.user_id[:8]
        if c.user_email:
            label += f" <{c.user_email}>"
        space = c.space_name or c.space_id[:8]
        print(f"  [{i}] {label}  |  workspace: {space}")
    while True:
        choice = input(f"Select 1-{len(candidates)}: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(candidates):
            return candidates[int(choice) - 1]
        print("invalid selection")


def _validate(cred: AccountCredential) -> tuple[bool, str]:
    session = _session({"token_v2": cred.token_v2, "notion_user_id": cred.user_id})
    try:
        resp = session.post(f"{BASE_URL}/api/v3/loadUserContent", json={}, timeout=30)
        if resp.status_code != 200:
            return False, f"HTTP {resp.status_code}"
        body = resp.json()
        if not isinstance(body.get("recordMap"), dict):
            return False, "unexpected response"
        return True, "token valid"
    except Exception as exc:
        return False, str(exc)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="notion.ai2api login helper")
    parser.add_argument("--manual", action="store_true",
                        help="paste token_v2 instead of launching Chrome")
    parser.add_argument("--timeout", type=int, default=DEFAULT_LOGIN_TIMEOUT,
                        help="seconds to wait for browser sign-in")
    parser.add_argument("--no-validate", action="store_true",
                        help="skip the loadUserContent validation call")
    parser.add_argument("--json", action="store_true",
                        help="print ONLY the extracted fields as JSON (the "
                             "'half key set' to feed into build_key.py); "
                             "decorative output goes to stderr")
    parser.add_argument("--out",
                        help="exact path to write the extracted account JSON to "
                             "(overrides the auto <user_name>.json name)")
    parser.add_argument("--out-dir",
                        help="directory to write <user_name>.json into "
                             "(default: current directory)")
    parser.add_argument("--no-save-json", action="store_true",
                        help="do not write the extracted account JSON to a file")
    parser.add_argument("--save-db", action="store_true",
                        help="store the extracted key straight into keys.db (by "
                             "triggering build_key.py); on success NO JSON file "
                             "is written (the temp one is deleted)")
    parser.add_argument("--db-name",
                        help="account name to store under in keys.db "
                             "(default: the extracted user_name)")
    args = parser.parse_args(list(argv) if argv is not None else None)

    print("=" * 60)
    print("notion.ai2api login")
    print("=" * 60)

    integration_token: Optional[str] = None
    context_page_id: Optional[str] = None
    try:
        if args.manual:
            webbrowser.open(LOGIN_URL, new=2)
            # Collect it=/cp= first, then paste the token.
            integration_token, context_page_id = _prompt_persona_fields()
            cookies = _prompt_token()
        else:
            proc, profile_dir, port = _launch_browser_for_login()
            try:
                # 1) Wait while the user collects it=/cp= (the 'proceed' signal).
                integration_token, context_page_id = _prompt_persona_fields()
                # 2) NOW grab the freshest token_v2 + account data.
                print("\nCapturing your latest token_v2 and account data...")
                cookies = _capture_token_via_cdp(port, args.timeout)
            finally:
                # 3) Done with the browser -- close it ourselves.
                _close_browser(proc, profile_dir)

        # Normalize cp= for a tidy key/JSON (the proxy self-normalizes too).
        if context_page_id:
            try:
                context_page_id = normalize_page_id(context_page_id)
            except ValueError:
                pass  # keep raw value; proxy will normalize at request time

        candidates = _enumerate(cookies)
        chosen = _choose(candidates)
        cred = chosen.to_credential(integration_token=integration_token,
                                    context_page_id=context_page_id)
        composite = format_composite_key(cred)

        if not args.no_validate:
            ok, status = _validate(cred)
            out = sys.stderr if args.json else sys.stdout
            print(f"\nvalidation: {status}", file=out)
            if not ok:
                print("WARNING: the key did not validate; it may not work.",
                      file=out)
    except KeyboardInterrupt:
        print("\naborted")
        return 130
    except Exception as exc:
        print(f"\nERROR: {exc}")
        return 1

    # Preferred path: store the key straight into keys.db via build_key.py. On
    # success no JSON file is written (the temp one used to feed build_key.py is
    # deleted). On failure we fall back to writing a JSON file below.
    saved_to_db = False
    if args.save_db:
        db_name = args.db_name or chosen.user_name or chosen.user_id
        saved_to_db = _save_to_keystore(
            chosen, integration_token, context_page_id, db_name)

    # Auto-save the extracted account JSON to a file named after user_name, so it
    # can be passed straight to build_key.py (python tools/build_key.py --json X).
    if not saved_to_db and not args.no_save_json:
        if args.out:
            out_path = pathlib.Path(args.out).expanduser()
        else:
            base_dir = (pathlib.Path(args.out_dir).expanduser()
                        if args.out_dir else pathlib.Path.cwd())
            out_path = base_dir / (_safe_filename(chosen.user_name
                                                  or chosen.user_id) + ".json")
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                _extraction_json(chosen, integration_token, context_page_id),
                encoding="utf-8")
            note = sys.stderr if args.json else sys.stdout
            print(f"\nSaved extracted account JSON to: {out_path}", file=note)
            print(f"Next:  python tools/build_key.py --json \"{out_path}\"",
                  file=note)
        except OSError as exc:
            print(f"\nWARNING: could not write JSON file ({exc}).", file=sys.stderr)

    if args.json:
        # Machine-readable: ONLY the extracted account JSON on stdout, so it can
        # be piped straight into build_key.py.
        print(_extraction_json(chosen, integration_token, context_page_id))
        return 0

    print("\n" + "=" * 60)
    print("Your composite API key (send as: Authorization: Bearer <key>):")
    print("=" * 60)
    print(composite)
    print("=" * 60)
    print("Keep this secret. It is your live Notion session.")
    has_persona = bool(integration_token and context_page_id)
    if has_persona:
        print("\nThis key includes it= and cp=, so it is a COMPLETE key set "
              "(system-prompt support enabled).")
    suffix = "" if has_persona else " (it=/cp= blank; add them via build_key.py)"
    print("\nExtracted account JSON" + suffix + ":")
    print(_extraction_json(chosen, integration_token, context_page_id))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
