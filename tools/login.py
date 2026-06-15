"""notion.ai2api login helper -- extract a composite API key.

What it does
------------
1. Capture token_v2 from a real Notion session. Two modes:
     * default (automated): launch a throwaway Chrome/Edge window with remote
       debugging, wait for you to sign in, then pull the *httpOnly* token_v2
       cookie over the Chrome DevTools Protocol (CDP). httpOnly cookies are
       invisible to document.cookie, which is why a browser-console script
       cannot grab token_v2 -- CDP's Network.getCookies can.
     * --manual: you paste token_v2 yourself (copied from DevTools > Application
       > Cookies). No Chrome automation, no extra dependency.
2. Enumerate the accounts/workspaces that token can see via /api/v3/getSpaces
   and /api/v3/loadUserContent, and let you choose one.
3. Print the composite key your client sends as the OpenAI Bearer token:
       token_v2|space_id|user_id|space_view_id|user_name|user_email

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
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import webbrowser
from dataclasses import dataclass
from typing import Any, Optional, Sequence
from urllib.request import urlopen

import requests

# Make the notionai2api package importable whether run as `python tools/login.py`
# or `python -m tools.login` from the project root.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from notionai2api.auth.credentials import (  # noqa: E402
    AccountCredential,
    format_composite_key,
)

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

    def to_credential(self) -> AccountCredential:
        return AccountCredential(
            token_v2=self.token_v2,
            space_id=self.space_id,
            user_id=self.user_id,
            space_view_id=self.space_view_id or None,
            user_name=self.user_name or None,
            user_email=self.user_email or None,
        )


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


def _cdp_cookies(port: int) -> dict:
    """Pull cookies for notion.so from the debugged Chrome via CDP websocket."""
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
        ws.recv()
        ws.send(json.dumps({
            "id": 2,
            "method": "Network.getCookies",
            "params": {"urls": [BASE_URL, LOGIN_URL]},
        }))
        cookies: dict = {}
        while True:
            msg = json.loads(ws.recv())
            if msg.get("id") == 2:
                for c in msg.get("result", {}).get("cookies", []):
                    name = str(c.get("name", "")).strip()
                    if name:
                        cookies[name] = str(c.get("value", "")).strip()
                return cookies
    finally:
        ws.close()


def _capture_via_chrome(timeout_seconds: int) -> dict:
    port = _find_free_port()
    proc, profile_dir = _start_chrome(port)
    print(f"Opened Chrome on debug port {port}. Sign in to Notion in that window.")
    try:
        deadline = time.time() + timeout_seconds
        while time.time() < deadline:
            try:
                cookies = _cdp_cookies(port)
            except Exception as exc:  # pragma: no cover - timing dependent
                cookies = {}
                print(f"  (waiting for DevTools: {exc})")
            if cookies.get("token_v2"):
                print("token_v2 captured.")
                return cookies
            print("  waiting for sign-in...")
            time.sleep(5)
        raise TimeoutError("timed out waiting for token_v2")
    finally:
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
    if isinstance(raw, dict):
        inner = raw.get("value")
        if isinstance(inner, dict):
            return inner
    return raw if isinstance(raw, dict) else {}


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
                "name": str(v.get("given_name") or v.get("name") or "").strip(),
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
    args = parser.parse_args(list(argv) if argv is not None else None)

    print("=" * 60)
    print("notion.ai2api login")
    print("=" * 60)

    try:
        if args.manual:
            webbrowser.open(LOGIN_URL, new=2)
            cookies = _prompt_token()
        else:
            cookies = _capture_via_chrome(args.timeout)

        candidates = _enumerate(cookies)
        chosen = _choose(candidates)
        cred = chosen.to_credential()
        composite = format_composite_key(cred)

        if not args.no_validate:
            ok, status = _validate(cred)
            print(f"\nvalidation: {status}")
            if not ok:
                print("WARNING: the key did not validate; it may not work.")
    except KeyboardInterrupt:
        print("\naborted")
        return 130
    except Exception as exc:
        print(f"\nERROR: {exc}")
        return 1

    print("\n" + "=" * 60)
    print("Your composite API key (send as: Authorization: Bearer <key>):")
    print("=" * 60)
    print(composite)
    print("=" * 60)
    print("Keep this secret. It is your live Notion session.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
