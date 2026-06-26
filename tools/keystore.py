"""Local key store for notion.ai2api composite API keys (SQLite-backed CRUD).

A tiny store so you can save, list, update, and delete the composite Bearer keys
you build (one per account/workspace). Two core fields, exactly as requested:

    name     -- a human label for the account the key belongs to (UNIQUE)
    api_key  -- the composite key string (the OpenAI Bearer token)

Why SQLite over a JSON file: atomic writes, a UNIQUE constraint on ``name`` (so
update/delete are unambiguous), and safe concurrent access -- all from the Python
standard library, with no extra dependency.

Security: this DB holds live Notion session tokens. By default it lives inside
the project at ``<project-root>/keys/keys.db`` with private permissions (dir
0700 / file 0600). The ``keys/`` folder is git-ignored, so the database is never
committed to GitHub. Override the location with ``--db`` or the
``NOTIONAI2API_KEYSTORE`` environment variable.

Usable two ways:
    * CLI:
        python tools/keystore.py add    --name "acct (work)"   # key via prompt
        python tools/keystore.py list
        python tools/keystore.py get    --name "acct (work)" --reveal
        python tools/keystore.py update --name "acct (work)" --new-name "..."
        python tools/keystore.py delete --name "acct (work)"
    * import (used by build_key.py):
        import keystore
        conn = keystore.connect()
        keystore.add_or_update(conn, name, api_key)
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sqlite3
import sys
from datetime import datetime, timezone
from typing import List, Optional

ENV_DB = "NOTIONAI2API_KEYSTORE"
# Keep the key store INSIDE the project, in a git-ignored ``keys/`` folder, so it
# is never committed to GitHub (the folder is also excluded from project zips).
# keystore.py lives in ``<project-root>/tools/``, so the root is its parent's parent.
_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_DB = _PROJECT_ROOT / "keys" / "keys.db"


class KeyStoreError(RuntimeError):
    """Raised on invalid key-store operations (duplicate name, missing row...)."""


def get_db_path(override: Optional[str] = None) -> pathlib.Path:
    """Resolve the DB path: explicit override > env var > default home location."""
    if override:
        return pathlib.Path(override).expanduser()
    env = os.getenv(ENV_DB)
    if env:
        return pathlib.Path(env).expanduser()
    return DEFAULT_DB


def connect(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Open (creating if needed) the key store, with private file permissions."""
    path = get_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    existed = path.exists()
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    _init_schema(conn)
    if not existed:
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    return conn


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS keys (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            name       TEXT NOT NULL UNIQUE,
            api_key    TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# CRUD
# --------------------------------------------------------------------------- #
def add(conn: sqlite3.Connection, name: str, api_key: str) -> int:
    """Create a new key row. Raises KeyStoreError if `name` already exists."""
    name = (name or "").strip()
    api_key = (api_key or "").strip()
    if not name:
        raise KeyStoreError("name is required")
    if not api_key:
        raise KeyStoreError("api_key is required")
    now = _now()
    try:
        cur = conn.execute(
            "INSERT INTO keys (name, api_key, created_at, updated_at) "
            "VALUES (?, ?, ?, ?)",
            (name, api_key, now, now),
        )
        conn.commit()
    except sqlite3.IntegrityError as exc:
        raise KeyStoreError(
            f"a key named {name!r} already exists (use update, or pick another name)"
        ) from exc
    return int(cur.lastrowid)


def add_or_update(conn: sqlite3.Connection, name: str, api_key: str) -> tuple:
    """Upsert by name. Returns (row_id, 'added'|'updated')."""
    name = (name or "").strip()
    api_key = (api_key or "").strip()
    if not name:
        raise KeyStoreError("name is required")
    if not api_key:
        raise KeyStoreError("api_key is required")
    existing = get(conn, name=name)
    if existing is None:
        return add(conn, name, api_key), "added"
    conn.execute(
        "UPDATE keys SET api_key = ?, updated_at = ? WHERE id = ?",
        (api_key, _now(), existing["id"]),
    )
    conn.commit()
    return int(existing["id"]), "updated"


def list_keys(conn: sqlite3.Connection) -> List[sqlite3.Row]:
    return list(conn.execute(
        "SELECT id, name, api_key, created_at, updated_at FROM keys ORDER BY name"
    ))


def get(conn: sqlite3.Connection, *, name: Optional[str] = None,
        key_id: Optional[int] = None) -> Optional[sqlite3.Row]:
    if name is not None:
        return conn.execute(
            "SELECT id, name, api_key, created_at, updated_at FROM keys WHERE name = ?",
            (name.strip(),),
        ).fetchone()
    if key_id is not None:
        return conn.execute(
            "SELECT id, name, api_key, created_at, updated_at FROM keys WHERE id = ?",
            (int(key_id),),
        ).fetchone()
    raise KeyStoreError("get() requires name or key_id")


def update(conn: sqlite3.Connection, *, name: Optional[str] = None,
           key_id: Optional[int] = None, new_name: Optional[str] = None,
           api_key: Optional[str] = None) -> int:
    row = get(conn, name=name, key_id=key_id)
    if row is None:
        raise KeyStoreError("no matching key to update")
    sets: List[str] = []
    params: List[str] = []
    if new_name is not None and new_name.strip():
        sets.append("name = ?")
        params.append(new_name.strip())
    if api_key is not None and api_key.strip():
        sets.append("api_key = ?")
        params.append(api_key.strip())
    if not sets:
        raise KeyStoreError("nothing to update (pass --new-name and/or --key)")
    sets.append("updated_at = ?")
    params.append(_now())
    params.append(row["id"])
    try:
        conn.execute(f"UPDATE keys SET {', '.join(sets)} WHERE id = ?", params)
        conn.commit()
    except sqlite3.IntegrityError as exc:
        raise KeyStoreError(f"name {new_name!r} already in use") from exc
    return int(row["id"])


def delete(conn: sqlite3.Connection, *, name: Optional[str] = None,
           key_id: Optional[int] = None) -> int:
    row = get(conn, name=name, key_id=key_id)
    if row is None:
        raise KeyStoreError("no matching key to delete")
    conn.execute("DELETE FROM keys WHERE id = ?", (row["id"],))
    conn.commit()
    return int(row["id"])


def mask(key: str) -> str:
    """Short, non-secret preview of a key for listings."""
    if len(key) <= 14:
        return "*" * len(key)
    return f"{key[:8]}\u2026{key[-6:]} ({len(key)} chars)"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _cmd_add(conn, args) -> int:
    api_key = args.key or input("Paste composite API key: ").strip()
    new_id = add(conn, args.name, api_key)
    print(f"added key #{new_id} for {args.name!r}")
    return 0


def _cmd_list(conn, args) -> int:
    rows = list_keys(conn)
    if not rows:
        print("(no keys stored)")
        return 0
    for r in rows:
        shown = r["api_key"] if args.reveal else mask(r["api_key"])
        print(f"#{r['id']:<3} {r['name']}")
        print(f"     key:     {shown}")
        print(f"     updated: {r['updated_at']}")
    return 0


def _cmd_get(conn, args) -> int:
    row = get(conn, name=args.name, key_id=args.id)
    if row is None:
        print("not found", file=sys.stderr)
        return 1
    print(row["api_key"] if args.reveal else mask(row["api_key"]))
    return 0


def _cmd_update(conn, args) -> int:
    api_key = args.key
    if args.prompt_key:
        api_key = input("Paste new composite API key: ").strip()
    update(conn, name=args.name, key_id=args.id,
           new_name=args.new_name, api_key=api_key)
    print("updated")
    return 0


def _cmd_delete(conn, args) -> int:
    delete(conn, name=args.name, key_id=args.id)
    print("deleted")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="notion.ai2api composite-key store (SQLite CRUD)")
    ap.add_argument("--db", help=f"key store path (default: {DEFAULT_DB} or ${ENV_DB})")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_add = sub.add_parser("add", help="add a new key")
    p_add.add_argument("--name", required=True)
    p_add.add_argument("--key", help="composite key (omit to be prompted)")
    p_add.set_defaults(func=_cmd_add)

    p_list = sub.add_parser("list", help="list stored keys (masked unless --reveal)")
    p_list.add_argument("--reveal", action="store_true")
    p_list.set_defaults(func=_cmd_list)

    p_get = sub.add_parser("get", help="print one key")
    g = p_get.add_mutually_exclusive_group(required=True)
    g.add_argument("--name")
    g.add_argument("--id", type=int)
    p_get.add_argument("--reveal", action="store_true")
    p_get.set_defaults(func=_cmd_get)

    p_upd = sub.add_parser("update", help="rename a key and/or replace its value")
    gu = p_upd.add_mutually_exclusive_group(required=True)
    gu.add_argument("--name")
    gu.add_argument("--id", type=int)
    p_upd.add_argument("--new-name")
    p_upd.add_argument("--key", help="new composite key value")
    p_upd.add_argument("--prompt-key", action="store_true",
                       help="prompt for the new key value")
    p_upd.set_defaults(func=_cmd_update)

    p_del = sub.add_parser("delete", help="delete a key")
    gd = p_del.add_mutually_exclusive_group(required=True)
    gd.add_argument("--name")
    gd.add_argument("--id", type=int)
    p_del.set_defaults(func=_cmd_delete)

    args = ap.parse_args(list(argv) if argv is not None else None)
    conn = connect(args.db)
    try:
        return int(args.func(conn, args) or 0)
    except KeyStoreError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
