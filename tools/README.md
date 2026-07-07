# tools/ — local account & key utilities

This folder is an **independent, local-only toolkit** for turning a Notion login
into a proxy **composite API key** and managing those keys. It is **not part of
the runtime proxy** and is not needed to serve requests — the server never
imports anything from here. When you deploy the Docker/Back4App build, this whole
folder is excluded (see the repo `.dockerignore`).

Everything here uses the **Python standard library only** (`sqlite3`, `urllib`,
`subprocess`, `tempfile`) plus, for `login.py`, a couple of small helpers listed
in `requirements-tools.txt`. Nothing here talks to the proxy; it only prepares
the credentials you then hand to the proxy as a Bearer token.

> Heads-up: capturing `token_v2` and driving Notion's internal endpoints is the
> same higher-risk territory the main README/DEPLOY notes call out. Keep the
> generated keys secret — a composite key embeds a live Notion session.

---

## The composite key these tools build

All roads lead to one string you paste as the OpenAI `Authorization: Bearer`
token:

```
token_v2|space_id|user_id[|cp=<page_id>|it=<ntn_token>|sv=<space_view_id>|un=<name>|ue=<email>]
```

* **Required:** `token_v2` (starts with `v02:`/`v03:`), `space_id`, `user_id`.
* **Optional, labeled, order-independent:**
  * `cp=` — context page id (your persistent “AI Instructions” page; needed to
    use a **system prompt**).
  * `it=` — Notion internal integration token `ntn_…` (also needed for a system
    prompt; used to overwrite the context page).
  * `sv=` — space_view_id, `un=` — user_name, `ue=` — user_email.

See the full format spec in `../docs/API.md` (Authentication).

---

## Files

### `login.py` — capture an account and build its key
Opens a real browser session, lets you collect the manual `it=` / `cp=` values,
**then** captures `token_v2` and the rest of the account data (so a page refresh
while you fetch `it`/`cp` can’t invalidate an early-captured token), and can
close the browser for you.

Typical flows:

```bash
# Interactive: launch browser, collect it=/cp=, capture token, print + save
python tools/login.py

# Store the finished key STRAIGHT into keys.db (triggers build_key.py for you;
# writes a temp JSON, stores it, then deletes the temp file):
python tools/login.py --save-db
python tools/login.py --save-db --db-name "work-account"

# Manual token paste (no CDP capture): collect it=/cp= first, then paste token
python tools/login.py --manual

# Machine-readable extraction JSON on stdout (for scripting)
python tools/login.py --json
```

Useful flags: `--timeout`, `--no-validate`, `--out` / `--out-dir` /
`--no-save-json` (control the fallback JSON file), `--save-db` / `--db-name`
(store directly in the key store).

When `--save-db` succeeds, **no JSON file is left behind**. If the DB store
fails, it falls back to writing a normal `<user_name>.json` you can store later
by hand.

### `build_key.py` — assemble & store a composite key
Turns account fields into the composite key and (optionally) saves it to the key
store. Fields can come from a JSON file, from stdin, or interactive prompts.

```bash
# From an extraction JSON, store under an explicit name:
python tools/build_key.py --json account.json --save --name "work-account"

# Interactive: prompts ONLY for fields missing from the JSON
python tools/build_key.py --json account.json

# Force prompts for every field (edit everything):
python tools/build_key.py --json account.json --prompt-all
```

Behavior notes:
* Fields already present in the JSON are used **as-is** (no needless re-prompts).
* `--save` or `--name` triggers a key-store write; the account name defaults to
  `user_name`.
* It prints the final composite key banner and the store result.

### `keystore.py` — the SQLite key store (library + helpers)
Small CRUD layer over a local SQLite DB of named keys.

* Default DB path: `keys/keys.db` in the project root (the `keys/` folder is
  git-ignored). Override with the `NOTIONAI2API_KEYSTORE` env var.
* Table `keys(id, name UNIQUE, api_key, created_at, updated_at)`.
* Functions: `connect`, `add`, `add_or_update`, `list_keys`, `get`, `update`,
  `delete`, `mask`, `get_db_path`.

It is primarily used by `build_key.py`, but you can import it in your own scripts
to list or fetch stored keys.

### `extract_notion_info.js` — browser-console extractor
A paste-into-DevTools helper that reads the account fields the browser *can*
see. Note: `token_v2` is an **httpOnly** cookie and is **not** readable from
`document.cookie`, so this script prompts you to paste `token_v2` manually (only
`login.py`, via the Chrome DevTools Protocol, can read it automatically).

### `register/README.md`
Separate notes for the register helper; unrelated to the login/key flow above.

---

## Requirements

```bash
pip install -r tools/requirements-tools.txt
```

The runtime proxy (`requirements.txt`) and these tools are intentionally kept
separate so the deployed image never pulls in tooling dependencies.
