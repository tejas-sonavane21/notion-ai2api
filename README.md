# notionai2api

**An OpenAI-compatible API in front of Notion AI.** Point any OpenAI SDK or tool
at this proxy and talk to the models Notion exposes (Gemini, Claude, GPT, and
friends) using the familiar `/v1/chat/completions` interface — streaming,
reasoning, usage counts, and multi-turn history included.

> Personal, single-user project. It stores **no** credentials: every request
> carries its own Notion session as the OpenAI Bearer token.

---

## Highlights

- 🔌 **Drop-in OpenAI compatibility** — `/v1/models`, `/v1/models/{id}`,
  `/v1/chat/completions`; works with the OpenAI Python/JS SDKs by just changing
  `base_url`.
- 🧠 **Reasoning surfaced** as `reasoning_content` (DeepSeek/OpenRouter
  convention) for thinking-capable models.
- 🎛️ **System prompts** routed to your Notion “AI Instructions” page (persona
  channel) with an identity-override preamble.
- 📡 **Streaming (SSE) and non-streaming** responses, with real Notion token
  usage.
- 🔒 **No stored secrets** — clients authenticate per request with a composite
  key; the proxy keeps nothing.
- ⚙️ **Runtime config endpoint** (`/v1/config`) to view/edit non-secret settings
  (e.g. bump `notion_client_version`) without a redeploy.
- 🐳 **Container-ready** for Back4App (or any Docker host).

---

## Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.12 |
| Web framework | FastAPI |
| ASGI server | Uvicorn (single worker) |
| Validation | Pydantic v2 |
| Upstream HTTP | curl-cffi (browser impersonation) + httpx / requests |
| Config | python-dotenv + env vars |
| Local tooling | stdlib (`sqlite3`, `urllib`, `subprocess`) |
| Container | `python:3.12-slim`, non-root |
| Deploy target | Back4App Containers (free tier) |

---

## Project structure

```
notion-ai2api/
├─ run.py                     # entrypoint: uvicorn notionai2api.server:app
├─ requirements.txt           # runtime deps
├─ Dockerfile                 # slim, non-root, EXPOSE 8787
├─ .dockerignore              # excludes tools/, keys/, .env, caches, docs
├─ .env.example               # documented, optional config template
├─ LICENSE                    # MIT
├─ README.md                  # this file
├─ DEPLOY.md                  # Back4App deployment guide
├─ docs/
│  └─ API.md                  # complete API reference
├─ notionai2api/              # the application package
│  ├─ __init__.py             # __version__
│  ├─ server.py               # FastAPI app factory, routers, /health
│  ├─ config.py               # Settings, get_settings(), /v1/config helpers
│  ├─ logger.py               # logging setup
│  ├─ api/                    # HTTP layer
│  │  ├─ chat.py              # POST /v1/chat/completions
│  │  ├─ models.py            # GET /v1/models, /v1/models/{id}
│  │  ├─ threads.py           # thread/reconnect endpoints
│  │  ├─ config_admin.py      # GET/PUT /v1/config
│  │  └─ schemas.py           # request/response models
│  ├─ auth/                   # composite-key parsing + FastAPI dependency
│  │  ├─ credentials.py
│  │  └─ dependency.py
│  ├─ models/
│  │  └─ registry.py          # model catalog, surface selection, slug ids
│  ├─ notion/                 # upstream client + stream parsing
│  │  ├─ client.py            # start_inference, probe_model_limits, persona
│  │  ├─ instruction_page.py  # system-prompt persona page writes
│  │  ├─ stream_parser.py     # normalize Notion stream events
│  │  ├─ transcript.py
│  │  └─ transport.py         # session/headers (notion_client_version)
│  └─ translate/              # OpenAI <-> Notion translation (pure)
│     ├─ openai_to_notion.py
│     └─ notion_to_openai.py
└─ tools/                     # LOCAL-ONLY utilities (excluded from Docker)
   ├─ login.py                # capture account -> composite key
   ├─ build_key.py            # assemble/store a composite key
   ├─ keystore.py             # SQLite key store (keys/keys.db)
   ├─ extract_notion_info.js  # browser-console field extractor
   └─ README.md               # tools guide
```

---

## Quick start (local)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py            # serves http://127.0.0.1:8787
```

Get a **composite key** with the local tools (see `tools/README.md`):

```bash
python tools/login.py --save-db      # capture + store your key
```

Call it:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="<composite-key>")
print(client.chat.completions.create(
    model="gemini-3.1-pro",
    messages=[{"role": "user", "content": "Hello!"}],
).choices[0].message.content)
```

---

## Authentication in one line

Send your Notion session as the OpenAI Bearer token, pipe-encoded:

```
token_v2|space_id|user_id[|cp=<page_id>|it=<ntn_token>|sv=..|un=..|ue=..]
```

`cp=` + `it=` are required only if you send a **system prompt**. Full details in
[`docs/API.md`](docs/API.md).

---

## Configuration

All settings have safe defaults; override via env vars or `.env` (see
`.env.example`). Notable: `HOST`, `PORT`, `NOTION_CLIENT_VERSION`, `LOG_LEVEL`,
`ALLOWED_ORIGINS`, `REQUEST_TIMEOUT`, and optional `ADMIN_TOKEN` (guards the
`/v1/config` edit endpoint). There is **no** `DEFAULT_MODEL` — the model is
chosen per request.

---

## Documentation

- 📘 **API reference:** [`docs/API.md`](docs/API.md) — endpoints, auth, models &
  token budgets, system prompts, reasoning, streaming, extra params, errors.
- 🚀 **Deployment:** [`DEPLOY.md`](DEPLOY.md) — Back4App Containers, step by step.
- 🧰 **Local tools:** [`tools/README.md`](tools/README.md) — login & key builder.

---

## Notes & disclaimer

- Single-user by design: runs **one worker**; no multi-worker lock needed.
- This project drives Notion's internal endpoints, which may conflict with
  Notion's Terms of Service. Use responsibly and at your own risk.

---

## License

[MIT](LICENSE) © 2026 Tejas Sonavane
