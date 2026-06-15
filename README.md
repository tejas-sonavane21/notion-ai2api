# notionai2api

An **OpenAI-compatible inference proxy** that exposes **Notion AI chat** as a
standard `/v1/chat/completions` + `/v1/models` API. Built in Python by studying
`notion2api` (base) and `notion_manager` (donor) and re-implementing the useful
parts cleanly.

## What it is (and isn't)
- **Pure inference gateway.** No account pooling, no rotation, no cooldown, no
  server-side history, no dashboard. Those are the *client's* concern.
- **Per-request credentials.** The client sends its Notion **composite key** as
  the OpenAI Bearer token:
  `token_v2|space_id|user_id|space_view_id[|user_name|user_email]`.
- **Surface-aware model routing.** Each model's real capabilities are read live
  from `getAvailableModels`; the proxy drives `workflow` (preferred) or
  `markdown-chat`, never `customAgent`. Disabled / customAgent-only models are
  hidden from `/v1/models` and rejected with a clear error.
- **Simple project, not a package.** `requirements.txt` + `run.py`; no
  pyproject, no deploy script.

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # edit if needed
python run.py          # serves on http://127.0.0.1:8787
```
Health check: `GET /health`.

## Layout
```
notionai2api/
  config.py logger.py server.py
  auth/        composite-key parsing + per-request dependency
  notion/      transport (curl_cffi) + client + transcript + stream parser
  models/      surface-aware, content-addressed model registry
  translate/   OpenAI <-> Notion mapping
  api/         /v1 routers + schemas
tools/         isolated helpers (login, register pointer)
scripts/       verify_openai_sdk.py
docs/          design notes
```

## Status
Phase 0 scaffold: boots and serves `/health`; `/v1` endpoints return 501 until
implemented. See `docs/` for the phased plan.
