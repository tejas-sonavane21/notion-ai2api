# notionai2api — API Reference

An **OpenAI-compatible** HTTP API in front of Notion AI. Any OpenAI SDK or tool
that lets you set a custom `base_url` + API key can talk to it. This document is
the complete contract: authentication, endpoints, models, system prompts,
reasoning, streaming, usage, and how extra parameters are handled.

- Base path: everything below is under `/v1` (except `GET /health`).
- Wire format: JSON requests/responses; streaming uses Server-Sent Events (SSE).
- Content type: `application/json`.

---

## 1. Authentication

There is **no proxy-issued API key** and the proxy **stores no credentials**.
Instead, each request authenticates itself by sending your Notion session as the
OpenAI **Bearer token**, encoded as a pipe-delimited **composite key**:

```
token_v2|space_id|user_id[|cp=<page_id>|it=<ntn_token>|sv=<space_view_id>|un=<name>|ue=<email>]
```

| Segment | Required | Meaning |
|---|---|---|
| `token_v2` | ✅ | Notion session cookie value; must start with `v02:` or `v03:`. |
| `space_id` | ✅ | Target workspace id. |
| `user_id` | ✅ | Acting user id. |
| `cp=` | — | Context page id — your persistent “AI Instructions” page. **Required to send a system prompt.** Normalized to dashed UUID. |
| `it=` | — | Notion internal integration token (`ntn_…`). **Required to send a system prompt** (used to overwrite the context page). |
| `sv=` | — | space_view_id. |
| `un=` | — | user_name. |
| `ue=` | — | user_email. |

The optional `xx=` segments are **order-independent**. A legacy positional tail
(`…|space_view_id|user_name|user_email`) is still accepted for older keys.

Send it like any OpenAI key:

```
Authorization: Bearer v03:AbC…|5eeda129-…|37ed872b-…|cp=381da129-…|it=ntn_…
```

> Generate this key with the local `tools/` utilities (`login.py` →
> `build_key.py`). See `../tools/README.md`.

Auth failures return `401` with `{"error":{"message":…,"type":"unauthorized"}}`.

---

## 2. Endpoints at a glance

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness probe. |
| GET | `/v1/models` | List usable models for your workspace. |
| GET | `/v1/models/{id}` | Retrieve one model + its **token budget** (context window). |
| POST | `/v1/chat/completions` | Chat completion (streaming or not). |
| GET | `/v1/config` | View runtime settings (non-secret). |
| PUT | `/v1/config` | Edit runtime settings (admin-token guarded). |

---

## 3. Health

```bash
curl https://YOUR_HOST/health
```
```json
{ "status": "ok", "service": "notion.ai2api", "version": "x.y.z" }
```

---

## 4. Models

### 4.1 List models — `GET /v1/models`

Live-refreshes the model list for the workspace in your key and returns only the
**usable** models (Notion “workflow” or plain markdown-chat surfaces; custom-agent–
only and disabled models are omitted).

```bash
curl https://YOUR_HOST/v1/models -H "Authorization: Bearer $KEY"
```
```json
{
  "object": "list",
  "data": [
    { "id": "gemini-3.1-pro", "object": "model", "created": 1751800000, "owned_by": "notion.ai2api" },
    { "id": "claude-opus-4-1", "object": "model", "created": 1751800000, "owned_by": "notion.ai2api" }
  ]
}
```

**Model ids** are slugified from Notion’s friendly names, e.g. `"Gemini 3.1 Pro"`
→ `gemini-3.1-pro`. Always read the ids from this endpoint rather than guessing;
the catalog changes as Notion adds/retires models.

### 4.2 Retrieve a model + token budget — `GET /v1/models/{id}`

Adds the model’s **context window** / input budget (probed live and cached):

```bash
curl https://YOUR_HOST/v1/models/gemini-3.1-pro -H "Authorization: Bearer $KEY"
```
```json
{
  "id": "gemini-3.1-pro",
  "object": "model",
  "created": 1751800000,
  "owned_by": "notion.ai2api",
  "context_window": 1000000,
  "max_input_tokens": 1000000
}
```

`context_window` / `max_input_tokens` may be `null` when Notion doesn’t report a
limit for that model. Unknown or non-usable id → `404 model_not_found` (or
`400 model_not_usable`).

---

## 5. Chat Completions — `POST /v1/chat/completions`

OpenAI-compatible request body:

| Field | Type | Default | Notes |
|---|---|---|---|
| `model` | string | — (required) | An id from `/v1/models`. |
| `messages` | array | — (required) | `{role, content}`; `role` ∈ `system`/`user`/`assistant`. `content` may be a string or OpenAI “parts” array. |
| `stream` | bool | `false` | `true` → SSE stream. |
| `temperature` | number | — | Accepted for compatibility; **not forwarded** (Notion surfaces expose no sampling knob). |
| `stream_options` | object | — | `{ "include_usage": true }` appends a usage chunk to the stream. |
| `notion_history` | bool | `false` | Opt-in: keep the Notion thread alive for multi-turn continuation (see §9). |
| `notion_thread` | object | — | `{ "thread_id", "space_id" }` returned by a previous call to continue that thread. |

### 5.1 How the message list is mapped

- **`system`** messages are **never** folded into the user turn. A system prompt
  is routed through your account’s **AI Instructions page** (the persona channel)
  — see §6. Only `user`/`assistant` turns become the Notion transcript.
- `content` given as an array of parts (`[{type:"text", text:"…"}]`) is flattened
  to text.

### 5.2 Non-streaming response (`stream:false`)

One `chat.completion` object. The model’s answer is in
`choices[0].message.content`; any reasoning is in
`choices[0].message.reasoning_content` (see §7). `usage` carries **real** Notion
token counts.

```json
{
  "id": "chatcmpl-…",
  "object": "chat.completion",
  "created": 1751800000,
  "model": "gemini-3.1-pro",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "Here is the answer…",
      "reasoning_content": "First I considered…"
    },
    "finish_reason": "stop"
  }],
  "usage": { "prompt_tokens": 812, "completion_tokens": 143, "total_tokens": 955 }
}
```

### 5.3 Streaming response (`stream:true`)

`Content-Type: text/event-stream`. Each line is `data: <chat.completion.chunk>`,
terminated by `data: [DONE]`. Deltas carry `content` and/or `reasoning_content`.

```
data: {"id":"chatcmpl-…","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant"}}]}
data: {"id":"…","object":"chat.completion.chunk","choices":[{"delta":{"reasoning_content":"Thinking…\n\n"}}]}
data: {"id":"…","object":"chat.completion.chunk","choices":[{"delta":{"content":"The answer…"}}]}
data: {"id":"…","object":"chat.completion.chunk","choices":[{"delta":{},"finish_reason":"stop"}]}
data: [DONE]
```

**Important streaming behavior (documented tradeoff).** For most Notion models
the authoritative answer is only delivered in the terminal event, while the
incremental patches carry *thinking*. So the proxy streams **reasoning live**
(token-by-token UX) and then emits the **answer** — either as the final block (if
nothing was streamed incrementally) or as just the missing suffix (for models
that do stream text). This guarantees the answer is never duplicated or dropped,
but for many models the answer arrives near the end rather than word-by-word.

### 5.4 Usage in streams

Set `stream_options.include_usage = true` to receive a usage chunk before
`[DONE]`. Non-streaming responses always include `usage`.

---

## 6. System prompts (persona)

Send a `system` message like normal:

```json
{
  "model": "claude-opus-4-1",
  "messages": [
    { "role": "system", "content": "You are Reader2, a terse code reviewer." },
    { "role": "user", "content": "Review this diff…" }
  ]
}
```

Because Notion has no native “system” slot, the proxy writes your system prompt
to the account’s **AI Instructions page** (identified by `cp=`) using the
integration token (`it=`) before running inference. A fixed **preamble** is
prepended so your system prompt is treated as the top-priority instruction and a
new identity is adopted over the default assistant persona.

Requirements & errors:

| Condition | Result |
|---|---|
| System prompt present, key missing `cp=` | `400 missing_context_page` |
| System prompt present, key missing `it=` | `400 missing_integration_token` |
| Context page write fails upstream | `502 instruction_page_write_failed` |

Requests **without** a system message are unaffected and need neither `cp=` nor
`it=`.

---

## 7. Reasoning

There is **no `reasoning`/`effort`/`thinking-budget` request parameter** — Notion
doesn’t expose one. Instead:

- Pick a **reasoning-capable model** (its thinking is emitted by Notion).
- The proxy surfaces that thinking as **`reasoning_content`** (the
  DeepSeek/OpenRouter convention): `delta.reasoning_content` while streaming, and
  `message.reasoning_content` in the non-streaming object.
- Clients that understand `reasoning_content` can display the chain-of-thought;
  plain OpenAI clients simply ignore the field and show only `content`.
- Duplicated thought-summary snapshots (common with Gemini-family models) are
  de-duplicated so reasoning isn’t repeated.

To control the *token budget* you’re working within, read `context_window` /
`max_input_tokens` from `GET /v1/models/{id}` (§4.2) and watch `usage`.

---

## 8. Extra / unknown parameters

The request model is permissive for OpenAI-client compatibility:

- Unknown OpenAI fields (`top_p`, `max_tokens`, `presence_penalty`,
  `frequency_penalty`, `n`, `stop`, `user`, …) are **accepted and ignored** —
  they don’t cause a 4xx, and they aren’t forwarded (Notion doesn’t accept them).
- `temperature` is accepted but not applied.
- The only **honored extensions** are `notion_history`, `notion_thread`, and
  `stream_options.include_usage`.

This lets you point an existing OpenAI integration at the proxy without stripping
unsupported fields.

---

## 9. Multi-turn history & reconnect

By default a chat is **stateless** — the Notion thread is discarded after the
response. To continue a conversation server-side:

1. Send `"notion_history": true`. The response (its trailing stream chunk, or a
   field on the completion) carries `notion_thread: { thread_id, space_id }`.
2. On the next request, pass that object back as `"notion_thread": {…}` to
   resume the same Notion thread.

If you don’t need server-side memory, just resend the full `messages` array like
normal OpenAI usage.

---

## 10. Runtime config — `GET/PUT /v1/config`

Inspect and live-edit **non-secret** runtime settings without a redeploy. The
proxy stores no credentials, so this endpoint can never leak one.

### View
```bash
curl https://YOUR_HOST/v1/config
```
```json
{
  "host": "0.0.0.0", "port": 8787,
  "notion_client_version": "3.5.23.13.20260615.0903",
  "log_level": "INFO", "allowed_origins": ["*"],
  "request_timeout": 120, "admin_write_enabled": true
}
```

### Edit (guarded)
Writes require the `X-Admin-Token` header to equal the `ADMIN_TOKEN` env var.
If `ADMIN_TOKEN` is unset, writes are **disabled** (`403 admin_disabled`).

```bash
curl -X PUT https://YOUR_HOST/v1/config \
  -H "X-Admin-Token: $ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"notion_client_version":"3.5.24.0.20260701.0000","log_level":"DEBUG"}'
```
```json
{
  "updated": ["log_level","notion_client_version"],
  "restart_required_for": [],
  "config": { … }
}
```

Editable fields: `host`, `port`, `notion_client_version`, `log_level`,
`allowed_origins` (string or array), `request_timeout`.

- **Live** (next request): `notion_client_version`, `log_level`,
  `request_timeout`.
- **Restart required** (listed in `restart_required_for`): `host`, `port`,
  `allowed_origins` — these are bound once at boot.
- Edits are persisted to `.env` **and** applied to the live process. On an
  ephemeral host (e.g. Back4App containers) the `.env` write does **not** survive
  a redeploy — set those values as platform env vars for durability. See
  `../DEPLOY.md`.

Error types: `admin_disabled` (403), `unauthorized` (401), `bad_request` (400).

---

## 11. Quick start (OpenAI SDK)

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://YOUR_HOST/v1",
    api_key="v03:…|space_id|user_id|cp=…|it=ntn_…",  # composite key
)

# non-streaming
r = client.chat.completions.create(
    model="gemini-3.1-pro",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(r.choices[0].message.content)
print(getattr(r.choices[0].message, "reasoning_content", None))

# streaming
for chunk in client.chat.completions.create(
    model="gemini-3.1-pro",
    messages=[{"role": "user", "content": "Explain quantum tunneling."}],
    stream=True,
):
    delta = chunk.choices[0].delta
    if getattr(delta, "reasoning_content", None):
        print(delta.reasoning_content, end="", flush=True)
    if delta.content:
        print(delta.content, end="", flush=True)
```

---

## 12. Error format

All errors are JSON:

```json
{ "error": { "message": "human readable", "type": "machine_code" } }
```

| HTTP | `type` | When |
|---|---|---|
| 400 | `model_not_usable` | Model exists but isn’t usable via API surfaces. |
| 400 | `missing_context_page` | System prompt sent without `cp=`. |
| 400 | `missing_integration_token` | System prompt sent without `it=`. |
| 400 | `bad_request` | Malformed request / no editable fields. |
| 401 | `unauthorized` | Bad/missing credential or admin token. |
| 403 | `admin_disabled` | Config write attempted while `ADMIN_TOKEN` unset. |
| 404 | `model_not_found` | Unknown model id. |
| 502 | `instruction_page_write_failed` | Couldn’t write the persona page. |
| 502 | `upstream_error` | Notion inference failed. |
