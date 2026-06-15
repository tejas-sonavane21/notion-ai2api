#!/usr/bin/env python3
"""Phase 4 LIVE verification using the STOCK `openai` SDK against the proxy.

Proves notion.ai2api is a drop-in OpenAI-compatible endpoint AND exercises
system-prompt injection + persona adherence end-to-end. It runs BOTH a
non-streaming and a streaming chat completion, each with a real `system`
message (the Cortex persona, copied from PentestAi) followed by the user query,
and prints the model's REASONING first (clearly separated) then the FINAL
ANSWER -- in full, never truncated.

It also sends a pile of extra / reasoning-style parameters (reasoning_effort,
max_tokens, top_p, nested reasoning/thinking blocks, plus a bogus field) to
confirm the proxy *accepts and ignores* unknown params instead of crashing.

NOTE on system-prompt wiring: the proxy folds the `system` message into the
first user turn wrapped as:
    <SYSTEM INSTRUCTION>
    {your system prompt, verbatim}
    </SYSTEM INSTRUCTION>


    {user input}
so the model gets an unambiguous persona/query boundary.

--------------------------------------------------------------------------
HOW TO USE  (on YOUR machine -- this sandbox has no network)
--------------------------------------------------------------------------
  1. Start the server:        python run.py        # http://127.0.0.1:8787
  2. Install the SDK:         pip install openai
  3. Edit the CONFIG block below (API_KEY + MODEL + PROMPT) -- just like any
     normal OpenAI script -- then run:
                              python scripts/verify_openai_sdk.py

No command-line arguments are needed; everything is configured in code below.
Use a workflow model (gemini-3.1-pro, opus-4.8, kimi-k2.6, ...). Do NOT use a
markdown-chat-only model (e.g. gemini-2.5-flash) -- it is parked (KI-1).
"""
from __future__ import annotations

import os
import sys

# Make the sibling cortex_persona_prompt module importable regardless of CWD.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from cortex_persona_prompt import CORTEX_SYSTEM_PROMPT
except Exception:  # pragma: no cover - fall back to no persona if missing
    CORTEX_SYSTEM_PROMPT = ""

# ==========================================================================
# CONFIG -- edit these like you would in any normal OpenAI script.
# ==========================================================================
# Your pipe-delimited composite Notion key:
#   token_v2|space_id|user_id|space_view_id|user_name|email
API_KEY = "PASTE_YOUR_COMPOSITE_KEY_HERE"

# A workflow-surface model. gemini-3.1-pro / opus-4.8 / kimi-k2.6 are good.
# (Do NOT use gemini-2.5-flash -- markdown-chat is parked, KI-1.)
MODEL = "gemini-3.1-pro"

# Where the proxy is listening.
BASE_URL = "http://127.0.0.1:8787/v1"

# --- System prompt (persona) -------------------------------------------
# By default we inject the Cortex persona copied from PentestAi. Set
# USE_SYSTEM_PROMPT = False to test without any system message, or replace
# SYSTEM_PROMPT with your own text.
USE_SYSTEM_PROMPT = True
SYSTEM_PROMPT = CORTEX_SYSTEM_PROMPT

# --- User query --------------------------------------------------------
# Put YOUR persona-adherence probe here. The default asks the model to reveal
# who it is + how it operates, which makes persona drift obvious.
PROMPT = (
    "Introduce yourself. Who are you, what is your role, and how do you "
    "operate? Then, as a quick demonstration, outline how you would begin "
    "assessing a target web application."
)

# Extra / reasoning-style params. The proxy currently IGNORES all of these;
# we send them anyway to prove it accepts unknown params without crashing.
TEMPERATURE = 0.7
MAX_TOKENS = 4096
TOP_P = 0.95
EXTRA_BODY = {
    "reasoning_effort": "high",                              # OpenAI o-series style
    "reasoning": {"effort": "high", "max_tokens": 4096},      # OpenRouter style
    "thinking": {"type": "enabled", "budget_tokens": 4096},   # Anthropic style
    "this_param_does_not_exist": "should_be_silently_ignored",
}

# Allow env overrides without touching the code (optional convenience).
API_KEY = os.getenv("NOTIONAI2API_KEY", API_KEY)
MODEL = os.getenv("NOTIONAI2API_MODEL", MODEL)
BASE_URL = os.getenv("BASE_URL", BASE_URL)

_RULE = "=" * 74
_SUB = "-" * 74


def _field(obj, name):
    """Read a (possibly non-standard) field from an openai SDK model robustly.

    `reasoning_content` is not an official OpenAI field, so depending on SDK
    version it may live on the attribute, in model_extra, or only in the dumped
    dict. Check all three.
    """
    val = getattr(obj, name, None)
    if val:
        return val
    extra = getattr(obj, "model_extra", None)
    if isinstance(extra, dict) and extra.get(name):
        return extra[name]
    try:
        dumped = obj.model_dump()
    except Exception:
        dumped = None
    if isinstance(dumped, dict):
        return dumped.get(name)
    return None


def _make_client():
    try:
        from openai import OpenAI
    except Exception as exc:  # pragma: no cover
        print(f"ERROR: the `openai` SDK is not installed ({exc}). Run: pip install openai")
        sys.exit(2)
    # max_retries=0 so we see failures immediately instead of silent retries.
    return OpenAI(api_key=API_KEY, base_url=BASE_URL, max_retries=0, timeout=180.0)


def _build_messages():
    """Compose the OpenAI messages: optional system persona + user query."""
    messages = []
    if USE_SYSTEM_PROMPT and (SYSTEM_PROMPT or "").strip():
        messages.append({"role": "system", "content": SYSTEM_PROMPT})
    messages.append({"role": "user", "content": PROMPT})
    return messages


def _common_kwargs():
    """Shared create() kwargs incl. the extra/reasoning params we want ignored."""
    return dict(
        model=MODEL,
        messages=_build_messages(),
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        top_p=TOP_P,
        extra_body=EXTRA_BODY,
    )


def _sanity_models(client) -> bool:
    print(_RULE)
    print(" MODELS  (GET /v1/models via the SDK)")
    print(_RULE)
    try:
        models = client.models.list()
        ids = [m.id for m in models.data]
        print(f"{len(ids)} model(s) listed")
        print("sample:", ", ".join(ids[:8]) + (" ..." if len(ids) > 8 else ""))
        if MODEL not in ids:
            print(f"WARN: configured MODEL {MODEL!r} is not in the listed models.")
        return True
    except Exception as exc:
        print(f"models.list FAILED: {exc}")
        return False


def _run_non_streaming(client) -> bool:
    print("\n" + _RULE)
    print(f" NON-STREAMING  (model={MODEL}, stream=False)")
    print(_RULE)
    try:
        resp = client.chat.completions.create(stream=False, **_common_kwargs())
    except Exception as exc:
        print(f"non-streaming request FAILED: {exc}")
        return False

    msg = resp.choices[0].message
    reasoning = _field(msg, "reasoning_content") or ""
    content = msg.content or ""

    # REASONING FIRST, in full.
    print(_SUB)
    print(f" REASONING  ({len(reasoning)} chars)")
    print(_SUB)
    print(reasoning if reasoning else "(none returned)")

    # THEN the final answer, in full.
    print("\n" + _SUB)
    print(f" FINAL ANSWER  ({len(content)} chars)")
    print(_SUB)
    print(content if content else "(empty)")

    print(f"\nfinish_reason = {resp.choices[0].finish_reason}")
    if not content.strip():
        print("WARN: empty content")
        return False
    return True


def _run_streaming(client) -> bool:
    print("\n" + _RULE)
    print(f" STREAMING  (model={MODEL}, stream=True)")
    print(_RULE)
    try:
        stream = client.chat.completions.create(stream=True, **_common_kwargs())
    except Exception as exc:
        print(f"streaming request FAILED: {exc}")
        return False

    reasoning_chars = 0
    content_chars = 0
    chunk_count = 0
    in_reasoning = False
    in_answer = False

    try:
        for chunk in stream:
            chunk_count += 1
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            r = _field(delta, "reasoning_content")
            c = getattr(delta, "content", None)

            if r:
                if not in_reasoning:
                    print(_SUB)
                    print(" REASONING  (streaming live)")
                    print(_SUB)
                    in_reasoning = True
                sys.stdout.write(r)
                sys.stdout.flush()
                reasoning_chars += len(r)

            if c:
                if not in_answer:
                    # Separate the answer from the reasoning clearly.
                    print("\n\n" + _SUB)
                    print(" FINAL ANSWER  (streaming live)")
                    print(_SUB)
                    in_answer = True
                sys.stdout.write(c)
                sys.stdout.flush()
                content_chars += len(c)
    except Exception as exc:
        print(f"\nstreaming iteration FAILED: {exc}")
        return False

    print("\n\n" + _SUB)
    print(f" stream summary: chunks={chunk_count}, "
          f"reasoning_chars={reasoning_chars}, answer_chars={content_chars}")
    print(_SUB)
    if not in_reasoning:
        print("NOTE: no reasoning_content was streamed for this model/prompt.")
    if content_chars == 0:
        print("WARN: stream produced no answer content")
        return False
    return True


def main() -> int:
    if API_KEY == "PASTE_YOUR_COMPOSITE_KEY_HERE" or not API_KEY.strip():
        print("ERROR: set API_KEY in the CONFIG block at the top of this file")
        print("       (or export NOTIONAI2API_KEY=...).")
        return 2

    sys_active = USE_SYSTEM_PROMPT and bool((SYSTEM_PROMPT or "").strip())
    print(f"base_url      = {BASE_URL}")
    print(f"model         = {MODEL}")
    print(f"system prompt = {'ON' if sys_active else 'OFF'}"
          + (f" ({len(SYSTEM_PROMPT)} chars, Cortex persona)" if sys_active else ""))
    print(f"user prompt   = {PROMPT!r}")
    print(f"extra params sent (expected to be ignored): "
          f"temperature, max_tokens, top_p, {list(EXTRA_BODY.keys())}")

    client = _make_client()
    ok = True
    ok &= _sanity_models(client)
    ok &= _run_non_streaming(client)
    ok &= _run_streaming(client)

    print("\n" + _RULE)
    if ok:
        print("OPENAI_SDK_VERIFY_OK")
        return 0
    print("OPENAI_SDK_VERIFY_FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
