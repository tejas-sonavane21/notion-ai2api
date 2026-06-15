"""Translate OpenAI ChatCompletion requests -> Notion inference inputs.

Two responsibilities:
  * normalize OpenAI messages (content may be a plain string OR a list of
    content "parts") into simple {role, content:str} dicts;
  * provide a single combined-input string (system + body folded together) for
    the simplest one-shot call.

The transcript builder (notion/transcript.py) consumes the normalized list and
folds system messages into the first user turn.

PURE: stdlib only, unit-testable without network or FastAPI.
"""
from __future__ import annotations

from typing import Any, Dict, List


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    # OpenAI "parts" form: [{type:"text", text:"..."}, ...]
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                txt = part.get("text")
                if txt is None:
                    txt = part.get("content")
                if isinstance(txt, str):
                    parts.append(txt)
        return "".join(parts)
    if isinstance(content, dict):
        txt = content.get("text") or content.get("content")
        return txt if isinstance(txt, str) else ""
    return str(content)


def normalize_messages(messages: List[Any]) -> List[Dict[str, str]]:
    """Accepts pydantic ChatMessage objects or plain dicts; returns clean dicts."""
    out: List[Dict[str, str]] = []
    for m in messages:
        if hasattr(m, "role"):
            role = getattr(m, "role", "") or ""
            content = getattr(m, "content", None)
        elif isinstance(m, dict):
            role = m.get("role", "") or ""
            content = m.get("content")
        else:
            continue
        out.append({"role": str(role).lower(), "content": _content_to_text(content)})
    return out


def messages_to_combined_input(messages: List[Any]) -> str:
    """Fold system + all messages into a single prompt string (lite mode)."""
    norm = normalize_messages(messages)
    system = "\n".join(m["content"] for m in norm if m["role"] == "system" and m["content"])
    body_parts: List[str] = []
    for m in norm:
        if m["role"] == "system" or not m["content"]:
            continue
        if m["role"] == "assistant":
            body_parts.append(f"[assistant]: {m['content']}")
        else:
            body_parts.append(m["content"])
    body = "\n\n".join(body_parts)
    if system:
        return (f"[System Instructions: {system}]\n\n{body}"
                if body else f"[System Instructions: {system}]")
    return body


def messages_to_notion_input(messages: List[Any]) -> str:
    """Back-compat alias used by earlier skeleton callers."""
    return messages_to_combined_input(messages)
