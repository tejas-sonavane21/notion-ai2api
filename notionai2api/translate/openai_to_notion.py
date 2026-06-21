"""Translate OpenAI ChatCompletion requests -> Notion inference inputs.

Single responsibility: normalize OpenAI messages (content may be a plain string
OR a list of content "parts") into simple {role, content:str} dicts.

System messages are NEVER folded into the user turn. A system prompt has its own
redirect: the inference client (client.start_inference) routes it through the
account's instructions page (the persona lever), so the transcript builder only
ever receives user/assistant turns.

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
