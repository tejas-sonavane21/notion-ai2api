"""Translate normalized Notion stream events -> OpenAI Chat Completions shapes.

Consumes the events emitted by `notion.stream_parser.parse_stream`:
  {"type":"content",       "text":...}
  {"type":"thinking",      "text":...}
  {"type":"search",        "data":...}
  {"type":"final_content", "text":..., ...}

Produces either:
  * streaming `chat.completion.chunk` objects (for `stream=true`), or
  * one non-streaming `chat.completion` object (for `stream=false`).

Reasoning / agent-inference text is surfaced via the de-facto `reasoning_content`
field (DeepSeek / OpenRouter convention) so OpenAI-compatible clients that
understand it can show the model's thinking, while plain clients ignore it.

--- Why content is consolidated, not token-streamed (DOCUMENTED TRADEOFF) ---
For most Notion models the *authoritative* answer is delivered only in the
terminal `record-map` event (surfaced as `final_content`); the incremental
patches carry agent-inference (thinking), not the answer. So we stream
`thinking` live (good UX -- the user watches it reason) and:
  * if NO content was streamed incrementally, we emit the authoritative
    `final_content` as a single content delta at the end (the common
    Opus/GPT/Gemini-workflow case), or
  * if content WAS streamed incrementally (models that stream text directly)
    and `final_content` only extends it, we emit just the missing suffix.
This guarantees the answer is never duplicated and never dropped. Genuine
token-level streaming of the answer would require Notion to stream the answer
in patches, which it does not for the workflow surface.
"""
from __future__ import annotations

import re
import time
import uuid
from typing import Any, Dict, Generator, Iterable, List, Optional


# Reasoning from Gemini-family models arrives as overlapping thought-summary
# snapshots, so the same blank-line-separated blocks repeat verbatim. We split
# reasoning on blank lines and keep the first occurrence of each block
# (EXACT match only -> genuinely new reasoning is never dropped).
_BLANKLINE_RE = re.compile(r"\n[ \t]*\n")


def new_completion_id() -> str:
    return "chatcmpl-" + uuid.uuid4().hex


def _now() -> int:
    return int(time.time())


def chunk(
    completion_id: str,
    created: int,
    model: str,
    *,
    role: Optional[str] = None,
    content: Optional[str] = None,
    reasoning_content: Optional[str] = None,
    finish_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Build one `chat.completion.chunk` object."""
    delta: Dict[str, Any] = {}
    if role is not None:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    if reasoning_content is not None:
        delta["reasoning_content"] = reasoning_content
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def _usage_block(usage: Optional[Dict[str, Any]]) -> Dict[str, int]:
    """OpenAI usage{} built from Notion's REAL token counts (verified via capture).

    Notion reports actual input/output token counts in the terminal record-map;
    we pass them straight through (no tiktoken estimation). Missing counts -> 0.
    """
    pt = (usage or {}).get("prompt_tokens")
    ct = (usage or {}).get("completion_tokens")
    pt = int(pt) if isinstance(pt, (int, float)) else 0
    ct = int(ct) if isinstance(ct, (int, float)) else 0
    return {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}


def completion(
    completion_id: str,
    created: int,
    model: str,
    *,
    content: str,
    reasoning_content: str = "",
    finish_reason: str = "stop",
    usage: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build one non-streaming `chat.completion` object."""
    message: Dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning_content:
        message["reasoning_content"] = reasoning_content
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
        }],
        # Real token usage from Notion's record-map (passed through, not estimated).
        "usage": _usage_block(usage),
    }


def _final_suffix(streamed: str, final_text: str) -> str:
    """Return the part of `final_text` not already covered by `streamed`.

    * streamed empty            -> full final_text
    * final extends streamed     -> the suffix only (no duplication)
    * final == streamed          -> "" (nothing to add)
    * mismatch (rare)            -> "" (trust what was already streamed live)
    """
    if not final_text:
        return ""
    if not streamed:
        return final_text
    if final_text == streamed:
        return ""
    if final_text.startswith(streamed):
        return final_text[len(streamed):]
    return ""


def _consume_thinking_blocks(
    buf: str, seen: set, *, final: bool
) -> tuple[List[str], str]:
    """Split `buf` into blank-line-separated blocks; return (new_blocks, rest).

    Only blocks whose stripped text has not been `seen` before are returned, so
    duplicated thought-summary snapshots collapse to their first occurrence.
    When `final` is False the trailing (possibly incomplete) block is retained
    in `rest` for the next call; when True it is flushed too. Returned blocks
    are stripped; `seen` is mutated in place.
    """
    emit: List[str] = []
    while True:
        m = _BLANKLINE_RE.search(buf)
        if not m:
            break
        block = buf[:m.start()]
        buf = buf[m.end():]
        key = block.strip()
        if key and key not in seen:
            seen.add(key)
            emit.append(key)
    if final:
        key = buf.strip()
        buf = ""
        if key and key not in seen:
            seen.add(key)
            emit.append(key)
    return emit, buf


def _dedupe_thinking(text: str) -> str:
    """Collapse duplicated reasoning blocks in a fully-accumulated string."""
    if not text:
        return text
    blocks, _ = _consume_thinking_blocks(text, set(), final=True)
    return "\n\n".join(blocks)


def stream_openai_chunks(
    events: Iterable[Dict[str, Any]],
    *,
    model: str,
    completion_id: Optional[str] = None,
    created: Optional[int] = None,
    include_usage: bool = False,
) -> Generator[Dict[str, Any], None, None]:
    """Yield `chat.completion.chunk` objects from normalized events.

    The caller is responsible for SSE-encoding (`data: <json>\n\n`) and for the
    trailing `[DONE]` sentinel.
    """
    cid = completion_id or new_completion_id()
    ts = created if created is not None else _now()

    # Opening chunk advertises the assistant role (OpenAI convention).
    yield chunk(cid, ts, model, role="assistant")

    streamed_content: List[str] = []
    final_text = ""
    usage_data: Optional[Dict[str, Any]] = None
    seen_think_blocks: set = set()
    think_buf = ""
    for event in events:
        etype = str(event.get("type", ""))
        if etype == "usage":
            usage_data = {
                "prompt_tokens": event.get("prompt_tokens"),
                "completion_tokens": event.get("completion_tokens"),
            }
            continue
        if etype == "thinking":
            text = str(event.get("text", "") or "")
            if not text:
                continue
            think_buf += text
            blocks, think_buf = _consume_thinking_blocks(
                think_buf, seen_think_blocks, final=False)
            for block in blocks:
                yield chunk(cid, ts, model, reasoning_content=block + "\n\n")
        elif etype == "content":
            # Reasoning precedes the answer: flush buffered thinking first.
            if think_buf.strip():
                blocks, think_buf = _consume_thinking_blocks(
                    think_buf, seen_think_blocks, final=True)
                for block in blocks:
                    yield chunk(cid, ts, model, reasoning_content=block + "\n\n")
            text = str(event.get("text", "") or "")
            if text:
                streamed_content.append(text)
                yield chunk(cid, ts, model, content=text)
        elif etype == "final_content":
            t = str(event.get("text", "") or "")
            if t:
                final_text = t
        # search events carry no OpenAI-native field -> intentionally ignored.

    # Flush reasoning that arrived without a trailing blank line / content event.
    if think_buf.strip():
        blocks, think_buf = _consume_thinking_blocks(
            think_buf, seen_think_blocks, final=True)
        for block in blocks:
            yield chunk(cid, ts, model, reasoning_content=block + "\n\n")

    suffix = _final_suffix("".join(streamed_content), final_text)
    if suffix:
        yield chunk(cid, ts, model, content=suffix)

    yield chunk(cid, ts, model, finish_reason="stop")

    # OpenAI convention: when stream_options.include_usage is set, emit a final
    # chunk with EMPTY choices carrying the usage totals (real Notion counts).
    # Stock SDKs ignore the empty-choices chunk; usage-aware clients read it.
    if include_usage:
        yield {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": ts,
            "model": model,
            "choices": [],
            "usage": _usage_block(usage_data),
        }


def collect_completion(
    events: Iterable[Dict[str, Any]],
    *,
    model: str,
    completion_id: Optional[str] = None,
    created: Optional[int] = None,
) -> Dict[str, Any]:
    """Reduce normalized events to one non-streaming `chat.completion` object.

    content = authoritative final_content if present, else the concatenated
    streamed content. reasoning_content = all thinking concatenated.
    """
    cid = completion_id or new_completion_id()
    ts = created if created is not None else _now()

    streamed_content: List[str] = []
    thinking: List[str] = []
    final_text = ""
    usage: Optional[Dict[str, Any]] = None
    for event in events:
        etype = str(event.get("type", ""))
        if etype == "thinking":
            t = str(event.get("text", "") or "")
            if t:
                thinking.append(t)
        elif etype == "content":
            t = str(event.get("text", "") or "")
            if t:
                streamed_content.append(t)
        elif etype == "final_content":
            t = str(event.get("text", "") or "")
            if t:
                final_text = t
        elif etype == "usage":
            usage = {
                "prompt_tokens": event.get("prompt_tokens"),
                "completion_tokens": event.get("completion_tokens"),
            }

    content = final_text or "".join(streamed_content)
    reasoning = _dedupe_thinking("".join(thinking))
    return completion(cid, ts, model, content=content,
                      reasoning_content=reasoning, usage=usage)


# Backwards/convenience alias used by the API layer.
def notion_events_to_openai(*args, **kwargs):  # pragma: no cover - thin alias
    """Deprecated thin alias; prefer stream_openai_chunks / collect_completion."""
    raise NotImplementedError(
        "use stream_openai_chunks(...) or collect_completion(...) directly"
    )
