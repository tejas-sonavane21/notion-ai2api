#!/usr/bin/env python3
"""Phase 4 OFFLINE tests: stream_parser + notion_to_openai translation.

Pure-logic, zero network, zero third-party deps (no curl_cffi / fastapi /
openai). Feeds canned runInferenceTranscript ndjson lines through the parser
and asserts the normalized events, then feeds events through the translation
layer and asserts the OpenAI chunk / completion shapes.

Run:  python scripts/test_phase4.py
Expect final line: ALL_PHASE4_OFFLINE_OK
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from notionai2api.notion import stream_parser as sp
from notionai2api.translate import notion_to_openai as t

_failures = []


def check(name, cond):
    status = "ok  " if cond else "FAIL"
    print(f"  [{status}] {name}")
    if not cond:
        _failures.append(name)


def _ndjson(*objs):
    """Render objects as ndjson lines (what resp.iter_lines() would yield)."""
    return [json.dumps(o) for o in objs]


# --------------------------------------------------------------------------
print("stream_parser: record-map final_content (the live-verified path)")
# A terminal record-map whose best step is a markdown-chat answer.
record_map = {
    "type": "record-map",
    "recordMap": {
        "thread_message": {
            "m1": {
                "value": {
                    "last_edited_time": 200,
                    "created_time": 100,
                    "value": {
                        "step": {"type": "markdown-chat", "value": "The answer is 42."}
                    },
                }
            },
            # An agent-inference dupe that must be DROPPED in favor of markdown-chat.
            "m2": {
                "value": {
                    "last_edited_time": 210,
                    "created_time": 90,
                    "value": {
                        "step": {
                            "type": "agent-inference",
                            "value": [{"type": "text", "content": "thinking noise"}],
                        }
                    },
                }
            },
        }
    },
}
events = list(sp.parse_stream(_ndjson(record_map)))
final = [e for e in events if e["type"] == "final_content"]
check("exactly one final_content", len(final) == 1)
check("final text is the markdown-chat answer", final and final[0]["text"] == "The answer is 42.")
check("final source_type is markdown-chat", final and final[0].get("source_type") == "markdown-chat")


# --------------------------------------------------------------------------
print("stream_parser: standalone markdown-chat event -> final_content")
events = list(sp.parse_stream(_ndjson({"type": "markdown-chat", "value": "Hello world"})))
check("one final_content from markdown-chat event",
      [e for e in events if e["type"] == "final_content"] and
      events[-1]["text"] == "Hello world")


# --------------------------------------------------------------------------
print("stream_parser: agent-inference segment -> thinking event")
# New empty agent-inference segment, then an 'x' append carrying the text.
think_open = {"type": "patch", "v": [
    {"o": "a", "p": "/s/-", "v": {"type": "agent-inference", "value": []}}
]}
think_text = {"type": "patch", "v": [
    {"o": "x", "p": "/s/0/value/0", "v": "Let me reason about this."}
]}
events = list(sp.parse_stream(_ndjson(think_open, think_text)))
thinks = [e for e in events if e["type"] == "thinking"]
check("thinking event emitted", len(thinks) == 1)
check("thinking text correct", thinks and thinks[0]["text"] == "Let me reason about this.")
check("no content event for pure thinking", not [e for e in events if e["type"] == "content"])


# --------------------------------------------------------------------------
print("stream_parser: text segment -> content event")
text_open = {"type": "patch", "v": [
    {"o": "a", "p": "/s/-", "v": {"type": "text", "value": []}}
]}
text_body = {"type": "patch", "v": [
    {"o": "x", "p": "/s/0/value/0", "v": "Direct answer text."}
]}
events = list(sp.parse_stream(_ndjson(text_open, text_body)))
conts = [e for e in events if e["type"] == "content"]
check("content event emitted", len(conts) == 1)
check("content text correct", conts and conts[0]["text"] == "Direct answer text.")


# --------------------------------------------------------------------------
print("stream_parser: <lang> markup is stripped")
lang_open = {"type": "patch", "v": [
    {"o": "a", "p": "/s/-", "v": {"type": "text", "value": []}}
]}
lang_body = {"type": "patch", "v": [
    {"o": "x", "p": "/s/0/value/0", "v": "<lang primary=\"en\">Clean text</lang>"}
]}
events = list(sp.parse_stream(_ndjson(lang_open, lang_body)))
conts = [e for e in events if e["type"] == "content"]
check("lang tags stripped from content", conts and conts[0]["text"] == "Clean text")


# --------------------------------------------------------------------------
print("stream_parser: search patch -> search event, no content leak")
search_patch = {"type": "patch", "v": [
    {"o": "a", "p": "/s/-", "v": {"type": "search", "value": {"queries": ["notion api"]}}}
]}
events = list(sp.parse_stream(_ndjson(search_patch)))
searches = [e for e in events if e["type"] == "search"]
check("search event emitted", len(searches) == 1)
check("search carries the query", searches and searches[0]["data"].get("queries") == ["notion api"])
check("no content leaked from search JSON", not [e for e in events if e["type"] == "content"])


# --------------------------------------------------------------------------
print("stream_parser: malformed / blank lines are skipped")
events = list(sp.parse_stream(["", b"", "not json", json.dumps({"type": "markdown-chat", "value": "ok"})]))
check("survives junk, still parses good line", events and events[-1]["text"] == "ok")


# --------------------------------------------------------------------------
print("translate: _final_suffix edge cases")
check("empty streamed -> full final", t._final_suffix("", "abc") == "abc")
check("final extends streamed -> suffix", t._final_suffix("ab", "abc") == "c")
check("final == streamed -> empty", t._final_suffix("abc", "abc") == "")
check("mismatch -> empty (trust live stream)", t._final_suffix("xy", "abc") == "")
check("no final -> empty", t._final_suffix("abc", "") == "")


# --------------------------------------------------------------------------
print("translate: stream_openai_chunks (thinking live + final-as-content)")
ev = [
    {"type": "thinking", "text": "reasoning..."},
    {"type": "final_content", "text": "Final answer."},
]
chunks = list(t.stream_openai_chunks(ev, model="opus-4.8", completion_id="cid", created=123))
check("all chunks are chat.completion.chunk", all(c["object"] == "chat.completion.chunk" for c in chunks))
check("first chunk advertises assistant role", chunks[0]["choices"][0]["delta"].get("role") == "assistant")
check("reasoning_content streamed",
      any((c["choices"][0]["delta"].get("reasoning_content") or "").strip() == "reasoning..." for c in chunks))
check("final emitted as content (no content was streamed)",
      any(c["choices"][0]["delta"].get("content") == "Final answer." for c in chunks))
check("last chunk has finish_reason stop", chunks[-1]["choices"][0]["finish_reason"] == "stop")
check("completion id + created propagate", chunks[0]["id"] == "cid" and chunks[0]["created"] == 123)


print("translate: stream_openai_chunks (content streamed, final == streamed -> no dupe)")
ev = [
    {"type": "content", "text": "Hello "},
    {"type": "content", "text": "world"},
    {"type": "final_content", "text": "Hello world"},
]
chunks = list(t.stream_openai_chunks(ev, model="m"))
content_pieces = [c["choices"][0]["delta"]["content"] for c in chunks
                  if c["choices"][0]["delta"].get("content") is not None]
check("streamed content preserved, no duplication", "".join(content_pieces) == "Hello world")


print("translate: stream_openai_chunks (content streamed, final extends -> suffix only)")
ev = [
    {"type": "content", "text": "Hello"},
    {"type": "final_content", "text": "Hello world"},
]
chunks = list(t.stream_openai_chunks(ev, model="m"))
content_pieces = [c["choices"][0]["delta"]["content"] for c in chunks
                  if c["choices"][0]["delta"].get("content") is not None]
check("suffix appended once", "".join(content_pieces) == "Hello world")


# --------------------------------------------------------------------------
print("translate: collect_completion (non-streaming object)")
ev = [
    {"type": "thinking", "text": "think A"},
    {"type": "thinking", "text": " think B"},
    {"type": "final_content", "text": "The answer."},
]
obj = t.collect_completion(ev, model="opus-4.8", completion_id="c2", created=7)
check("object is chat.completion", obj["object"] == "chat.completion")
check("content prefers final_content", obj["choices"][0]["message"]["content"] == "The answer.")
check("reasoning_content concatenated", obj["choices"][0]["message"]["reasoning_content"] == "think A think B")
check("finish_reason stop", obj["choices"][0]["finish_reason"] == "stop")
check("usage block present", "usage" in obj)

print("translate: collect_completion (no final -> joined content)")
ev = [
    {"type": "content", "text": "part1 "},
    {"type": "content", "text": "part2"},
]
obj = t.collect_completion(ev, model="m")
check("content falls back to streamed", obj["choices"][0]["message"]["content"] == "part1 part2")
check("no reasoning_content when none", "reasoning_content" not in obj["choices"][0]["message"])


# --------------------------------------------------------------------------
print("end-to-end: parser -> translation (record-map answer becomes content)")
lines = _ndjson(think_open, think_text, record_map)
parsed = list(sp.parse_stream(lines))
obj = t.collect_completion(parsed, model="opus-4.8")
check("e2e content is the record-map answer", obj["choices"][0]["message"]["content"] == "The answer is 42.")
check("e2e reasoning captured", obj["choices"][0]["message"].get("reasoning_content") == "Let me reason about this.")


# --------------------------------------------------------------------------
print("translate: reasoning de-duplication (overlapping thought-summary snapshots)")
# Gemini-family models re-emit prior thought blocks verbatim; keep first only.
dup_ev = [
    {"type": "thinking", "text": "**A**\n\nbody a\n\n"},
    {"type": "thinking", "text": "**B**\n\nbody b\n\n"},
    {"type": "thinking", "text": "**A**\n\nbody a\n\n"},   # exact dupe -> dropped
    {"type": "thinking", "text": "**C**\n\nbody c"},
    {"type": "final_content", "text": "Answer."},
]
obj = t.collect_completion(list(dup_ev), model="m")
reasoning = obj["choices"][0]["message"]["reasoning_content"]
check("collect_completion drops duplicate reasoning blocks",
      reasoning == "**A**\n\nbody a\n\n**B**\n\nbody b\n\n**C**\n\nbody c")
check("collect_completion keeps each unique block exactly once",
      reasoning.count("**A**") == 1 and reasoning.count("body a") == 1)

chunks = list(t.stream_openai_chunks(list(dup_ev), model="m"))
streamed_reasoning = "".join(
    (c["choices"][0]["delta"].get("reasoning_content") or "") for c in chunks)
check("stream drops duplicate reasoning blocks",
      streamed_reasoning.count("**A**") == 1 and streamed_reasoning.count("body a") == 1)
check("stream keeps all unique blocks",
      all(b in streamed_reasoning for b in ("**A**", "**B**", "**C**", "body c")))
reasoning_idx = next(i for i, c in enumerate(chunks)
                     if c["choices"][0]["delta"].get("reasoning_content"))
content_idx = next(i for i, c in enumerate(chunks)
                   if c["choices"][0]["delta"].get("content"))
check("reasoning streamed before answer", reasoning_idx < content_idx)


print()
if _failures:
    print(f"{len(_failures)} CHECK(S) FAILED: {_failures}")
    sys.exit(1)
print("ALL_PHASE4_OFFLINE_OK")
