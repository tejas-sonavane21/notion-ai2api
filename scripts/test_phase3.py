"""Phase 3 OFFLINE test: transcript builders, message normalization, the
runInferenceTranscript body builder, and the ndjson aggregator.

No network, no curl_cffi, no key. The ndjson lines are synthetic but mirror the
real Notion patch / record-map shapes (from the donor stream_parser).

Run:
    python scripts/test_phase3.py
Expected: each check prints OK and it ends with ALL_PHASE3_OFFLINE_OK.
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from notionai2api.auth.credentials import AccountCredential  # noqa: E402
from notionai2api.notion import transcript as T  # noqa: E402
from notionai2api.notion.client import (  # noqa: E402
    aggregate_final_text,
    build_inference_request,
)
from notionai2api.translate.openai_to_notion import (  # noqa: E402
    messages_to_combined_input,
    normalize_messages,
)

CRED = AccountCredential(
    token_v2="v03:fake",
    space_id="space-123",
    user_id="user-abc",
    space_view_id="sv-1",
    user_name="Tester",
    user_email="t@example.com",
)


def test_normalize_messages():
    msgs = [
        {"role": "system", "content": "be terse"},
        {"role": "user", "content": [{"type": "text", "text": "hello "},
                                       {"type": "text", "text": "world"}]},
        {"role": "assistant", "content": "hi"},
    ]
    norm = normalize_messages(msgs)
    assert norm[0] == {"role": "system", "content": "be terse"}
    assert norm[1] == {"role": "user", "content": "hello world"}, norm[1]
    assert norm[2] == {"role": "assistant", "content": "hi"}
    combined = messages_to_combined_input(msgs)
    assert combined.startswith("[System Instructions: be terse]")
    assert "hello world" in combined
    print("normalize_messages OK")


def test_build_transcript_workflow():
    msgs = [
        {"role": "system", "content": "sys-A"},
        {"role": "system", "content": "sys-B"},
        {"role": "user", "content": "question one"},
    ]
    blocks = T.build_full_transcript(
        CRED, normalize_messages(msgs), "ambrosia-tart-high", "workflow",
    )
    cfg, ctx = blocks[0], blocks[1]
    assert cfg["type"] == "config"
    assert cfg["value"]["type"] == "workflow"          # surface, not hardcoded
    assert cfg["value"]["model"] == "ambrosia-tart-high"
    assert cfg["value"]["useReadOnlyMode"] is True       # ASK default
    assert cfg["value"]["useWebSearch"] is False         # pure inference
    assert cfg["value"]["enableAgentAutomations"] is False
    assert ctx["type"] == "context"
    assert ctx["value"]["surface"] == "workflows"        # context-surface mapping
    assert ctx["value"]["userId"] == "user-abc"
    # the two system messages are folded into the single user turn
    user_blocks = [b for b in blocks if b["type"] == "user"]
    assert len(user_blocks) == 1
    folded = user_blocks[0]["value"][0][0]
    # System messages are wrapped in an explicit instruction block, then two
    # blank lines, then the user input (the persona-adherence boundary).
    assert folded == (
        "<SYSTEM INSTRUCTION>\nsys-A\nsys-B\n</SYSTEM INSTRUCTION>\n\n\nquestion one"
    ), repr(folded)
    assert user_blocks[0]["userId"] == "user-abc"
    print("build_full_transcript (workflow) OK")


def test_build_transcript_markdown_and_history():
    msgs = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
    ]
    blocks = T.build_full_transcript(
        CRED, normalize_messages(msgs), "vertex-gemini-2.5-flash", "markdown-chat",
    )
    assert blocks[0]["value"]["type"] == "markdown-chat"
    assert blocks[1]["value"]["surface"] == "ai_module"  # markdown-chat context surface
    types = [b["type"] for b in blocks]
    assert types == ["config", "context", "user", "assistant-reply", "user"], types
    reply = blocks[3]
    assert reply["value"][0]["value"][0]["content"] == "a1"
    print("build_full_transcript (markdown-chat + history) OK")


def test_build_inference_request():
    blocks = T.build_full_transcript(
        CRED, [{"role": "user", "content": "hi"}], "ambrosia-tart-high", "workflow",
    )
    body = build_inference_request(CRED, blocks, "workflow", thread_id="th-1")
    assert body["spaceId"] == "space-123"
    assert body["threadId"] == "th-1"
    assert body["threadType"] == "workflow"
    assert body["createThread"] is True
    assert body["isPartialTranscript"] is False
    assert body["asPatchResponse"] is True
    assert body["threadParentPointer"]["id"] == "space-123"
    assert body["transcript"] is blocks
    assert "traceId" in body and body["traceId"]
    # markdown-chat surface flows through to threadType
    body2 = build_inference_request(CRED, blocks, "markdown-chat",
                                    thread_id="th-2", create_thread=False)
    assert body2["threadType"] == "markdown-chat"
    assert "threadParentPointer" not in body2  # only set when creating
    print("build_inference_request OK")


def test_aggregate_streamed_only():
    # Patches stream text; no record-map -> fall back to concatenation.
    lines = [
        json.dumps({"type": "patch", "v": [
            {"o": "a", "p": "/s/-", "v": {"type": "text",
             "value": [{"type": "text", "content": "Hello "}]}}]}),
        json.dumps({"type": "patch", "v": [
            {"o": "x", "p": "/s/2/value/0/content", "v": "world"}]}),
        "",  # blank line tolerated
        "not-json",  # garbage tolerated
    ]
    res = aggregate_final_text(lines)
    assert res["text"] == "Hello world", res
    assert res["used_record_map"] is False
    assert res["events"] == 2
    print("aggregate (streamed only) OK")


def test_aggregate_prefers_record_map():
    lines = [
        json.dumps({"type": "patch", "v": [
            {"o": "x", "p": "/s/2/value/0/content", "v": "partial junk"}]}),
        json.dumps({"type": "record-map", "recordMap": {"thread_message": {
            "m1": {"value": {"last_edited_time": 10, "value": {"step": {
                "type": "agent-inference",
                "value": [{"type": "text", "content": "thinking text"}]}}}},
            "m2": {"value": {"last_edited_time": 20, "value": {"step": {
                "type": "text", "value": "FINAL ANSWER"}}}},
        }}}),
    ]
    res = aggregate_final_text(lines)
    # text step (priority 350) beats agent-inference (300) -> clean final answer
    assert res["text"] == "FINAL ANSWER", res
    assert res["used_record_map"] is True
    print("aggregate (record-map wins) OK")


def test_aggregate_markdown_chat_event():
    lines = [
        json.dumps({"type": "markdown-chat",
                    "value": [{"type": "text", "content": "md answer"}]}),
    ]
    res = aggregate_final_text(lines)
    assert res["text"] == "md answer", res
    assert res["used_record_map"] is True
    print("aggregate (markdown-chat event) OK")


def main() -> int:
    test_normalize_messages()
    test_build_transcript_workflow()
    test_build_transcript_markdown_and_history()
    test_build_inference_request()
    test_aggregate_streamed_only()
    test_aggregate_prefers_record_map()
    test_aggregate_markdown_chat_event()
    print("ALL_PHASE3_OFFLINE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
