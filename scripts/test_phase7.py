"""Phase 7 OFFLINE test: opt-in server-side history wiring.

Covers the PURE pieces (no network, no FastAPI app needed):
  * resolve_thread_target: stateless default vs reconnect (reuse) decision,
  * build_inference_request: create+parentPointer (new) vs partial (reuse),
  * build_delete_thread_request: the saveTransactions alive=False body,
  * ChatCompletionRequest: the new notion_history flag + notion_thread reconnect.

Run:
    python scripts/test_phase7.py
Expected: each check prints OK and it ends with ALL_PHASE7_OFFLINE_OK.
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from notionai2api.auth.credentials import AccountCredential  # noqa: E402
from notionai2api.notion.client import (  # noqa: E402
    build_delete_thread_request,
    build_inference_request,
    resolve_thread_target,
)
from notionai2api.api.schemas import ChatCompletionRequest  # noqa: E402

_failures = []


def check(name, cond):
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}")
    if not cond:
        _failures.append(name)


CRED = AccountCredential(token_v2="v03:fake", space_id="space-123", user_id="user-abc")

print("history: resolve_thread_target (stateless default)")
fresh = resolve_thread_target(None)
check("creates a new thread", fresh["create_thread"] is True)
check("not reused", fresh["reused"] is False)
check("full (non-partial) transcript", fresh["partial_transcript"] is False)
check("generated thread id present", bool(fresh["thread_id"]))
check("empty dict -> still fresh",
      resolve_thread_target({})["create_thread"] is True)
check("blank thread_id -> fresh",
      resolve_thread_target({"thread_id": "   "})["create_thread"] is True)

print("history: resolve_thread_target (reconnect / reuse)")
reuse = resolve_thread_target({"thread_id": "thr-existing", "space_id": "space-123"})
check("reuses given thread id", reuse["thread_id"] == "thr-existing")
check("does NOT create the thread", reuse["create_thread"] is False)
check("marked reused", reuse["reused"] is True)
check("partial transcript on reuse", reuse["partial_transcript"] is True)

print("history: build_inference_request (new vs reuse)")
new_body = build_inference_request(
    CRED, [{"type": "user", "value": [["hi"]]}], "workflow",
    thread_id="thr-new", create_thread=True, partial_transcript=False)
check("new: createThread true", new_body["createThread"] is True)
check("new: not partial", new_body["isPartialTranscript"] is False)
check("new: has threadParentPointer", "threadParentPointer" in new_body)
check("new: threadId set", new_body["threadId"] == "thr-new")

reuse_body = build_inference_request(
    CRED, [{"type": "user", "value": [["more"]]}], "workflow",
    thread_id="thr-existing", create_thread=False, partial_transcript=True)
check("reuse: createThread false", reuse_body["createThread"] is False)
check("reuse: partial transcript", reuse_body["isPartialTranscript"] is True)
check("reuse: NO threadParentPointer", "threadParentPointer" not in reuse_body)
check("reuse: threadId reused", reuse_body["threadId"] == "thr-existing")

print("history: build_delete_thread_request shape")
dreq = build_delete_thread_request("space-123", "thr-existing")
op = dreq["transactions"][0]["operations"][0]
check("targets the thread table", op["pointer"]["table"] == "thread")
check("targets the thread id", op["pointer"]["id"] == "thr-existing")
check("carries space id", dreq["transactions"][0]["spaceId"] == "space-123")
check("sets alive false", op["args"]["alive"] is False)
check("update command", op["command"] == "update")

print("history: ChatCompletionRequest parses the new fields")
req = ChatCompletionRequest(
    model="gemini-3.1-pro",
    messages=[{"role": "user", "content": "hi"}],
    notion_history=True,
    notion_thread={"thread_id": "thr-1", "space_id": "space-123"},
)
check("notion_history flag set", req.notion_history is True)
check("notion_thread carried", req.notion_thread["thread_id"] == "thr-1")
check("defaults: history off",
      ChatCompletionRequest(model="m",
                            messages=[{"role": "user", "content": "x"}]
                            ).notion_history is False)

print()
if _failures:
    print(f"{len(_failures)} CHECK(S) FAILED: {_failures}")
    sys.exit(1)
print("ALL_PHASE7_OFFLINE_OK")
