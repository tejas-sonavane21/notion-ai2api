"""/v1/chat/completions router: OpenAI-compatible chat over Notion AI (Phase 4).

* `stream=false` -> one `chat.completion` JSON object (content + reasoning_content).
* `stream=true`  -> `text/event-stream` of `chat.completion.chunk` objects,
                    terminated by the OpenAI `data: [DONE]` sentinel.

The upstream POST is made eagerly (client.start_inference) so model/upstream
errors map to a clean HTTP error BEFORE any streaming body is committed. The
thread is always deleted afterwards (stateless; auth is Phase 5, history Phase 7).
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, Generator, List

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse, StreamingResponse

from ..auth.credentials import AccountCredential
from ..auth.dependency import get_credential
from ..models.registry import ModelNotFoundError, ModelNotUsableError
from ..notion import stream_parser as _stream_parser
from ..notion.client import (
    NotionClient,
    NotionInferenceError,
    SystemPromptWithoutContextPageError,
    SystemPromptWithoutIntegrationTokenError,
)
from ..notion.instruction_page import InstructionPageWriteError
from ..translate import notion_to_openai as _t
from .schemas import ChatCompletionRequest

logger = logging.getLogger("notionai2api.api.chat")
router = APIRouter()


def _messages_as_dicts(body: ChatCompletionRequest) -> List[Dict[str, Any]]:
    """OpenAI request messages -> the plain dicts normalize_messages expects."""
    return [{"role": m.role, "content": m.content} for m in body.messages]


def _error_json(status_code: int, message: str, err_type: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": err_type}},
    )


def _sse(obj: Dict[str, Any]) -> str:
    return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


def _is_reconnect(body: ChatCompletionRequest) -> bool:
    """True when the client is reconnecting to an existing Notion thread."""
    nt = body.notion_thread
    return bool(isinstance(nt, dict) and str(nt.get("thread_id") or "").strip())


def _reconnect_payload(thread_id: str, space_id: str) -> Dict[str, Any]:
    """Identifiers the client passes back (as notion_thread) to keep chatting."""
    return {"thread_id": thread_id, "space_id": space_id}


def _reconnect_event(model: str, thread_id: str, space_id: str) -> Dict[str, Any]:
    """Trailing, chunk-shaped SSE event carrying the reconnect identifiers.

    choices is empty (like an OpenAI usage-only chunk) so stock SDKs ignore it,
    while history-aware clients can read the extra `notion_thread` field.
    """
    return {
        "id": _t.new_completion_id(),
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [],
        "notion_thread": _reconnect_payload(thread_id, space_id),
    }


def _stream_response(
    client: NotionClient, body: ChatCompletionRequest, info: Dict[str, Any],
    *, keep_alive: bool, space_id: str, include_usage: bool = False,
) -> StreamingResponse:
    """Wrap an already-open upstream response as an OpenAI SSE stream.

    The eager start_inference() POST has already run in the caller, so a
    model/upstream error became a clean HTTP status before we got here. When the
    client opted into history we keep the thread alive and append a final event
    with the reconnect identifiers; otherwise the thread is deleted.
    """
    resp = info["resp"]
    thread_id = info["thread_id"]

    def gen() -> Generator[str, None, None]:
        try:
            events = _stream_parser.parse_stream(resp.iter_lines())
            for chunk in _t.stream_openai_chunks(
                events, model=body.model, include_usage=include_usage):
                yield _sse(chunk)
            if keep_alive:
                yield _sse(_reconnect_event(body.model, thread_id, space_id))
            yield "data: [DONE]\n\n"
        finally:
            try:
                resp.close()
            except Exception:
                pass
            if not keep_alive:
                client.delete_thread(thread_id)

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.post("/chat/completions")
def chat_completions(
    body: ChatCompletionRequest,
    credential: AccountCredential = Depends(get_credential),
):
    client = NotionClient(credential)
    messages = _messages_as_dicts(body)
    # Keep the Notion thread alive when the client opts into server-side history
    # OR is reconnecting to an existing thread; otherwise stay stateless.
    keep_alive = bool(body.notion_history) or _is_reconnect(body)
    space_id = credential.space_id
    try:
        # Eager upstream POST: registry/inference errors surface HERE (before any
        # SSE body is committed) and map to a clean 4xx/502.
        info = client.start_inference(
            model=body.model, messages=messages, notion_thread=body.notion_thread,
        )
    except ModelNotFoundError as exc:
        return _error_json(status.HTTP_404_NOT_FOUND, str(exc), "model_not_found")
    except ModelNotUsableError as exc:
        return _error_json(status.HTTP_400_BAD_REQUEST, str(exc), "model_not_usable")
    except SystemPromptWithoutContextPageError as exc:
        return _error_json(
            status.HTTP_400_BAD_REQUEST, str(exc), "missing_context_page")
    except SystemPromptWithoutIntegrationTokenError as exc:
        return _error_json(
            status.HTTP_400_BAD_REQUEST, str(exc), "missing_integration_token")
    except InstructionPageWriteError as exc:
        message = str(exc)
        if getattr(exc, "body_excerpt", ""):
            message = f"{message} :: {exc.body_excerpt}"
        return _error_json(
            status.HTTP_502_BAD_GATEWAY, message, "instruction_page_write_failed")
    except NotionInferenceError as exc:
        message = str(exc)
        if getattr(exc, "body_excerpt", ""):
            message = f"{message} :: {exc.body_excerpt}"
        return _error_json(status.HTTP_502_BAD_GATEWAY, message, "upstream_error")
    except ValueError as exc:  # e.g. bad surface override
        return _error_json(status.HTTP_400_BAD_REQUEST, str(exc), "bad_request")

    if body.stream:
        include_usage = bool(
            body.stream_options and body.stream_options.include_usage)
        return _stream_response(
            client, body, info, keep_alive=keep_alive, space_id=space_id,
            include_usage=include_usage)

    # Non-streaming: drain + parse the same upstream response, then aggregate.
    resp = info["resp"]
    thread_id = info["thread_id"]
    try:
        events = list(_stream_parser.parse_stream(resp.iter_lines()))
        obj = _t.collect_completion(events, model=body.model)
        if keep_alive:
            obj["notion_thread"] = _reconnect_payload(thread_id, space_id)
        return JSONResponse(obj)
    finally:
        try:
            resp.close()
        except Exception:
            pass
        if not keep_alive:
            client.delete_thread(thread_id)
