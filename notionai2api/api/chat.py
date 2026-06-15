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
from typing import Any, Dict, Generator, List

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse, StreamingResponse

from ..auth.credentials import AccountCredential
from ..auth.dependency import get_credential
from ..models.registry import ModelNotFoundError, ModelNotUsableError
from ..notion import stream_parser as _stream_parser
from ..notion.client import NotionClient, NotionInferenceError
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


def _stream_response(
    client: NotionClient, body: ChatCompletionRequest,
    messages: List[Dict[str, Any]],
) -> StreamingResponse:
    """Build the SSE response. The eager start_inference() POST happens HERE so a
    model/upstream error raises (and is caught by the caller) before we hand a
    200 streaming body to Starlette."""
    info = client.start_inference(model=body.model, messages=messages)
    resp = info["resp"]
    thread_id = info["thread_id"]

    def gen() -> Generator[str, None, None]:
        try:
            events = _stream_parser.parse_stream(resp.iter_lines())
            for chunk in _t.stream_openai_chunks(events, model=body.model):
                yield _sse(chunk)
            yield "data: [DONE]\n\n"
        finally:
            try:
                resp.close()
            except Exception:
                pass
            client.delete_thread(thread_id)

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.post("/chat/completions")
def chat_completions(
    body: ChatCompletionRequest,
    credential: AccountCredential = Depends(get_credential),
):
    client = NotionClient(credential)
    messages = _messages_as_dicts(body)
    try:
        if body.stream:
            return _stream_response(client, body, messages)
        # Non-streaming: drive the same event stream, then aggregate.
        events = list(client.stream_events(model=body.model, messages=messages))
        obj = _t.collect_completion(events, model=body.model)
        return JSONResponse(obj)
    except ModelNotFoundError as exc:
        return _error_json(status.HTTP_404_NOT_FOUND, str(exc), "model_not_found")
    except ModelNotUsableError as exc:
        return _error_json(status.HTTP_400_BAD_REQUEST, str(exc), "model_not_usable")
    except NotionInferenceError as exc:
        message = str(exc)
        if getattr(exc, "body_excerpt", ""):
            message = f"{message} :: {exc.body_excerpt}"
        return _error_json(status.HTTP_502_BAD_GATEWAY, message, "upstream_error")
    except ValueError as exc:  # e.g. bad surface override
        return _error_json(status.HTTP_400_BAD_REQUEST, str(exc), "bad_request")
