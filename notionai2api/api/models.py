"""/v1/models router (Phase 2, implemented).

GET /v1/models is itself a sync op: every call re-fetches getAvailableModels for
the caller's space, reconciles the content-addressed cache, and returns only the
callable models (those exposing `workflow` or `markdown-chat`, not disabled) by
their generated OpenAI ids. `?refresh=1` is accepted for explicitness but the
endpoint always refreshes.
"""
from __future__ import annotations

import time
from typing import Any, Dict, Tuple

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from ..auth.credentials import AccountCredential
from ..auth.dependency import get_credential
from ..models.registry import registry, ModelNotFoundError, ModelNotUsableError
from ..notion.client import NotionClient, NotionInferenceError
from ..api.schemas import ModelCard, ModelList

# Per-(space, model id) cache of a model's STATIC context-window limits. They
# never change for a model, so we probe at most once per process per model.
_LIMITS_CACHE: Dict[Tuple[str, str], Dict[str, Any]] = {}

# Keys that MIGHT already carry context-window numbers in the getAvailableModels
# raw payload. Checked first so we can skip the ping when the data is free.
_RAW_CONTEXT_KEYS = (
    "maxContextTokens", "contextWindow", "maxTokens",
    "contextLength", "max_context_tokens",
)
_RAW_INPUT_KEYS = ("maxInputTokens", "maxInputLength", "max_input_tokens")


def _scan_raw_for_limits(raw: Any) -> Dict[str, Any]:
    """Best-effort recursive scan of a model's raw payload for context limits,
    so the cheaper data source is used before falling back to a live probe."""
    found: Dict[str, Any] = {"max_context_tokens": None, "max_input_tokens": None}

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    if found["max_context_tokens"] is None and k in _RAW_CONTEXT_KEYS:
                        found["max_context_tokens"] = int(v)
                    if found["max_input_tokens"] is None and k in _RAW_INPUT_KEYS:
                        found["max_input_tokens"] = int(v)
                else:
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(raw)
    return found

router = APIRouter()


def _error(status_code: int, message: str, etype: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": etype}},
    )


@router.get("/models")
def list_models(
    refresh: int = 0,
    credential: AccountCredential = Depends(get_credential),
) -> JSONResponse:
    try:
        registry.refresh_for_space(credential.space_id, credential)
    except RuntimeError as exc:
        # transport missing, or non-200 from Notion
        return _error(502, f"upstream model fetch failed: {exc}", "upstream_error")
    except Exception as exc:  # pragma: no cover - defensive
        return _error(500, f"unexpected error: {exc}", "internal_error")

    records = registry.list_models(credential.space_id)
    data = [
        ModelCard(id=r.id, owned_by=f"notion.ai2api:{r.family}" if r.family else "notion.ai2api")
        for r in records
    ]
    return JSONResponse(content=ModelList(data=data).model_dump())


@router.get("/models/{model_id}")
def retrieve_model(
    model_id: str,
    credential: AccountCredential = Depends(get_credential),
) -> JSONResponse:
    """OpenAI 'retrieve model' + context-window enrichment.

    Returns the standard model object plus `context_window` / `max_input_tokens`.
    Custom-agent-only and disabled models stay hidden: registry.resolve() raises
    ModelNotUsableError for them, exactly like the chat path, so the lockout we
    enforce everywhere holds here too.
    """
    try:
        registry.refresh_for_space(credential.space_id, credential)
        record = registry.resolve(credential.space_id, model_id, credential)
    except ModelNotFoundError as exc:
        return _error(404, str(exc), "model_not_found")
    except ModelNotUsableError as exc:
        return _error(400, str(exc), "model_not_usable")
    except RuntimeError as exc:
        return _error(502, f"upstream model fetch failed: {exc}", "upstream_error")
    except Exception as exc:  # pragma: no cover - defensive
        return _error(500, f"unexpected error: {exc}", "internal_error")

    cache_key = (credential.space_id, record.id)
    limits = _LIMITS_CACHE.get(cache_key)
    if limits is None:
        # 1) cheaper source: maybe the raw payload already carries the numbers.
        limits = _scan_raw_for_limits(record.raw)
        # 2) fall back to ONE throwaway 'ping?' inference (limits echo in the
        #    response record-map). Cached so it happens at most once per model.
        if limits["max_context_tokens"] is None:
            try:
                probed = NotionClient(credential).probe_model_limits(record.id)
                for k in ("max_context_tokens", "max_input_tokens"):
                    if probed.get(k) is not None:
                        limits[k] = probed[k]
            except (NotionInferenceError, ModelNotUsableError, ValueError):
                # Leave limits as None; still return a valid model object.
                pass
        _LIMITS_CACHE[cache_key] = limits

    owned_by = (
        f"notion.ai2api:{record.family}" if record.family else "notion.ai2api"
    )
    body = {
        "id": record.id,
        "object": "model",
        "created": int(time.time()),
        "owned_by": owned_by,
        "context_window": limits.get("max_context_tokens"),
        "max_input_tokens": limits.get("max_input_tokens"),
    }
    return JSONResponse(content=body)
