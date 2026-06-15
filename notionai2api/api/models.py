"""/v1/models router (Phase 2, implemented).

GET /v1/models is itself a sync op: every call re-fetches getAvailableModels for
the caller's space, reconciles the content-addressed cache, and returns only the
callable models (those exposing `workflow` or `markdown-chat`, not disabled) by
their generated OpenAI ids. `?refresh=1` is accepted for explicitness but the
endpoint always refreshes.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from ..auth.credentials import AccountCredential
from ..auth.dependency import get_credential
from ..models.registry import registry
from ..api.schemas import ModelCard, ModelList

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
