"""/v1/models router (stub until Phase 2).

When implemented, GET /v1/models will (a) re-fetch getAvailableModels for the
caller's space, (b) reconcile the content-addressed cache, and (c) return only
workflow/markdown-capable, non-disabled models by their generated API ids.
`?refresh=1` forces the same reconcile.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse

from ..auth.credentials import AccountCredential
from ..auth.dependency import get_credential

router = APIRouter()


@router.get("/models")
def list_models(
    refresh: int = 0,
    credential: AccountCredential = Depends(get_credential),
) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        content={
            "error": {
                "message": "models listing not implemented yet (Phase 2)",
                "type": "not_implemented",
            }
        },
    )
