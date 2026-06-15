"""/v1/chat/completions router (stub until Phase 4/5)."""
from __future__ import annotations

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse

from ..auth.credentials import AccountCredential
from ..auth.dependency import get_credential
from .schemas import ChatCompletionRequest

router = APIRouter()


@router.post("/chat/completions")
def chat_completions(
    body: ChatCompletionRequest,
    credential: AccountCredential = Depends(get_credential),
) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        content={
            "error": {
                "message": "chat/completions not implemented yet (Phase 4/5)",
                "type": "not_implemented",
            }
        },
    )
