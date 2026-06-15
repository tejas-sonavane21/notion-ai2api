"""FastAPI dependency that turns the Bearer token into an AccountCredential."""
from __future__ import annotations

from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .credentials import AccountCredential, CredentialError, parse_composite_key

_bearer = HTTPBearer(auto_error=False)


def get_credential(
    creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> AccountCredential:
    if creds is None or not creds.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="missing bearer credential (composite Notion key)",
        )
    try:
        return parse_composite_key(creds.credentials)
    except CredentialError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)
        ) from exc
