"""Composite API key parsing.

The client passes its Notion credentials as the OpenAI Bearer token, encoded as
a pipe-delimited composite key:

    token_v2|space_id|user_id|space_view_id[|user_name|user_email]

Pipe `|` is the separator because UUIDs contain hyphens and token_v2 begins with
a version tag like "v02:" / "v03:" (so neither `-` nor `:` are safe separators).

Pure (stdlib only): unit-testable without network or FastAPI.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

SEPARATOR = "|"
# Notion has shipped multiple token generations (v02:, then v03: as of the
# 2024-11-07 token-v3 rollout). Accept any known generation instead of pinning
# one, so a backend rollover never locks every client out.
TOKEN_PREFIXES = ("v02:", "v03:")


class CredentialError(ValueError):
    """Raised when a composite key cannot be parsed."""


@dataclass(frozen=True)
class AccountCredential:
    token_v2: str
    space_id: str
    user_id: str
    space_view_id: Optional[str] = None
    user_name: Optional[str] = None
    user_email: Optional[str] = None


def parse_composite_key(raw: str) -> AccountCredential:
    if not raw or not raw.strip():
        raise CredentialError("empty credential")

    parts = raw.strip().split(SEPARATOR)
    if len(parts) < 3:
        raise CredentialError(
            "composite key must contain at least token_v2|space_id|user_id"
        )

    token_v2 = parts[0].strip()
    space_id = parts[1].strip()
    user_id = parts[2].strip()

    if not token_v2.startswith(TOKEN_PREFIXES):
        raise CredentialError(
            "token_v2 must start with one of: " + ", ".join(TOKEN_PREFIXES)
        )
    if not space_id:
        raise CredentialError("space_id is required")
    if not user_id:
        raise CredentialError("user_id is required")

    def _opt(idx: int) -> Optional[str]:
        if len(parts) > idx and parts[idx].strip():
            return parts[idx].strip()
        return None

    return AccountCredential(
        token_v2=token_v2,
        space_id=space_id,
        user_id=user_id,
        space_view_id=_opt(3),
        user_name=_opt(4),
        user_email=_opt(5),
    )


def format_composite_key(cred: AccountCredential) -> str:
    """Inverse of parse_composite_key. Joins the credential into a Bearer token.

    Trailing optional fields that are empty are dropped, so a credential with no
    user_name/user_email/space_view_id collapses to token_v2|space_id|user_id.
    Round-trips: parse_composite_key(format_composite_key(c)) == c.
    """
    parts = [
        cred.token_v2,
        cred.space_id,
        cred.user_id,
        cred.space_view_id or "",
        cred.user_name or "",
        cred.user_email or "",
    ]
    while len(parts) > 3 and not parts[-1]:
        parts.pop()
    return SEPARATOR.join(parts)
