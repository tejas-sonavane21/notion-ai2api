"""Composite API key parsing.

The client passes its Notion credentials as the OpenAI Bearer token, encoded as
a pipe-delimited composite key. The first three fields are REQUIRED and
positional; everything after them is an optional, **order-independent** labeled
segment of the form `<label>=<value>`:

    token_v2|space_id|user_id[|cp=<page_id>|it=<ntn_token>|sv=<space_view_id>|un=<name>|ue=<email>]

Labels:
    cp = context_page_id  (the account's persistent "AI Instructions" page;
                           normalized to dashed UUID form on parse)
    it = integration_token (Notion internal integration token `ntn_...`; used to
                           overwrite the context page via the official API when a
                           request carries a system prompt)
    sv = space_view_id
    un = user_name
    ue = user_email

Why labeled: the optional fields used to be positional, so you could not supply
`user_email` without also padding `space_view_id`/`user_name`. Adding a fifth
optional (context_page_id) made that worse. Labels remove the ordering coupling.

Backward compatibility: older keys used positional optionals
(`...|space_view_id|user_name|user_email`). If the FIRST optional segment is NOT
labeled (no two-letter `xx=` prefix), the whole tail is parsed positionally as
before. Legacy keys cannot carry a context_page_id (the feature postdates them).

Pipe `|` is the separator because UUIDs contain hyphens and token_v2 begins with
a version tag like "v02:" / "v03:" (so neither `-` nor `:` are safe separators).

Pure (stdlib + the project's page-id normalizer): unit-testable without network
or FastAPI.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from ..config import normalize_page_id

SEPARATOR = "|"
# Notion has shipped multiple token generations (v02:, then v03: as of the
# 2024-11-07 token-v3 rollout). Accept any known generation instead of pinning
# one, so a backend rollover never locks every client out.
TOKEN_PREFIXES = ("v02:", "v03:")

# Optional labeled-segment scheme. Two-letter labels keep the key compact.
_LABEL_RE = re.compile(r"^([a-z]{2})=(.*)$", re.DOTALL)
_LABEL_TO_FIELD = {
    "cp": "context_page_id",
    "it": "integration_token",
    "sv": "space_view_id",
    "un": "user_name",
    "ue": "user_email",
}
_FIELD_TO_LABEL = {v: k for k, v in _LABEL_TO_FIELD.items()}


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
    # The account's persistent "AI Instructions" page id (canonical dashed UUID),
    # used as context.context_page_id to route a per-request system prompt to the
    # Notion server-side persona channel. None when the key carries no `cp=`
    # segment -- in which case a request that includes a system prompt is
    # rejected upstream (clean contract), and system-less requests are unaffected.
    context_page_id: Optional[str] = None
    # The account's Notion internal integration token (`ntn_...`), carried in the
    # key as `it=`. Used ONLY to overwrite the context page via the official API
    # when a request includes a system prompt (Phase B persona injection). None
    # when the key has no `it=` segment -> a system-prompt request is rejected
    # upstream with a clear contract error; system-less requests are unaffected.
    integration_token: Optional[str] = None


def _looks_labeled(segment: str) -> bool:
    return bool(_LABEL_RE.match(segment.strip()))


def _parse_labeled_tail(tail: List[str]) -> Dict[str, Optional[str]]:
    fields: Dict[str, Optional[str]] = {}
    for seg in tail:
        seg = seg.strip()
        if not seg:
            continue
        m = _LABEL_RE.match(seg)
        if not m:
            raise CredentialError(
                f"malformed labeled key segment {seg!r} "
                f"(expected '<label>=<value>')"
            )
        label, value = m.group(1), m.group(2).strip()
        field = _LABEL_TO_FIELD.get(label)
        if field is None:
            # Forward-compatible: ignore unknown labels rather than hard-fail,
            # so a newer client can add segments without breaking older proxies.
            continue
        fields[field] = value or None
    return fields


def _parse_positional_tail(tail: List[str]) -> Dict[str, Optional[str]]:
    """Legacy positional optionals: space_view_id, user_name, user_email."""
    def _opt(idx: int) -> Optional[str]:
        if len(tail) > idx and tail[idx].strip():
            return tail[idx].strip()
        return None
    return {
        "space_view_id": _opt(0),
        "user_name": _opt(1),
        "user_email": _opt(2),
    }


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

    tail = parts[3:]
    # The FIRST optional segment decides labeled vs legacy positional parsing.
    if tail and _looks_labeled(tail[0]):
        fields = _parse_labeled_tail(tail)
    else:
        fields = _parse_positional_tail(tail)

    context_page_id = fields.get("context_page_id")
    if context_page_id:
        # Accept dashed / dashless / full-URL forms; canonicalize to dashed UUID.
        # A non-empty but malformed cp= is a client error -> CredentialError(401).
        try:
            context_page_id = normalize_page_id(context_page_id)
        except ValueError as exc:
            raise CredentialError(f"invalid cp= context_page_id: {exc}") from exc

    return AccountCredential(
        token_v2=token_v2,
        space_id=space_id,
        user_id=user_id,
        space_view_id=fields.get("space_view_id"),
        user_name=fields.get("user_name"),
        user_email=fields.get("user_email"),
        context_page_id=context_page_id,
        integration_token=fields.get("integration_token"),
    )


def format_composite_key(cred: AccountCredential) -> str:
    """Inverse of parse_composite_key. Joins the credential into a Bearer token.

    When context_page_id is present the optional tail is emitted in the labeled
    form (cp=/sv=/un=/ue=, in that stable order); otherwise the legacy positional
    tail is emitted so pre-existing keys round-trip byte-for-byte. In both cases
    parse_composite_key(format_composite_key(c)) == c.
    """
    head = [cred.token_v2, cred.space_id, cred.user_id]

    if cred.context_page_id or cred.integration_token:
        tail: List[str] = []
        for field in (
            "context_page_id", "integration_token",
            "space_view_id", "user_name", "user_email",
        ):
            value = getattr(cred, field)
            if value:
                tail.append(f"{_FIELD_TO_LABEL[field]}={value}")
        return SEPARATOR.join(head + tail)

    # Legacy positional emission (no context_page_id present).
    parts = head + [
        cred.space_view_id or "",
        cred.user_name or "",
        cred.user_email or "",
    ]
    while len(parts) > 3 and not parts[-1]:
        parts.pop()
    return SEPARATOR.join(parts)
