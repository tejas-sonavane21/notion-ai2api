"""Model registry: live, surface-aware, content-addressed per space.

This is the fix for both donor bugs:
  * notion2api hardcodes a MODEL_MAP (alias -> codename) and a `get_thread_type`
    that only special-cases the `vertex-` prefix. That map is wrong the moment
    Notion changes a model's surfaces (e.g. it sends customAgent-only models as
    `workflow`).
  * notion_manager's FetchModels keeps only 4 fields and discards the surfaces.

Instead we read the FULL `getAvailableModels` response per space, keep every
field, and route by the surfaces the model actually declares.

Surface rule (locked):
  - workflow present (with/without markdownChat) -> "workflow"
  - only markdownChat present                    -> "markdown-chat"
  - customAgent is NEVER selected
  - customAgent-only or disabled                 -> unusable (request rejected)

Live shape notes (from a real getAvailableModels capture):
  * Each record always carries the keys `workflow`, `markdownChat`,
    `customAgent`, but the VALUE is `null` when the surface is unsupported.
    Presence therefore means "value is not null", not "key exists".
  * `workflow`/`customAgent` values carry `finalModelName`; `markdownChat` does
    not (only `{beta}`).
  * A top-level `restrictedAccessModelsInPickerConfig` lists disabled models
    with a `disabledReason`; its `codename` is the BASE codename (e.g.
    "acai-budino") while the model record uses a suffixed codename
    ("acai-budino-high").

The pure pieces (slugify, parse, fingerprint, pick_surface, ingest) are
importable and unit-testable without network or curl_cffi. Only
`refresh_for_space` touches the wire.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..auth.credentials import AccountCredential
from ..config import get_settings
from ..notion import transport

# Surfaces we will actually drive. customAgent is intentionally excluded:
# it requires creating a Notion custom agent, which this proxy never does.
USABLE_SURFACES = ("workflow", "markdownChat")
ALL_SURFACES = ("workflow", "markdownChat", "customAgent")


class ModelNotFoundError(KeyError):
    """Requested model id/codename is not in the space's model list."""


class ModelNotUsableError(ValueError):
    """Model exists but exposes no surface we can drive (customAgent-only/disabled)."""


@dataclass
class ModelRecord:
    codename: str          # Notion internal codename, e.g. "ambrosia-tart-high"
    friendly: str          # human label, e.g. "Opus 4.8"
    id: str                # OpenAI-facing id, slug(friendly), e.g. "opus-4.8"
    family: str = ""        # modelFamily, e.g. "anthropic"
    display_group: str = ""  # "fast" | "intelligent"
    is_disabled: bool = False
    disabled_reason: Optional[str] = None
    surfaces: Dict[str, dict] = field(default_factory=dict)
    raw: dict = field(default_factory=dict)

    def has_surface(self, name: str) -> bool:
        return bool(self.surfaces.get(name, {}).get("present"))

    @property
    def usable(self) -> bool:
        if self.is_disabled:
            return False
        return any(self.has_surface(s) for s in USABLE_SURFACES)


_SLUG_STRIP = re.compile(r"[^a-z0-9.\- ]+")
_SLUG_MULTISPACE = re.compile(r"\s+")


def slugify(model_message: str) -> str:
    """Human-readable model name -> stable API id.

    Rule: lowercase, spaces -> '-', keep dots, drop other punctuation, collapse
    repeats.
        "Gemini 3.1 Pro" -> "gemini-3.1-pro"
        "Opus 4.8"       -> "opus-4.8"
        "GPT-5.4 Mini"   -> "gpt-5.4-mini"
        "DeepSeek V4 Pro" -> "deepseek-v4-pro"
    """
    s = model_message.strip().lower()
    s = _SLUG_STRIP.sub("", s)
    s = _SLUG_MULTISPACE.sub(" ", s).strip()
    s = s.replace(" ", "-")
    s = re.sub(r"-{2,}", "-", s).strip("-")
    return s


def _match_restricted_reason(
    codename: str, restricted: Dict[str, str]
) -> Optional[str]:
    """Find a disabledReason for a (possibly suffixed) codename.

    The picker config uses the base codename ("acai-budino") while the model
    record uses a suffixed one ("acai-budino-high"). Match exact or base-prefix.
    """
    if codename in restricted:
        return restricted[codename]
    for base, reason in restricted.items():
        if codename == base or codename.startswith(base + "-"):
            return reason
    return None


def parse_models_response(payload: dict) -> Dict[str, ModelRecord]:
    """Parse a raw getAvailableModels payload into {api_id: ModelRecord}.

    Keeps every field (stored under .raw) so nothing is lost for forward-compat.
    """
    models = payload.get("models", []) or []
    restricted_raw = payload.get("restrictedAccessModelsInPickerConfig", []) or []
    restricted = {
        r.get("codename"): r.get("disabledReason")
        for r in restricted_raw
        if r.get("codename")
    }

    table: Dict[str, ModelRecord] = {}
    for m in models:
        codename = m.get("model", "") or ""
        friendly = m.get("modelMessage") or codename
        api_id = slugify(friendly)

        surfaces: Dict[str, dict] = {}
        for s in ALL_SURFACES:
            val = m.get(s)
            present = val is not None
            entry = {"present": present}
            if isinstance(val, dict):
                entry.update(val)
            surfaces[s] = entry

        is_disabled = bool(m.get("isDisabled"))
        disabled_reason = (
            _match_restricted_reason(codename, restricted) if is_disabled else None
        )

        record = ModelRecord(
            codename=codename,
            friendly=friendly,
            id=api_id,
            family=m.get("modelFamily", "") or "",
            display_group=m.get("displayGroup", "") or "",
            is_disabled=is_disabled,
            disabled_reason=disabled_reason,
            surfaces=surfaces,
            raw=m,
        )
        # On the rare slug collision keep the first; codenames stay unique via
        # the codename index built in the registry.
        table.setdefault(api_id, record)
    return table


def fingerprint(table: Dict[str, ModelRecord]) -> str:
    """Stable content hash of a model table.

    Captures the fields that affect routing/visibility (id, codename, which
    surfaces are present, disabled state) so that two spaces returning the same
    catalog collapse onto one shared table, and a surface/disable change yields
    a new fingerprint on refresh.
    """
    sig = [
        [
            r.id,
            r.codename,
            sorted(s for s in ALL_SURFACES if r.has_surface(s)),
            r.is_disabled,
        ]
        for r in sorted(table.values(), key=lambda x: x.id)
    ]
    blob = json.dumps(sig, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def pick_surface(record: ModelRecord) -> str:
    """Pick the Notion thread surface for a model: workflow > markdown-chat.

    Never selects customAgent. Raises ModelNotUsableError for disabled or
    customAgent-only models. Returns "workflow" or "markdown-chat".
    """
    if record.is_disabled:
        raise ModelNotUsableError(
            f"model '{record.id}' is disabled"
            + (f": {record.disabled_reason}" if record.disabled_reason else "")
        )
    if record.has_surface("workflow"):
        return "workflow"
    if record.has_surface("markdownChat"):
        return "markdown-chat"
    raise ModelNotUsableError(
        f"model '{record.id}' is not supported by this proxy "
        f"(only the customAgent surface is available)"
    )


class ModelRegistry:
    """Content-addressed, surface-aware registry.

    Cache shape:
        _by_fingerprint:        fingerprint -> {api_id: ModelRecord}
        _space_to_fingerprint:  space_id    -> fingerprint
    Identical catalogs across accounts share one table object (dedup grouping).
    """

    def __init__(self) -> None:
        self._by_fingerprint: Dict[str, Dict[str, ModelRecord]] = {}
        self._space_to_fingerprint: Dict[str, str] = {}

    # -- network ----------------------------------------------------------
    def _fetch_raw(self, credential: AccountCredential) -> dict:
        session = transport.build_session(credential)
        resp = session.post(
            transport.NOTION_API_BASE + "/getAvailableModels",
            json={"spaceId": credential.space_id},
            timeout=get_settings().request_timeout,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"getAvailableModels failed: HTTP {resp.status_code} "
                f"{resp.text[:200]}"
            )
        return resp.json()

    def refresh_for_space(
        self, space_id: str, credential: AccountCredential
    ) -> str:
        """Fetch live models for the space and reconcile the cache. Returns the
        resulting fingerprint."""
        raw = self._fetch_raw(credential)
        return self.ingest_raw(space_id, raw)

    # -- pure ingest (no network: unit-testable) --------------------------
    def ingest_raw(self, space_id: str, raw: dict) -> str:
        table = parse_models_response(raw)
        fp = fingerprint(table)
        # Dedup: reuse the existing table object if this exact catalog is known.
        if fp not in self._by_fingerprint:
            self._by_fingerprint[fp] = table
        self._space_to_fingerprint[space_id] = fp
        return fp

    # -- lookups ----------------------------------------------------------
    def _table(self, space_id: str) -> Dict[str, ModelRecord]:
        fp = self._space_to_fingerprint.get(space_id)
        if fp is None:
            raise KeyError(f"space {space_id} not loaded; refresh first")
        return self._by_fingerprint[fp]

    def is_loaded(self, space_id: str) -> bool:
        return space_id in self._space_to_fingerprint

    def resolve(
        self,
        space_id: str,
        model_id: str,
        credential: Optional[AccountCredential] = None,
    ) -> ModelRecord:
        """Resolve an OpenAI model id (or raw codename) to a ModelRecord.

        Lazy-loads the space on a cache miss when a credential is provided.
        Matching is EXACT (slug id or codename) -- never fuzzy.
        Raises ModelNotFoundError if the id/codename is unknown.
        """
        if not self.is_loaded(space_id):
            if credential is None:
                raise KeyError(f"space {space_id} not loaded; refresh first")
            self.refresh_for_space(space_id, credential)

        record = self._find(space_id, model_id)
        if record is None and credential is not None:
            # Maybe the catalog changed since last load; refresh once and retry.
            self.refresh_for_space(space_id, credential)
            record = self._find(space_id, model_id)
        if record is None:
            raise ModelNotFoundError(model_id)
        return record

    def _find(self, space_id: str, model_id: str) -> Optional[ModelRecord]:
        table = self._table(space_id)
        if model_id in table:
            return table[model_id]
        for rec in table.values():
            if rec.codename == model_id:
                return rec
        return None

    def list_models(self, space_id: str) -> List[ModelRecord]:
        """Return only callable models (usable surface, not disabled), id-sorted."""
        table = self._table(space_id)
        return sorted(
            (r for r in table.values() if r.usable), key=lambda r: r.id
        )

    def usable_ids(self, space_id: str) -> List[str]:
        return [r.id for r in self.list_models(space_id)]


# Module-level singleton shared by the API routers.
registry = ModelRegistry()
