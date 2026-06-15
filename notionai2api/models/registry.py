"""Model registry: live, surface-aware, content-addressed per space.

Implemented here (pure, testable now): slugify() and pick_surface().
Network-bound pieces (fetch from getAvailableModels + fingerprint cache) are
skeletoned and raise NotImplementedError until Phase 2.

Surface rule (locked):
  - supports workflow + markdownChat -> workflow
  - supports only one              -> that one
  - customAgent is NEVER selected
  - customAgent-only or disabled    -> unsupported (request dropped upstream)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Surfaces we will actually drive. customAgent is intentionally excluded.
USABLE_SURFACES = ("workflow", "markdownChat")


@dataclass
class ModelRecord:
    codename: str
    friendly: str
    id: str
    family: str
    display_group: str = ""
    is_disabled: bool = False
    disabled_reason: Optional[str] = None
    surfaces: Dict[str, dict] = field(default_factory=dict)
    raw: dict = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        if self.is_disabled:
            return False
        return any(
            self.surfaces.get(s, {}).get("present") for s in USABLE_SURFACES
        )


_SLUG_STRIP = re.compile(r"[^a-z0-9.\- ]+")
_SLUG_MULTISPACE = re.compile(r"\s+")


def slugify(model_message: str) -> str:
    """Turn a human-readable model name into a stable API id.

    Rule: lowercase, spaces->'-', keep dots, drop other punctuation.
        "Gemini 3.1 Pro" -> "gemini-3.1-pro"
        "Opus 4.8"       -> "opus-4.8"
        "GPT-5.4 Mini"   -> "gpt-5.4-mini"
    """
    s = model_message.strip().lower()
    s = _SLUG_STRIP.sub("", s)
    s = _SLUG_MULTISPACE.sub(" ", s).strip()
    s = s.replace(" ", "-")
    s = re.sub(r"-{2,}", "-", s).strip("-")
    return s


def pick_surface(record: ModelRecord) -> str:
    """Pick the thread surface for a model. workflow > markdown-chat.

    Never selects customAgent. Raises ValueError for unusable models.
    Returns the Notion thread-type string: "workflow" or "markdown-chat".
    """
    if record.is_disabled:
        raise ValueError(
            f"model '{record.id}' is disabled: {record.disabled_reason}"
        )
    has_workflow = record.surfaces.get("workflow", {}).get("present")
    has_markdown = record.surfaces.get("markdownChat", {}).get("present")
    if has_workflow:
        return "workflow"
    if has_markdown:
        return "markdown-chat"
    raise ValueError(
        f"model '{record.id}' is not supported (customAgent-only)"
    )


class ModelRegistry:
    """Content-addressed, surface-aware registry (skeleton; see Phase 2).

    Cache shape:
        _by_fingerprint: fingerprint -> {api_id: ModelRecord}
        _space_to_fingerprint: space_id -> fingerprint
    Identical lists across accounts collapse onto one shared table.
    """

    def __init__(self) -> None:
        self._by_fingerprint: Dict[str, Dict[str, ModelRecord]] = {}
        self._space_to_fingerprint: Dict[str, str] = {}

    def refresh_for_space(self, space_id: str, credential) -> None:
        raise NotImplementedError(
            "Phase 2: fetch getAvailableModels + fingerprint + dedup"
        )

    def resolve(self, space_id: str, model_id: str) -> ModelRecord:
        raise NotImplementedError("Phase 2")

    def list_models(self, space_id: str) -> List[ModelRecord]:
        raise NotImplementedError("Phase 2")
