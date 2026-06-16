"""Notion transcript builders (config / context / dialog blocks).

PURE: no network, no curl_cffi -> importable and unit-testable on its own.

Re-implemented from the two donor builders, with the surface-routing bug fixed:
  * notion_manager  internal/proxy/notion.go  (buildConfigValue / buildContextValue / buildFullTranscript)
  * notion2api      app/conversation.py        (_build_config_block / _build_context_block)

Key differences from the donors (our design, locked):
  * The config `type` is the surface the model ACTUALLY exposes (chosen by the
    registry's pick_surface), never a hardcoded "workflow". This is the fix for
    the donor bug that sends customAgent-only models down the workflow surface.
  * Pure inference: web search + every agent tool/automation/diff flag is OFF.
  * ASK / read-only by default (useReadOnlyMode=True): the model answers but
    never edits Notion pages.
  * System messages are folded into the first user turn (one combined input),
    matching design 08 sec 3/4 and both donors.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone as _tz
from typing import Any, Dict, List, Optional

from ..auth.credentials import AccountCredential

# Notion thread surfaces we drive. registry.pick_surface returns one of these.
SURFACE_WORKFLOW = "workflow"
SURFACE_MARKDOWN_CHAT = "markdown-chat"

# The context "surface" string is NOT the same as the thread type (config.type).
# CORRECTION (verified 2026-06-16 via browser network capture, NOT the donors):
# the real Notion chat UI sends config.type="workflow" together with
# context.surface="ai_module". The donor builders used "workflows" here, which
# was WRONG. Notion only auto-injects the user's persistent instructions page
# (agent-instruction-state + context_urls auto-load of the instructions page)
# when context.surface == "ai_module". Sending "workflows" silently disables
# instruction-page injection -> persona collapse (model self-IDs as "Notion AI").
# We now send "ai_module" for the workflow thread type to match the chat UI.
_CONTEXT_SURFACE = {
    SURFACE_WORKFLOW: "ai_module",
    SURFACE_MARKDOWN_CHAT: "ai_module",
}

DEFAULT_TIMEZONE = "UTC"
DEFAULT_SPACE_NAME = "Notion"


def _uuid() -> str:
    return str(uuid.uuid4())


def _now_iso() -> str:
    return datetime.now(_tz.utc).isoformat()


def build_config_value(
    model_codename: str,
    surface: str,
    *,
    use_read_only_mode: bool = True,
    use_web_search: bool = False,
) -> Dict[str, Any]:
    """Lean config value for a pure-inference call.

    `surface` is the Notion thread type ("workflow" | "markdown-chat") chosen by
    the registry, NOT hardcoded. All agent tool/automation/diff flags are off so
    the model just answers; useReadOnlyMode keeps it from editing pages.
    """
    return {
        "type": surface,
        "model": model_codename,
        "modelFromUser": True,
        "useWebSearch": use_web_search,
        "useReadOnlyMode": use_read_only_mode,
        "writerMode": False,
        "isCustomAgent": False,
        "isCustomAgentBuilder": False,
        "enableAgentAutomations": False,
        "enableAgentIntegrations": False,
        "enableCustomAgents": False,
        "enableAgentDiffs": False,
        "enableScriptAgent": False,
    }


def build_context_value(
    cred: AccountCredential,
    surface: str,
    *,
    timezone: str = DEFAULT_TIMEZONE,
    current_datetime: Optional[str] = None,
    context_page_id: Optional[str] = None,
) -> Dict[str, Any]:
    value: Dict[str, Any] = {
        "timezone": timezone,
        "userName": cred.user_name or "user",
        "userId": cred.user_id,
        "userEmail": cred.user_email or "",
        "spaceName": DEFAULT_SPACE_NAME,
        "spaceId": cred.space_id,
        "spaceViewId": cred.space_view_id or "",
        "currentDatetime": current_datetime or _now_iso(),
        "surface": _CONTEXT_SURFACE.get(surface, "ai_module"),
    }
    # PERSONA LEVER (verified via browser request capture): when context_page_id
    # points at the account's persistent instructions page AND surface ==
    # "ai_module", the Notion server resolves it as persistent_instructions_page,
    # auto-loads it in the context_urls phase, and injects it as the system
    # persona. Omit the key entirely when unset (default Notion AI behavior).
    if context_page_id:
        value["context_page_id"] = context_page_id
    return value


def _config_block(model_codename, surface, *, use_read_only_mode, use_web_search, block_id=None):
    return {
        "id": block_id or _uuid(),
        "type": "config",
        "value": build_config_value(
            model_codename, surface,
            use_read_only_mode=use_read_only_mode,
            use_web_search=use_web_search,
        ),
    }


def _context_block(cred, surface, *, timezone, current_datetime, block_id=None,
                   context_page_id=None):
    return {
        "id": block_id or _uuid(),
        "type": "context",
        "value": build_context_value(
            cred, surface, timezone=timezone, current_datetime=current_datetime,
            context_page_id=context_page_id,
        ),
    }


def _user_block(content, user_id, *, created_at):
    return {
        "id": _uuid(),
        "type": "user",
        "value": [[content]],
        "userId": user_id,
        "createdAt": created_at,
    }


def _assistant_reply_block(content):
    """First-turn echo of a prior assistant message (history)."""
    return {
        "id": _uuid(),
        "type": "assistant-reply",
        "value": [
            {"type": "agent-inference",
             "value": [{"type": "text", "content": content}]},
        ],
    }


def _compose_system_user(system_text: str, user_text: str) -> str:
    """Fold system instruction(s) into a user turn with explicit delimiters.

    Notion's workflow / markdown-chat surfaces have no native system role, so
    system content must be folded into the user turn. We wrap the ENTIRE system
    prompt in an explicit <SYSTEM INSTRUCTION> ... </SYSTEM INSTRUCTION> block,
    then leave two blank lines before the actual user input. This gives the
    model an unambiguous boundary between meta-instructions (persona, rules)
    and the user's query -- which markedly improves persona adherence.

        <SYSTEM INSTRUCTION>
        {system prompt, verbatim}
        </SYSTEM INSTRUCTION>


        {user input}
    """
    system_text = (system_text or "").strip()
    user_text = user_text or ""
    if not system_text:
        return user_text
    block = f"<SYSTEM INSTRUCTION>\n{system_text}\n</SYSTEM INSTRUCTION>"
    if not user_text:
        return block
    # Closing tag, then two blank lines, then the user input.
    return f"{block}\n\n\n{user_text}"


def build_full_transcript(
    cred: AccountCredential,
    messages: List[Dict[str, str]],
    model_codename: str,
    surface: str,
    *,
    use_read_only_mode: bool = True,
    use_web_search: bool = False,
    timezone: str = DEFAULT_TIMEZONE,
    config_id: Optional[str] = None,
    context_id: Optional[str] = None,
    current_datetime: Optional[str] = None,
    context_page_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Build a complete first-turn transcript: config + context + dialog.

    `messages` are normalized {role, content:str} dicts. System messages are
    folded into the next user turn. Assistant messages become assistant-reply
    blocks (so multi-message history is preserved when sent statelessly).
    """
    now = current_datetime or _now_iso()
    transcript: List[Dict[str, Any]] = [
        _config_block(model_codename, surface,
                      use_read_only_mode=use_read_only_mode,
                      use_web_search=use_web_search, block_id=config_id),
        _context_block(cred, surface, timezone=timezone,
                       current_datetime=now, block_id=context_id,
                       context_page_id=context_page_id),
    ]

    pending_system = ""
    appended_user = False
    for msg in messages:
        role = (msg.get("role") or "").lower()
        content = msg.get("content") or ""
        if role == "system":
            pending_system += (content + "\n")
            continue
        if role == "user":
            content = _compose_system_user(pending_system, content)
            pending_system = ""
            transcript.append(_user_block(content, cred.user_id, created_at=now))
            appended_user = True
        elif role == "assistant":
            transcript.append(_assistant_reply_block(content))

    # System-only transcript -> emit the wrapped system text as the user turn.
    if pending_system:
        transcript.append(_user_block(
            _compose_system_user(pending_system, ""), cred.user_id, created_at=now))
        appended_user = True

    if not appended_user:
        # Guard: Notion needs a trailing user turn to infer against.
        transcript.append(_user_block("continue", cred.user_id, created_at=now))

    return transcript
