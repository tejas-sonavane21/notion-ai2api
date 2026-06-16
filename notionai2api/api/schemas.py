"""OpenAI-compatible request/response schemas (subset; expanded in later phases)."""
from __future__ import annotations

from typing import Any, List, Optional

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str
    content: Any = None


class StreamOptions(BaseModel):
    # OpenAI: when include_usage is true, the stream appends a final usage chunk.
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    stream: bool = False
    temperature: Optional[float] = None
    # Opt-in server-side history. When true, the proxy keeps the Notion thread
    # alive and returns reconnect identifiers; the client owns persistence.
    notion_history: bool = False
    # Opt-in stateful reconnect identifiers (client-owned). The proxy stores
    # NOTHING; if present, it reuses the referenced Notion thread.
    notion_thread: Optional[dict] = None
    # OpenAI stream_options; we honor include_usage to append a usage chunk.
    stream_options: Optional[StreamOptions] = None


class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = 0
    owned_by: str = "notion.ai2api"


class ModelList(BaseModel):
    object: str = "list"
    data: List[ModelCard] = Field(default_factory=list)
