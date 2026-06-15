"""Notion transcript builders (config / context / transcript values).

Studied from notion_manager internal/proxy/notion.go (buildConfigValue,
buildContextValue, buildFullTranscript, buildPartialTranscript) and
re-implemented in Python with the surface-routing bug fixed (we never hardcode
ThreadType="workflow"; the surface comes from the model registry). Skeleton
until Phase 3.
"""
from __future__ import annotations


def build_config_value(*args, **kwargs):
    raise NotImplementedError("Phase 3")


def build_context_value(*args, **kwargs):
    raise NotImplementedError("Phase 3")


def build_transcript(*args, **kwargs):
    raise NotImplementedError("Phase 3")
