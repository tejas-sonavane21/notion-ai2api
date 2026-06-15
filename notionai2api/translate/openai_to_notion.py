"""Translate OpenAI ChatCompletion requests -> Notion inference inputs.

Combines messages[] into a single combined input string per design 08 sec 3/4
(system + query in ONE message). Skeleton until Phase 3.
"""
from __future__ import annotations


def messages_to_notion_input(*args, **kwargs):
    raise NotImplementedError("Phase 3")
