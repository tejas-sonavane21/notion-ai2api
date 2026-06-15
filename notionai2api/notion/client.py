"""Notion AI client: thread lifecycle + inference streaming.

Adapted from notion2api app/notion_client.py. Unlike the donor, our stateless
default DELETES the thread after a non-stateful completion (the donor leaves it
alive). Skeleton until Phase 3/4.
"""
from __future__ import annotations


class NotionClient:
    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError("Phase 3/4")
