"""HTTP/TLS transport with Chrome impersonation (curl_cffi).

Replaces notion2api's cloudscraper and notion_manager's uTLS+http2 stack with a
single Python dependency. Skeleton until Phase 1.
"""
from __future__ import annotations


def build_session():
    raise NotImplementedError(
        "Phase 1: curl_cffi Session(impersonate='chrome')"
    )
