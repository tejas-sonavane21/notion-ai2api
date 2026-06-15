"""Smoke test: hit the running proxy with the stock `openai` Python SDK.

Run manually after the server is up (Phase 5). Skeleton.

Example (once implemented):
    from openai import OpenAI
    client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="<composite-key>")
    print(client.models.list())
    print(client.chat.completions.create(model="opus-4.8", messages=[...]))
"""
from __future__ import annotations


def main() -> None:
    raise NotImplementedError("Phase 5: openai SDK round-trip")


if __name__ == "__main__":
    main()
