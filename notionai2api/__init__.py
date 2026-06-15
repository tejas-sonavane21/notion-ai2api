"""notionai2api — an OpenAI-compatible inference proxy in front of Notion AI chat.

Pure inference gateway: no account pooling, no rotation, no server-side history.
The client passes its Notion composite key as the OpenAI Bearer token, and owns
any conversation state. See docs/ for the full design.
"""

__version__ = "0.0.1"
