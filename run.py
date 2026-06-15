"""notionai2api — entrypoint.

Boots the FastAPI app with uvicorn. Intentionally tiny: this project is a simple
app, not a packaged library (no pyproject, no console-scripts, no deploy.sh).

    python run.py
"""
from __future__ import annotations

import uvicorn

from notionai2api.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "notionai2api.server:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
        reload=False,
    )


if __name__ == "__main__":
    main()
