"""/v1/threads router: delete a server-side conversation thread (Phase 7).

Server-side history is opt-in (see api/chat.py): when a client sends
`notion_history: true` or reconnects with `notion_thread`, the proxy keeps the
Notion thread alive instead of deleting it. When the client is done with that
conversation it calls:

    DELETE /v1/threads/{thread_id}

which sets the Notion thread `alive=False` (the same cleanup the stateless path
does automatically). The space is taken from the bearer credential, so a caller
can only delete threads inside its own space -- the thread_id alone is not
enough to touch another account.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from ..auth.credentials import AccountCredential
from ..auth.dependency import get_credential
from ..notion.client import NotionClient

router = APIRouter()


@router.delete("/threads/{thread_id}")
def delete_thread(
    thread_id: str,
    credential: AccountCredential = Depends(get_credential),
) -> JSONResponse:
    """Delete (set alive=False) a Notion thread the client kept alive.

    Mirrors OpenAI's delete-object response shape. `deleted` reflects whether the
    upstream saveTransactions call succeeded; the operation is idempotent, so
    deleting an already-dead or unknown thread is still a 200 with deleted state.
    """
    client = NotionClient(credential)
    deleted = client.delete_thread(thread_id)
    return JSONResponse(
        {"id": thread_id, "object": "thread.deleted", "deleted": deleted}
    )
