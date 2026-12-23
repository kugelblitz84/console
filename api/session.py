"""Process-local anonymous sessions. Run the API with a single worker."""

from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from secrets import token_urlsafe
from threading import Lock
from time import monotonic

from fastapi import HTTPException, Request, Response

from LLM_client.history_cache import clear_history

MAX_SESSIONS = 100
SESSION_TTL = 3600
MAX_CONCURRENT_REQUESTS = 5


@dataclass
class Session:
    last_access: float
    busy: bool = False


_sessions: OrderedDict[str, Session] = OrderedDict()
_lock = Lock()


def _remove(session_id: str) -> None:
    del _sessions[session_id]
    clear_history(session_id)


def _reserve(cookie: str | None) -> tuple[str, bool]:
    """Called under the registry lock. Return the session ID and whether it is new."""
    now = monotonic()
    for key, session in list(_sessions.items()):
        if now - session.last_access < SESSION_TTL:
            break
        if not session.busy:
            _remove(key)

    existing = _sessions.get(cookie) if cookie is not None else None
    if existing and existing.busy:
        raise HTTPException(409, "This session is already processing a question.")
    if sum(session.busy for session in _sessions.values()) >= MAX_CONCURRENT_REQUESTS:
        raise HTTPException(503, "Server is busy. Please try again shortly.")

    if cookie is not None and existing:
        existing.busy = True
        return cookie, False

    if len(_sessions) >= MAX_SESSIONS:
        oldest = next((key for key, s in _sessions.items() if not s.busy), None)
        if oldest is None:
            raise HTTPException(503, "All sessions are busy.")
        _remove(oldest)

    session_id = token_urlsafe(32)
    _sessions[session_id] = Session(now, busy=True)
    return session_id, True


@contextmanager
def question_session(request: Request, response: Response) -> Iterator[str]:
    with _lock:
        session_id, is_new = _reserve(request.cookies.get("session_id"))

    # Keep the session reserved without holding the registry lock during QA.
    completed = False
    try:
        yield session_id
        response.set_cookie(
            "session_id",
            session_id,
            max_age=SESSION_TTL,
            httponly=True,
            secure=request.url.scheme == "https",
            samesite="lax",
        )
        completed = True
    finally:
        with _lock:
            session = _sessions[session_id]
            session.busy = False
            if completed:
                session.last_access = monotonic()
                _sessions.move_to_end(session_id)
            elif is_new:
                _remove(session_id)
