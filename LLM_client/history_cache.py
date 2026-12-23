from collections import deque
from threading import Lock

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


MAX_HISTORY_LENGTH = 10
CONSOLE_SESSION = "console"
_sessions: dict[str, deque[BaseMessage]] = {}
_lock = Lock()


def get_history(session_id: str) -> list[BaseMessage]:
    with _lock:
        return list(_sessions.get(session_id, ()))


def append_turn(session_id: str, question: str, answer: str) -> None:
    turn = HumanMessage(content=question), AIMessage(content=answer)
    with _lock:
        if session_id not in _sessions:
            _sessions[session_id] = deque(maxlen=MAX_HISTORY_LENGTH)
        _sessions[session_id].extend(turn)


def clear_history(session_id: str) -> str:
    with _lock:
        _sessions.pop(session_id, None)
    return "Session history cleared successfully."
