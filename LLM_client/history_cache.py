from collections import deque
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage


MAX_HISTORY_LENGTH = 10
CONSOLE_SESSION = "console"
_sessions: dict[tuple[str, str | None], deque[BaseMessage]] = {}
_roles = {"human": HumanMessage, "ai": AIMessage, "system": SystemMessage}


def get_history(session_id: str, document_id: str | None = None) -> list[BaseMessage]:
    return list(_sessions.get((session_id, document_id), ()))


def append_message(
    session_id: str,
    message: str,
    message_type: Literal["human", "ai", "system"],
    document_id: str | None = None,
) -> None:
    if message_type not in _roles:
        raise ValueError(f"Invalid message type: {message_type}")
    history = _sessions.setdefault((session_id, document_id), deque(maxlen=MAX_HISTORY_LENGTH))
    history.append(_roles[message_type](content=message))


def clear_history(session_id: str) -> str:
    for key in list(_sessions):
        if key[0] == session_id:
            del _sessions[key]
    return "Session history cleared successfully."
