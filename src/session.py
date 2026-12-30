"""Per-workspace chat archive. Fresh conversations have no file until saved."""

import json
import os
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path

from src import config, context_view

_enabled = True
_active = None


def fresh():
    global _active
    _active = None
    context_view.reset()


def set_session_enabled(enabled: bool) -> None:
    global _enabled
    _enabled = enabled
    fresh()


def session_enabled() -> bool:
    return _enabled


def _directory():
    return config.SESSION_FILE.parent / "sessions"


def _record(messages, timestamp, session_id=None):
    stamp = datetime.fromtimestamp(timestamp).strftime("%Y%m%d-%H%M%S")
    title = next((str(m.get("content", "")) for m in messages if m.get("role") == "user"), "")
    return {"id": session_id or f"{stamp}-{uuid.uuid4().hex[:8]}",
            "workspace": str(config.WORKSPACE_DIR), "created_at": timestamp,
            "updated_at": timestamp, "title": " ".join(title.split())[:60] or "Untitled",
            "messages": list(messages)}


def _write(record):
    directory = _directory()
    directory.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=directory)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(record, file, ensure_ascii=False)
        tmp.replace(directory / (record["id"] + ".json"))
    finally:
        tmp.unlink(missing_ok=True)


def migrate():
    if not _enabled or not config.SESSION_FILE.is_file():
        return
    directory = _directory()
    marker = directory / ".legacy-imported"
    if marker.exists():
        return
    directory.mkdir(parents=True, exist_ok=True)
    if not any(directory.glob("*.json")):
        try:
            data = json.loads(config.SESSION_FILE.read_text(encoding="utf-8"))
        except (UnicodeError, ValueError):
            return
        messages = data.get("messages") if isinstance(data, dict) else data
        if isinstance(messages, list) and messages and all(isinstance(m, dict) for m in messages):
            timestamp = config.SESSION_FILE.stat().st_mtime
            _write(_record(messages, timestamp, f"legacy-{int(timestamp)}"))
    marker.touch()


def records():
    if not _enabled:
        return []
    migrate()
    chats = []
    for path in _directory().glob("*.json"):
        try:
            chat = json.loads(path.read_text(encoding="utf-8"))
            if (isinstance(chat, dict) and chat.get("id") == path.stem
                    and chat.get("workspace") == str(config.WORKSPACE_DIR)
                    and isinstance(chat.get("title"), str)
                    and isinstance(chat.get("messages"), list) and chat["messages"]
                    and all(isinstance(m, dict) for m in chat["messages"])
                    and isinstance(chat.get("updated_at"), (int, float))):
                chat["count"] = len(chat.pop("messages"))
                chats.append(chat)
        except (FileNotFoundError, ValueError, UnicodeError):
            continue
    return sorted(chats, key=lambda chat: (chat["updated_at"], chat["id"]), reverse=True)


def _active_here():
    return _active and _active["workspace"] == str(config.WORKSPACE_DIR)


def save_session(messages: list) -> None:
    global _active
    if not _enabled or not any(m.get("role") == "user" for m in messages):
        return
    if _active_here() and messages == _active["messages"]:
        return
    migrate()
    now = time.time()
    if _active_here():
        record = _record(messages, now, _active["id"])
        record["created_at"] = _active["created_at"]
    else:
        record = _record(messages, now)
    _write(record)
    _active = record


def _select(chats, selector, by_index):
    number = selector.removeprefix("#")
    if by_index and number.isdecimal() and len(number) < 8:
        index = int(number) - 1
        if 0 <= index < len(chats):
            return chats[index]
    matches = [c for c in chats if c["id"].startswith(selector)
               or c["id"].rsplit("-", 1)[-1] == selector]
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise ValueError(f"Ambiguous session ID: {selector}")
    raise ValueError(f"Session not found: {selector}")


def _resume(selected):
    global _active
    path = _directory() / (selected["id"] + ".json")
    chat = json.loads(path.read_text(encoding="utf-8"))
    messages = chat["messages"]
    # A completed user turn ends in a plain assistant answer, after every tool
    # call has a matching reply. Drop the entire unfinished tail, not just a call.
    last_complete = 0
    pending = set()
    for index, message in enumerate(messages):
        role = message.get("role")
        if role == "tool":
            pending.discard(message.get("tool_call_id"))
        elif pending:
            break
        elif role == "assistant":
            calls = message.get("tool_calls") or []
            if calls:
                pending.update(call.get("id") for call in calls)
            else:
                last_complete = index + 1
    clean = messages[:last_complete]
    if len(clean) != len(messages):
        print("[Session] Removed an interrupted turn from saved history.")
        if clean:
            chat = dict(chat, messages=clean, updated_at=time.time())
            _write(chat)
        else:
            path.unlink(missing_ok=True)
    _active = chat if clean else None
    context_view.reset()
    return clean


def load_session(selector=None):
    chats = records()
    if selector is not None:
        return _resume(_select(chats, selector, False))
    for chat in chats:
        messages = _resume(chat)
        if messages:
            return messages
    fresh()
    return []


def clear_session_file():
    if _enabled and _active_here():
        (_directory() / (_active["id"] + ".json")).unlink(missing_ok=True)
    fresh()


def history_command(args, messages):
    if not _enabled:
        return "History disabled (--no-session)."
    chats = records()
    if not args or args[0] == "list":
        count = 20
        if len(args) == 2 and args[1].isdecimal():
            count = int(args[1])
        elif len(args) > 1:
            raise ValueError("Usage: /history list [positive count]")
        if count <= 0:
            raise ValueError("History count must be positive")
        rows = []
        for index, chat in enumerate(chats[:count], 1):
            star = "*" if _active_here() and _active["id"] == chat["id"] else " "
            stamp = datetime.fromtimestamp(chat["updated_at"]).isoformat(timespec="seconds")
            short_id = chat["id"].rsplit("-", 1)[-1]
            rows.append(f"{star} #{index} {short_id}  {stamp}  {chat['count']} messages  {chat['title']}")
        return "\n".join(rows) or "No saved chats in this workspace."
    action = args[0] if len(args) == 2 else "open"
    if len(args) > 2 or action not in ("open", "resume", "delete"):
        raise ValueError("Usage: /history [list [N] | [open|resume|delete] ID-or-number]")
    chat = _select(chats, args[-1], True)
    if action == "delete":
        (_directory() / (chat["id"] + ".json")).unlink()
        if _active_here() and _active["id"] == chat["id"]:
            messages.clear()
            fresh()
        return f"Deleted {chat['id']}."
    save_session(messages)
    messages[:] = _resume(chat)
    return f"Opened {chat['title']} ({len(messages)} messages)."
