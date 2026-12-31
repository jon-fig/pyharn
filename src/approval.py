"""Unified harness-enforced permission gate for mutating or external actions.

A model writing "may I install pandas?" or "I will write the file now" is not
approval: it can skip the question and call the tool on the next iteration, and
nothing else in the harness would stop it. This module is the gate in the
tool-dispatch path.

Each action category has a mode: ``ask``, ``allow`` or ``deny``. Safe defaults
are ``ask``; non-interactive runs deny by default instead of proceeding
unattended. Interactive prompts support yes once, session allow and no.
Session allows live only in memory for the current session and are cleared on
``/new``, ``/clear``, ``/cd`` or exit.
"""

from __future__ import annotations

import contextlib
import sys
import threading
from typing import Callable, TextIO

from src import config, prompt_input

CATEGORIES = ("file_write", "shell", "package_install", "network", "external_mcp")

_CATEGORY_ATTRS = {
    "file_write": "APPROVAL_FILE_WRITE",
    "shell": "APPROVAL_SHELL",
    "package_install": "APPROVAL_PACKAGE_INSTALL",
    "network": "APPROVAL_NETWORK",
    "external_mcp": "APPROVAL_EXTERNAL_MCP",
}

# A programmatic approver (tests, or an embedding UI) replaces the terminal
# prompt. set_approver(None) restores it.
_approver: Callable[[str], object] | None = None
_session_allows: set[str] = set()
# A turn-scoped handler bound on the worker thread. In the interactive runtime
# it forwards the question to the foreground loop, so the worker never touches
# stdin while prompt_toolkit owns the terminal.
_turn_binding = threading.local()

_AFFIRMATIVE = {"y", "yes"}
_SESSION_VALUES = {"s", "session", "always"}
_DENY_VALUES = {"deny", "never", "no", "off", "0", "false"}
_ALLOW_VALUES = {"allow", "allowed", "yes", "on", "1", "true", "always"}

NO_TERMINAL_NOTE = (
    "[Approval] No interactive terminal is attached, so the request was denied. "
    "Run the agent from a terminal to approve actions, or configure the matching "
    "APPROVAL_* mode."
)
PROMPT_CHOICES = "Approve? [y]es once / [s]ession allow / [n]o (deny) "


def set_approver(approver: Callable[[str], object] | None) -> None:
    """Installs (or removes) a programmatic approver."""
    global _approver
    _approver = approver


@contextlib.contextmanager
def turn_handler(handler: Callable[[str, str], object] | None):
    """Binds a turn-scoped ``handler(category, details) -> bool|str``.

    The binding is thread-local so the worker thread can route approval checks
    (including nested tool checks) through the foreground while other threads
    keep their own fallback behavior.
    """
    previous = getattr(_turn_binding, "handler", None)
    _turn_binding.handler = handler
    try:
        yield
    finally:
        _turn_binding.handler = previous


def bound_handler():
    """Returns the current thread's bound turn handler, if any."""
    return getattr(_turn_binding, "handler", None)


def clear_session_allows() -> None:
    """Clears in-memory session allows for the current session."""
    _session_allows.clear()


def reset_session() -> None:
    """Alias for clear_session_allows()."""
    clear_session_allows()


clear_session = clear_session_allows


def session_allows() -> set[str]:
    """Returns a copy of the categories currently allowed for this session."""
    return set(_session_allows)


def _normalize_mode(raw: object, default: str = "ask") -> str:
    value = str(raw or "").strip().lower()
    if value in _ALLOW_VALUES:
        return "allow"
    if value in _DENY_VALUES:
        return "deny"
    if value in ("ask", "prompt", ""):
        return "ask"
    return default


def mode(category: str) -> str:
    """Returns the effective mode (ask | allow | deny) for one category."""
    category = str(category or "").strip().lower()
    if category not in _CATEGORY_ATTRS:
        raise ValueError(f"unknown approval category: {category}")
    value = _normalize_mode(getattr(config, _CATEGORY_ATTRS[category], "ask"))
    if category == "package_install":
        # Preserve MCP_INSTALL_APPROVAL=ask|deny for existing configurations.
        legacy = _normalize_mode(getattr(config, "MCP_INSTALL_APPROVAL", "ask"))
        if value == "ask" and legacy != "ask":
            value = legacy
    return value


def denied_by_config(category: str = "package_install") -> bool:
    """True when the configured mode turns this category down."""
    return mode(category) == "deny"


def _format_details(details: object) -> str:
    if isinstance(details, dict):
        return "; ".join(f"{key}={value}" for key, value in details.items())
    return str(details or "").strip()


def _answer(value: object, category: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    if text in _SESSION_VALUES:
        _session_allows.add(category)
        return True
    return text in _AFFIRMATIVE or text in _ALLOW_VALUES


def check(
    category: str,
    details: object,
    stream: TextIO | None = None,
    *,
    handler: Callable[[str, str], object] | None = None,
) -> bool:
    """Enforces the configured policy for one action before it executes."""
    category = str(category or "").strip().lower()
    effective = mode(category)
    if effective == "allow":
        return True
    out = stream or sys.stdout
    if effective == "deny":
        print(
            f"[Approval] Denied: {category} is set to deny.",
            file=out,
            flush=True,
        )
        return False
    if category in _session_allows:
        return True

    text = _format_details(details)
    prompt = f"[Approval] {category}: {text}\n{PROMPT_CHOICES}"
    active_handler = handler if handler is not None else bound_handler()
    if active_handler is not None:
        return _answer(active_handler(category, text), category)
    if _approver is not None:
        return _answer(_approver(prompt), category)

    print(f"[Approval] {category}: {text}", file=out, flush=True)
    try:
        if sys.stdin is None or not sys.stdin.isatty():
            print(NO_TERMINAL_NOTE, file=out, flush=True)
            return False
        answer = prompt_input.read_input(PROMPT_CHOICES)
    except (EOFError, KeyboardInterrupt):
        print(file=out, flush=True)
        return False
    return _answer(answer, category)


def request(prompt: str, details: object = None, stream: TextIO | None = None) -> bool:
    """Approval helper supporting both check(category, details) and legacy prompts.

    New code should call ``check(category, details)``. Passing a category name as
    the first argument and details as the second routes through the unified gate.
    """
    if prompt in CATEGORIES and details is not None and not hasattr(details, "write"):
        return check(prompt, details, stream=stream)
    if details is not None and stream is None and hasattr(details, "write"):
        stream = details
    out = stream or sys.stdout
    active_handler = bound_handler()
    if active_handler is not None:
        return _answer(active_handler("external_mcp", prompt), "external_mcp")
    if _approver is not None:
        return _answer(_approver(prompt), "external_mcp")
    print(prompt, file=out, flush=True)
    try:
        if sys.stdin is None or not sys.stdin.isatty():
            print(NO_TERMINAL_NOTE, file=out, flush=True)
            return False
        answer = prompt_input.read_input("Approve? [y/N] ")
    except (EOFError, KeyboardInterrupt):
        print(file=out, flush=True)
        return False
    return answer.strip().lower() in _AFFIRMATIVE
