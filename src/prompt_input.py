"""Interactive line input with two-step Up/Down navigation.

Up moves the caret to the start of the input on the first press, and then to
previous history on the next press. Down moves the caret to the end of the
input on the first press, and then to forward history on the next press.
Completion menus keep priority while they are open.

Non-interactive stdin keeps using plain ``input()`` so pipes, redirected stdin
and tests behave exactly as before. Interactive sessions store per-workspace
history in ``<resolved state dir>/history.txt`` (outside the target repo); the
session is rebuilt when ``/cd`` changes the resolved state directory, so one
workspace's history does not leak into another.
"""

from __future__ import annotations

import sys
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.filters import has_completions
from prompt_toolkit.history import FileHistory
from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys

from src import config

HISTORY_FILENAME = "history.txt"

# prompt_toolkit maps every Shift+Enter sequence to plain Enter. Route the
# common terminal encodings to a spare key so Shift+Enter can insert a newline
# while Enter still submits.
SHIFT_ENTER_SEQUENCES = (
    "\x1b[27;2;13~",  # xterm modifyOtherKeys mode
    "\x1b[13;2u",  # CSI-u / kitty keyboard protocol
    "\x1b[13;2~",
)
SHIFT_ENTER_KEY = Keys.F24
for _sequence in SHIFT_ENTER_SEQUENCES:
    ANSI_SEQUENCES[_sequence] = SHIFT_ENTER_KEY


def history_path(state_dir: str | Path) -> Path:
    return Path(state_dir) / HISTORY_FILENAME


def _build_key_bindings() -> KeyBindings:
    bindings = KeyBindings()

    # Completion menus keep priority: the default handlers are active while a
    # completion is open, and our bindings do not match in that state.
    @bindings.add("up", filter=~has_completions)
    def _up(event):
        buffer = event.current_buffer
        if buffer.cursor_position > 0:
            buffer.cursor_position = 0
        else:
            buffer.auto_up()

    @bindings.add("down", filter=~has_completions)
    def _down(event):
        buffer = event.current_buffer
        if buffer.cursor_position < len(buffer.text):
            buffer.cursor_position = len(buffer.text)
        else:
            buffer.auto_down()

    # Enter submits (multiline=False). Shift+Enter inserts a newline instead.
    @bindings.add(SHIFT_ENTER_KEY)
    def _shift_enter(event):
        event.current_buffer.insert_text("\n")

    return bindings


class InteractiveInput:
    """Owns one PromptSession per resolved state directory."""

    def __init__(self) -> None:
        self._session: PromptSession | None = None
        self._state_dir: Path | None = None

    def _build(self, state_dir: Path) -> PromptSession:
        state_dir.mkdir(parents=True, exist_ok=True)
        return PromptSession(
            history=FileHistory(str(history_path(state_dir))),
            key_bindings=_build_key_bindings(),
            multiline=False,
        )

    def _ensure_session(self, state_dir: Path) -> PromptSession:
        state_dir = Path(state_dir)
        if self._session is None or self._state_dir != state_dir:
            self._session = self._build(state_dir)
            self._state_dir = state_dir
        return self._session

    def read(self, prompt: str) -> str:
        session = self._ensure_session(Path(config.STATE_DIR))
        return session.prompt(prompt)

    async def read_async(self, prompt: str) -> str:
        session = self._ensure_session(Path(config.STATE_DIR))
        return await session.prompt_async(prompt)


_interactive = InteractiveInput()


def reset_interactive() -> None:
    """Drops the cached session/history (used by tests)."""
    global _interactive
    _interactive = InteractiveInput()


def read_input(prompt: str = "") -> str:
    """Reads one prompt line, with plain input() fallback for non-TTY stdin."""
    if not sys.stdin.isatty():
        return input(prompt)
    return _interactive.read(prompt)


async def read_input_async(prompt: str = "") -> str:
    """Async prompt_toolkit input; non-TTY stdin keeps plain input()."""
    if not sys.stdin.isatty():
        return input(prompt)
    return await _interactive.read_async(prompt)
