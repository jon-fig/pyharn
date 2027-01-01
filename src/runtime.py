"""Asyncio interactive runtime: one worker turn, FIFO prompt queue, approvals.

The agent turn itself stays synchronous (tools, retries and checkpoints are
unchanged). This controller runs each turn in a worker thread via
``asyncio.to_thread`` and forwards typed events through an ``asyncio.Queue`` to
the foreground loop. The foreground owns input, approvals and session saves, so
a worker thread never reads stdin or writes the session file.
"""

from __future__ import annotations

import asyncio
import collections
import shutil
import textwrap
import threading
import time
import uuid

from src import approval, config, session
from src.events import (
    ApprovalRequested,
    ApprovalResolved,
    PromptQueued,
    QueueUpdated,
    TurnCancelled,
    TurnCompleted,
    TurnError,
)

BUSY_MESSAGE = "Turn in progress — wait or run /cancel first."
QUEUE_PREVIEW_CHARS = 60

BUSY_SAFE_COMMANDS = ("/clear", "/queue", "/cancel", "/stop", "/steer", "/help")
BUSY_GUARDED_VERBS = (
    "/rename",
    "/new",
    "/delete",
    "/cd",
    "/undo",
    "/checkpoints",
    "/compact",
    "/provider",
    "/model",
)

DEFAULT_HELP = """Busy-safe commands:
  /clear            clear the display without changing chat context
  /queue            list pending queued prompts
  /queue clear      clear queued prompts
  /cancel, /stop    cancel the active turn immediately
  /steer <prompt>   cancel the active turn and run <prompt> next
  /help             show this help"""


def preview_text(text: str, limit: int = QUEUE_PREVIEW_CHARS) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) <= limit:
        return clean
    return clean[: max(0, limit - 1)] + "…"


def normalize_approval_answer(value: object) -> str:
    """Maps a user answer or boolean to yes_once | session | deny."""
    if isinstance(value, bool):
        return "yes_once" if value else "deny"
    if value is None:
        return "deny"
    text = str(value).strip().lower()
    if text in ("y", "yes", "once", "allow", "a"):
        return "yes_once"
    if text in ("s", "session", "always"):
        return "session"
    return "deny"


def busy_guarded(verb: str, argument: str) -> bool:
    """True when a slash command mutates state and must wait for the turn."""
    verb = verb.lower()
    if verb in BUSY_GUARDED_VERBS:
        return True
    if verb == "/models":
        return argument.strip().lower() == "refresh"
    if verb == "/history":
        arguments = argument.split()
        if not arguments:
            return False
        if arguments[0].lower() == "list":
            return False
        return True
    return False


class Runtime:
    """Runs at most one agent turn at a time in a worker thread."""

    def __init__(
        self,
        messages: list | None = None,
        provider: str = "",
        *,
        run_agent_fn=None,
        command_router=None,
        help_text: str = "",
        output=None,
        on_event=None,
        save_session_fn=None,
        on_state_change=None,
    ) -> None:
        self.messages = messages if messages is not None else []
        self.provider = provider
        self._run_agent_fn = run_agent_fn
        self.command_router = command_router
        self.help_text = help_text or DEFAULT_HELP
        self.output = output or print
        self.on_event = on_event
        self._save_session = save_session_fn or session.save_session
        self._on_state_change = on_state_change

        self._queue: collections.deque[dict] = collections.deque()
        self._active = False
        self._active_prompt = ""
        self._active_turn_id = ""
        self._active_task: asyncio.Task | None = None
        self._active_attachments: list = []
        self.cancel_event: threading.Event | None = None
        self._started_monotonic = 0.0
        self._pre_turn_messages: list = []
        self._turn_cancelled = False
        self._terminal_emitted = False

        self._loop: asyncio.AbstractEventLoop | None = None
        self.event_queue: asyncio.Queue | None = None
        self._consumer: asyncio.Task | None = None
        self._pending_approval: dict | None = None
        self._approvals: dict[str, tuple[threading.Event, dict]] = {}
        self._approval_lock = threading.Lock()
        self._current_turn_id = ""
        self.events_seen: list = []

    # ---------------------------------------------------------------- state
    @property
    def is_busy(self) -> bool:
        return self._active

    @property
    def pending_approval(self) -> dict | None:
        if self._pending_approval is None:
            return None
        return dict(self._pending_approval)

    @property
    def current_turn_id(self) -> str:
        return self._current_turn_id

    def pending_prompts(self) -> list[dict[str, str]]:
        return [
            {"id": entry["id"], "preview": entry["preview"]}
            for entry in self._queue
        ]

    def approval_prompt(self) -> str | None:
        if self._pending_approval is None:
            return None
        return approval.PROMPT_CHOICES

    # ----------------------------------------------------------- event pump
    def _ensure_loop(self) -> asyncio.AbstractEventLoop | None:
        if self._loop is None:
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                self._loop = None
        if self._loop is not None:
            if self.event_queue is None:
                self.event_queue = asyncio.Queue()
            if self._consumer is None:
                self._consumer = self._loop.create_task(self._consume_events())
        return self._loop

    async def start(self) -> "Runtime":
        self._loop = asyncio.get_running_loop()
        if self.event_queue is None:
            self.event_queue = asyncio.Queue()
        if self._consumer is None:
            self._consumer = asyncio.create_task(self._consume_events())
        return self

    async def _consume_events(self) -> None:
        assert self.event_queue is not None
        while True:
            event = await self.event_queue.get()
            try:
                self._handle_event(event)
            finally:
                self.event_queue.task_done()

    def _handle_event(self, event) -> None:
        self.events_seen.append(event)
        kind = event.type
        if kind == "turn_started":
            self._current_turn_id = event.turn_id
        elif kind == "approval_requested":
            self._pending_approval = {
                "request_id": event.request_id,
                "category": event.category,
                "details": event.details,
                "turn_id": event.turn_id,
            }
        elif kind == "approval_resolved":
            pending = self._pending_approval
            if pending and pending.get("request_id") == event.request_id:
                self._pending_approval = None
        if self.on_event is not None:
            self.on_event(event)

    def _emit_foreground(self, event) -> None:
        if self.event_queue is not None:
            self.event_queue.put_nowait(event)

    def _post_event(self, event) -> None:
        loop = self._loop
        if loop is None or self.event_queue is None:
            return

        def enqueue():
            if self.event_queue is not None:
                self.event_queue.put_nowait(event)

        loop.call_soon_threadsafe(enqueue)

    def _emit_from_worker(self, event) -> None:
        if event.type == "turn_completed" and getattr(event, "cancelled", False):
            self._turn_cancelled = True
        if event.type in ("turn_completed", "turn_error"):
            self._terminal_emitted = True
        self._post_event(event)

    # ------------------------------------------------------------- approvals
    def _pop_approval(self, request_id: str):
        with self._approval_lock:
            return self._approvals.pop(request_id, None)

    def _approval_bridge(self, category: str, details: str) -> str:
        """Worker-side handler: asks the foreground and waits without stdin."""
        request_id = uuid.uuid4().hex[:12]
        waiter = threading.Event()
        slot = {"answer": "n"}
        with self._approval_lock:
            self._approvals[request_id] = (waiter, slot)
        turn_id = self._current_turn_id or self._active_turn_id
        self._post_event(
            ApprovalRequested(
                request_id=request_id,
                category=str(category),
                details=str(details),
                turn_id=turn_id,
            )
        )
        while True:
            if waiter.wait(0.05):
                return str(slot.get("answer", "n"))
            if self.cancel_event is not None and self.cancel_event.is_set():
                if self._pop_approval(request_id) is not None:
                    self._post_event(
                        ApprovalResolved(
                            request_id=request_id,
                            decision="deny",
                            turn_id=turn_id,
                        )
                    )
                return "n"

    def resolve_approval(self, answer: object, request_id: str | None = None) -> bool:
        """Resolves the pending approval from the foreground thread."""
        pending = self._pending_approval
        if pending is None:
            return False
        pending_id = pending["request_id"]
        if request_id is not None and request_id != pending_id:
            return False
        turn_id = pending.get("turn_id") or self._current_turn_id
        decision = normalize_approval_answer(answer)
        answer_char = {"yes_once": "y", "session": "s", "deny": "n"}[decision]
        entry = self._pop_approval(pending_id)
        self._pending_approval = None
        if entry is None:
            return False
        waiter, slot = entry
        slot["answer"] = answer_char
        waiter.set()
        self._emit_foreground(
            ApprovalResolved(
                request_id=pending_id, decision=decision, turn_id=turn_id
            )
        )
        return True

    # ---------------------------------------------------------------- queue
    def _make_entry(self, prompt: str, attachments=None) -> dict:
        return {
            "id": uuid.uuid4().hex[:8],
            "preview": preview_text(prompt),
            "prompt": prompt,
            "attachments": list(attachments or []),
        }

    def queue_prompt(self, prompt: str, attachments=None) -> dict:
        entry = self._make_entry(prompt, attachments)
        self._queue.append(entry)
        pending = self.pending_prompts()
        turn_id = self._current_turn_id
        self._emit_foreground(
            PromptQueued(
                id=entry["id"],
                preview=entry["preview"],
                pending=pending,
                turn_id=turn_id,
            )
        )
        self._emit_foreground(QueueUpdated(pending=pending, turn_id=turn_id))
        return entry

    def clear_queue(self) -> int:
        count = len(self._queue)
        self._queue.clear()
        if count:
            self._emit_foreground(
                QueueUpdated(pending=[], turn_id=self._current_turn_id)
            )
        return count

    def cancel_active(self) -> bool:
        if not self._active:
            return False
        if self._pending_approval is not None:
            self.resolve_approval("n")
        if self.cancel_event is not None:
            self.cancel_event.set()
        return True

    def steer(self, prompt: str, attachments=None) -> bool:
        prompt = str(prompt or "").strip()
        if not prompt:
            self.output("Usage: /steer <prompt>")
            return False
        if not self._active:
            self._start_turn(prompt, attachments)
            return True
        entry = self._make_entry(prompt, attachments)
        self.cancel_active()
        self._queue.appendleft(entry)
        pending = self.pending_prompts()
        turn_id = self._current_turn_id
        self._emit_foreground(
            PromptQueued(
                id=entry["id"],
                preview=entry["preview"],
                pending=pending,
                turn_id=turn_id,
            )
        )
        self._emit_foreground(QueueUpdated(pending=pending, turn_id=turn_id))
        self.output(f"[Steer] {entry['preview']}")
        return True

    # --------------------------------------------------------------- turns
    def _start_turn(self, prompt: str, attachments=None) -> None:
        loop = self._ensure_loop()
        if loop is None:
            raise RuntimeError("Runtime needs a running asyncio loop")
        self._active = True
        self._active_prompt = prompt
        self._active_attachments = list(attachments or [])
        self._active_turn_id = f"turn-{uuid.uuid4().hex[:12]}"
        self._current_turn_id = self._active_turn_id
        self._pre_turn_messages = list(self.messages)
        self._turn_cancelled = False
        self._terminal_emitted = False
        self.cancel_event = threading.Event()
        self._started_monotonic = time.monotonic()
        self._active_task = loop.create_task(self._run_turn_task(prompt))

    async def _run_turn_task(self, prompt: str) -> None:
        try:
            await asyncio.to_thread(self._worker_call, prompt)
        finally:
            await self._finish_turn()

    def _worker_call(self, prompt: str) -> None:
        started = time.monotonic()
        run_agent_fn = self._run_agent_fn
        if run_agent_fn is None:
            from src import agent as agent_module

            run_agent_fn = agent_module.run_agent
        elapsed = lambda: round((time.monotonic() - started) * 1000, 1)
        turn_id = self._current_turn_id
        kwargs = {
            "on_event": self._emit_from_worker,
            "cancel_event": self.cancel_event,
            "approval_handler": self._approval_bridge,
        }
        attachments = list(self._active_attachments)
        if attachments:
            kwargs["attachments"] = attachments
        try:
            result = run_agent_fn(
                prompt,
                self.messages,
                provider=self.provider,
                **kwargs,
            )
        except KeyboardInterrupt:
            if not self._terminal_emitted:
                self._emit_from_worker(
                    TurnCompleted(
                        final_text="",
                        elapsed_ms=elapsed(),
                        cancelled=True,
                        turn_id=turn_id,
                    )
                )
            return
        except TurnCancelled as exc:
            if not self._terminal_emitted:
                self._emit_from_worker(
                    TurnCompleted(
                        final_text="",
                        elapsed_ms=elapsed(),
                        cancelled=True,
                        turn_id=turn_id,
                    )
                )
            self._last_error = str(exc)
            return
        except Exception as exc:
            if not self._terminal_emitted:
                self._emit_from_worker(
                    TurnError(error=str(exc), elapsed_ms=elapsed(), turn_id=turn_id)
                )
            return
        if not self._terminal_emitted:
            text = result if isinstance(result, str) else ("" if result is None else str(result))
            cancelled = bool(self.cancel_event and self.cancel_event.is_set())
            self._emit_from_worker(
                TurnCompleted(
                    final_text=text,
                    elapsed_ms=elapsed(),
                    cancelled=cancelled,
                    turn_id=turn_id,
                )
            )

    async def _finish_turn(self) -> None:
        self._active = False
        self._active_task = None
        self._active_prompt = ""
        if self._pending_approval is not None:
            self.resolve_approval("n")
        if self._turn_cancelled:
            self.messages[:] = self._pre_turn_messages
        before_id = session._active["id"] if session._active_here() else None
        try:
            saved = self._save_session(self.messages)
        except OSError as exc:
            self.output(
                f"\n[Session Warning] Could not save conversation: {exc}"
            )
        else:
            if (
                self._on_state_change is not None
                and isinstance(saved, dict)
                and saved.get("id") != before_id
            ):
                try:
                    self._on_state_change()
                except OSError as exc:
                    self.output(
                        f"\n[Session Warning] Could not refresh state: {exc}"
                    )
        self._pending_approval = None
        self.cancel_event = None
        if self._queue:
            entry = self._queue.popleft()
            self._emit_foreground(
                QueueUpdated(pending=self.pending_prompts(), turn_id=self._current_turn_id)
            )
            self._start_turn(entry["prompt"], entry.get("attachments"))

    # ------------------------------------------------------------- commands
    def _queue_summary(self) -> str:
        pending = self.pending_prompts()
        if not pending:
            return "No queued prompts."
        lines = [f"Queued prompts ({len(pending)}):"]
        for index, item in enumerate(pending, 1):
            lines.append(f"  {index}. {item['preview']}  [{item['id']}]")
        return "\n".join(lines)

    def process_line(self, user_input: str, attachments=None) -> None:
        """Consumes one foreground input line."""
        text = str(user_input or "")
        stripped = text.strip()
        attachments = list(attachments or [])

        if self._pending_approval is not None:
            if stripped.lower().split(maxsplit=1)[:1] == ["/rename"]:
                self.output(BUSY_MESSAGE)
                return
            if stripped.lower() in ("/cancel", "/stop"):
                self.resolve_approval("n")
                self.cancel_active()
                return
            self.resolve_approval(stripped)
            return

        if not stripped:
            return

        if stripped.startswith("/"):
            parts = stripped.split(maxsplit=1)
            verb = parts[0].lower()
            argument = parts[1] if len(parts) == 2 else ""
            if verb == "/queue":
                action = argument.strip().lower()
                if action == "clear":
                    count = self.clear_queue()
                    self.output("Queue cleared." if count else "No queued prompts.")
                elif action:
                    self.output("Usage: /queue [clear]")
                else:
                    self.output(self._queue_summary())
                return
            if verb in ("/cancel", "/stop"):
                if self.cancel_active():
                    self.output("[Cancel] Cancelling active turn…")
                else:
                    self.output("No turn in progress.")
                return
            if verb == "/steer":
                self.steer(argument)
                return
            if verb == "/help":
                self.output(self.help_text)
                return
            if verb == "/clear":
                if self.command_router is not None:
                    self.command_router(stripped)
                else:
                    self.output("Display cleared (context kept).")
                return
            if self._active and busy_guarded(verb, argument):
                self.output(BUSY_MESSAGE)
                return
            if self.command_router is not None:
                self.command_router(stripped)
            else:
                self.output(f"Unknown command '{stripped}'. Type /help.")
            return

        if self._active:
            entry = self.queue_prompt(stripped, attachments)
            self.output(
                f"[Queued] {entry['preview']} ({len(self._queue)} pending)"
            )
            return
        self._start_turn(stripped, attachments)

    # ------------------------------------------------------------- waiting
    async def wait_idle(self, timeout: float | None = None) -> None:
        async def _wait():
            while self._active or self._queue:
                await asyncio.sleep(0.01)
            if self.event_queue is not None:
                await self.event_queue.join()

        if timeout is None:
            await _wait()
        else:
            await asyncio.wait_for(_wait(), timeout=timeout)

    async def stop(self) -> None:
        if self._active:
            self.cancel_active()
        if self._active_task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(self._active_task), timeout=5)
            except (asyncio.TimeoutError, Exception):
                pass
        if self._consumer is not None:
            self._consumer.cancel()
            try:
                await self._consumer
            except (asyncio.CancelledError, Exception):
                pass
            self._consumer = None


# Intuitive alias for callers that import the controller by another name.
AgentRuntime = Runtime
RuntimeController = Runtime


_TOOL_LABELS = {
    "read_file": "Read",
    "write_file": "Write",
    "apply_patch": "Patch",
    "glob": "Glob",
    "grep": "Grep",
    "run_command": "Run",
    "git_status": "Git status",
    "git_diff": "Git diff",
    "memory_read": "Memory read",
    "memory_save": "Memory save",
    "install_package": "Install",
    "run_python_code": "Python",
    "run_python_file": "Python file",
    "list_installed_packages": "Packages",
    "list_python_environments": "Env info",
    "python_environment_info": "Env info",
    "clear_session": "Reset session",
}


class EventRenderer:
    """Compact console renderer for foreground turn events."""

    def __init__(
        self,
        *,
        output=None,
        show_thinking=None,
        columns: int | None = None,
        thinking_lines: int = 4,
    ) -> None:
        self.output = output or print
        self._show_thinking_override = show_thinking
        self.columns = columns
        self.thinking_lines = thinking_lines
        self._stream_started = False
        self._stream_text = ""
        self._thinking_text = ""
        self._thinking_announced = False
        self._thinking_newlines = 0

    def _show_thinking(self) -> bool:
        if self._show_thinking_override is not None:
            return bool(self._show_thinking_override)
        return bool(getattr(config, "SHOW_THINKING", True))

    def _width(self) -> int:
        if self.columns:
            return self.columns
        try:
            return shutil.get_terminal_size((80, 24)).columns
        except OSError:
            return 80

    def _wrapped(self, text: str) -> list[str]:
        width = max(20, self._width() - 4)
        lines: list[str] = []
        raw_lines = str(text or "").splitlines() or [""]
        for raw in raw_lines:
            wrapped = textwrap.wrap(raw, width=width) or [""]
            lines.extend(wrapped)
        return lines

    def _reset_turn(self) -> None:
        self._stream_started = False
        self._stream_text = ""
        self._thinking_text = ""
        self._thinking_announced = False
        self._thinking_newlines = 0

    def __call__(self, event) -> None:
        self.handle(event)

    def handle(self, event) -> None:
        kind = getattr(event, "type", "")
        if kind == "turn_started":
            self._reset_turn()
            return
        if kind == "thinking_delta":
            if not self._show_thinking():
                return
            text = getattr(event, "text", "") or ""
            if not text:
                return
            self._thinking_text += text
            if not self._thinking_announced:
                self.output("• Thinking…")
                self._thinking_announced = True
            newlines = self._thinking_text.count("\n")
            if newlines > self._thinking_newlines:
                self._thinking_newlines = newlines
                lines = self._wrapped(self._thinking_text)
                completed = lines[-2] if len(lines) >= 2 else lines[-1]
                if completed.strip():
                    self.output(f"• Thinking  {completed.strip()[:120]}")
            return
        if kind == "thinking_done":
            if not self._show_thinking():
                return
            text = getattr(event, "text", "") or self._thinking_text
            if not text.strip():
                return
            lines = [line.strip() for line in self._wrapped(text) if line.strip()]
            preview = " / ".join(lines[-self.thinking_lines:])
            if len(preview) > 180:
                preview = preview[-180:]
            self.output(f"• Thought  {preview}")
            return
        if kind == "tool_requested":
            name = getattr(event, "name", "")
            summary = getattr(event, "summary", "")
            label = _TOOL_LABELS.get(name, name)
            line = f"• {label} {summary}".rstrip()
            self.output(line)
            return
        if kind == "tool_completed":
            if getattr(event, "error", False):
                preview = getattr(event, "preview", "")
                self.output(f"  ! {preview}")
            return
        if kind == "text_delta":
            text = getattr(event, "text", "") or ""
            if not text:
                return
            if not self._stream_started:
                self.output("\n", end="")
                self._stream_started = True
            self._stream_text += text
            self.output(text, end="", flush=True)
            return
        if kind == "status":
            message = getattr(event, "message", "")
            if message:
                self.output(message)
            return
        if kind == "approval_requested":
            category = getattr(event, "category", "")
            details = getattr(event, "details", "")
            self.output(f"[Approval] {category}: {details}")
            self.output(approval.PROMPT_CHOICES.rstrip())
            return
        if kind == "turn_completed":
            final_text = getattr(event, "final_text", "") or ""
            if final_text and not self._stream_started:
                self.output("\n" + final_text)
            elif final_text and self._stream_started:
                if final_text.startswith(self._stream_text):
                    remainder = final_text[len(self._stream_text):]
                    if remainder:
                        self.output(remainder, end="", flush=True)
                elif final_text != self._stream_text:
                    self.output("\n" + final_text)
            if self._stream_started:
                self.output()
            elapsed = float(getattr(event, "elapsed_ms", 0.0)) / 1000.0
            if getattr(event, "cancelled", False):
                self.output(f"[Interrupted in {elapsed:.1f}s]")
            else:
                self.output(f"[Done in {elapsed:.1f}s]")
            return
        if kind == "turn_error":
            error = getattr(event, "error", "")
            self.output(f"\n[Agent Error] {error}")
            return


__all__ = [
    "Runtime",
    "AgentRuntime",
    "RuntimeController",
    "EventRenderer",
    "BUSY_MESSAGE",
    "BUSY_SAFE_COMMANDS",
    "preview_text",
    "normalize_approval_answer",
    "busy_guarded",
]
