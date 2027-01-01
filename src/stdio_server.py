"""Versioned JSON-lines interface backed by the shared interactive Runtime."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import sys
import uuid
from typing import TextIO

from src import attachments, config, models, providers, sandbox, session
from src.runtime import BUSY_MESSAGE, Runtime

PROTOCOL_VERSION = 1


class JsonlWriter:
    """Serializes protocol objects to one flushed UTF-8 JSON object per line."""

    def __init__(self, stream: TextIO) -> None:
        self.stream = stream

    def send(self, value: dict) -> None:
        # Escaping non-ASCII also makes lone surrogate code points from an
        # otherwise valid JSON input safe for strict UTF-8 stdout encoders.
        line = json.dumps(value, ensure_ascii=True, separators=(",", ":"))
        self.stream.write(line + "\n")
        self.stream.flush()


def _session_id() -> str | None:
    active = getattr(session, "_active", None)
    if isinstance(active, dict):
        return active.get("id")
    return None


def _state(messages: list, provider: str) -> dict:
    model = models.active(provider)
    budget = models.request_budget(model, provider)
    return {
        "workspace": str(config.WORKSPACE_DIR),
        "provider": provider,
        "model": model,
        "context_window": budget.context_window,
        "max_output_tokens": budget.max_output_tokens,
        "sandbox": (
            "bwrap" if sandbox.is_restricted() else "trusted"
        ),
        "session_id": _session_id(),
        "history_count": len(messages),
        "recent_sessions": session.recent_sessions(),
        "session_title": session.current_title(),
    }


def _is_failed_output(output: str) -> bool:
    lowered = output.strip().lower()
    return lowered.startswith(
        ("unknown command", "usage:", "workspace switch failed", "rename failed:", BUSY_MESSAGE.lower())
    )


async def serve(
    messages: list,
    provider: str,
    *,
    input_stream: TextIO | None = None,
    output_stream: TextIO | None = None,
    command_router=None,
    help_text: str = "",
    run_agent_fn=None,
    save_session_fn=None,
) -> int:
    """Runs the JSONL protocol until shutdown or input EOF.

    ``input_stream`` and ``output_stream`` are injectable for deterministic
    tests. In the CLI, the writer is pinned to the original stdout before all
    other stdout is redirected to stderr.
    """
    source = input_stream or sys.stdin
    writer = JsonlWriter(output_stream or sys.__stdout__)
    captured_output: list[str] | None = None

    def output(*values, sep=" ", end="\n", flush=False):
        del flush
        if captured_output is not None:
            captured_output.append(sep.join(str(value) for value in values) + end)

    def route(text: str) -> None:
        nonlocal provider
        if text.strip().lower() == "/clear":
            output("Display cleared (context kept).")
            return
        if command_router is None:
            output(f"Unknown command '{text}'. Type /help.")
            return
        # Existing slash command handlers are intentionally reused. Any print
        # they perform is captured into the request's command_result output.
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture):
            result = command_router(text)
        if isinstance(result, tuple) and result:
            provider = result[0]
            runtime.provider = provider
        printed = capture.getvalue()
        if printed:
            output(printed.rstrip("\n"))

    def emit_event(event) -> None:
        writer.send(event.to_dict())

    def emit_state_update() -> None:
        writer.send({
            "type": "state",
            "state": _state(messages, runtime.provider),
        })

    runtime = Runtime(
        messages,
        provider,
        run_agent_fn=run_agent_fn,
        command_router=route,
        help_text=help_text,
        output=output,
        on_event=emit_event,
        save_session_fn=save_session_fn,
        on_state_change=emit_state_update,
    )
    await runtime.start()
    endpoint = providers.resolve(provider)
    budget = models.request_budget(models.active(provider), provider)
    hello = {
        "type": "hello",
        "protocol_version": PROTOCOL_VERSION,
        "workspace": str(config.WORKSPACE_DIR),
        "provider": provider,
        "model": models.active(provider),
        "auth_env": endpoint.api_key_source or ("not required" if endpoint.local else "missing"),
        "context_window": budget.context_window,
        "max_output_tokens": budget.max_output_tokens,
        "sandbox": "bwrap" if sandbox.is_restricted() else "trusted",
        "history_count": len(messages),
        "session_id": _session_id(),
        "recent_sessions": session.recent_sessions(),
    }
    writer.send(hello)

    async def finish() -> None:
        runtime.clear_queue()
        if runtime.is_busy:
            runtime.cancel_active()
        try:
            await runtime.wait_idle(timeout=10)
        except asyncio.TimeoutError:
            pass
        await runtime.stop()
        try:
            if save_session_fn is not None:
                save_session_fn(messages)
            else:
                session.save_session(messages)
        except OSError as exc:
            print(f"[Session Warning] Could not save conversation: {exc}", file=sys.stderr)

    try:
        while True:
            line = await asyncio.to_thread(source.readline)
            if line == "":
                break
            try:
                request = json.loads(line)
                if not isinstance(request, dict):
                    raise ValueError("inbound message must be a JSON object")
            except (json.JSONDecodeError, ValueError) as exc:
                writer.send({"type": "protocol_error", "error": str(exc)})
                continue

            kind = request.get("type")
            if kind == "shutdown":
                break
            if kind == "cancel":
                runtime.cancel_active()
                continue
            if kind == "approval_response":
                decision = request.get("decision")
                if decision in ("yes", "y", "yes_once"):
                    answer = "yes"
                elif decision == "session":
                    answer = "session"
                else:
                    answer = "no"
                runtime.resolve_approval(answer, request_id=str(request.get("request_id", "")))
                continue
            if kind not in ("submit", "command"):
                writer.send({"type": "protocol_error", "error": f"unknown message type: {kind!r}"})
                continue

            text = request.get("text")
            if not isinstance(text, str):
                writer.send({"type": "protocol_error", "error": "message text must be a string"})
                continue

            is_command = kind == "command" or text.lstrip().startswith("/")
            if not is_command:
                submit_attachments = []
                raw_attachments = request.get("attachments")
                if raw_attachments not in (None, []):
                    try:
                        submit_attachments = attachments.validate_attachments(raw_attachments)
                    except ValueError as exc:
                        writer.send({"type": "protocol_error", "error": str(exc)})
                        continue
                runtime.process_line(text, attachments=submit_attachments)
                continue

            request_id = str(request.get("id") or uuid.uuid4().hex)
            chunks: list[str] = []
            captured_output = chunks
            try:
                runtime.process_line(text)
            except (OSError, ValueError, RuntimeError) as exc:
                chunks.append(str(exc))
            finally:
                captured_output = None
            command_output = "".join(chunks).strip()
            current_provider = runtime.provider
            state = _state(messages, current_provider)
            result = {
                "type": "command_result",
                "id": request_id,
                "command": text,
                "ok": not _is_failed_output(command_output),
                "output": command_output,
                "state": state,
            }
            if command_output.startswith("Opened "):
                result["transcript"] = session.replay_transcript(messages)
            elif command_output.startswith("Chat deleted; started fresh."):
                result["transcript"] = []
            writer.send(result)
    finally:
        await finish()
        writer.send({"type": "bye"})
    return 0


def _run_redirected(**kwargs) -> int:
    """Keeps incidental Python output away from protocol stdout."""
    with contextlib.redirect_stdout(sys.stderr):
        return asyncio.run(serve(**kwargs))


def run(**kwargs) -> int:
    """Synchronous entry point used by the CLI."""
    return _run_redirected(**kwargs)


__all__ = ["PROTOCOL_VERSION", "JsonlWriter", "serve", "run"]
