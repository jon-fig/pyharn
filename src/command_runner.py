"""Workspace-scoped command runner with bounded output and process-group cleanup."""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path

from src import config, repo_tools, sandbox
from src.events import TurnCancelled

DEFAULT_TIMEOUT = 60.0
MAX_TIMEOUT = 300.0
TERMINATE_GRACE_SECONDS = 0.5


def _workspace_root() -> Path:
    return config.WORKSPACE_DIR.resolve()


def resolve_cwd(raw: object = ".") -> Path:
    """Resolves a workspace-relative cwd, rejecting escapes and symlink escapes."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raw = "."
    if not isinstance(raw, str):
        raise ValueError("cwd must be a workspace-relative string")
    target = repo_tools.contained(raw)
    if not target.exists():
        raise ValueError(f"cwd does not exist: {raw}")
    if not target.is_dir():
        raise ValueError(f"cwd is not a directory: {raw}")
    return target


def _validate(arguments: dict) -> tuple[list[str], Path, float, str]:
    arguments = dict(arguments) if isinstance(arguments, dict) else {}
    command = arguments.get("command")
    argv = arguments.get("argv")
    if command is not None and argv is not None:
        raise ValueError("provide either command or argv, not both")
    if command is not None:
        if not isinstance(command, str) or not command.strip():
            raise ValueError("command must be a non-empty string")
        if os.name == "nt":
            raise ValueError("shell command execution requires /bin/sh")
        shell = "/bin/sh" if Path("/bin/sh").exists() else "sh"
        raw_argv = [shell, "-c", command]
        display = f"command={command!r} (via {shell} -c)"
    elif argv is not None:
        if not isinstance(argv, list) or not argv:
            raise ValueError("argv must be a non-empty list of strings")
        if any(not isinstance(item, str) for item in argv):
            raise ValueError("argv must contain only strings")
        if not argv[0]:
            raise ValueError("argv[0] must be a non-empty executable")
        raw_argv = list(argv)
        display = f"argv={raw_argv!r}"
    else:
        raise ValueError("provide command or argv")

    cwd = resolve_cwd(arguments.get("cwd", "."))
    raw_timeout = arguments.get("timeout")
    if raw_timeout is None:
        timeout = float(getattr(config, "RUN_COMMAND_TIMEOUT", DEFAULT_TIMEOUT))
    else:
        if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)):
            raise ValueError("timeout must be a positive number of seconds")
        timeout = float(raw_timeout)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    maximum = float(getattr(config, "RUN_COMMAND_MAX_TIMEOUT", MAX_TIMEOUT))
    timeout = min(timeout, maximum)
    return raw_argv, cwd, timeout, display


def _clip_output(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    notice = "\n...[truncated]"
    if len(notice) >= limit:
        return text[:limit], True
    return text[: limit - len(notice)] + notice, True


def _terminate_process_group(process: subprocess.Popen, grace: float = TERMINATE_GRACE_SECONDS) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            process.terminate()
        except OSError:
            pass
    try:
        process.wait(timeout=grace)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            process.kill()
        except OSError:
            pass
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass


def _arguments_dict(arguments=None, command=None, argv=None, cwd=None, timeout=None) -> dict:
    if isinstance(arguments, dict):
        if any(value is not None for value in (command, argv, cwd, timeout)):
            raise ValueError("pass run_command arguments either as a dict or as keywords, not both")
        return arguments
    if arguments is not None:
        raise ValueError("run_command arguments must be an object")
    values = {}
    for key, value in (
        ("command", command), ("argv", argv), ("cwd", cwd), ("timeout", timeout)
    ):
        if value is not None:
            values[key] = value
    return values


def describe_action(arguments=None, *, command=None, argv=None, cwd=None, timeout=None) -> str:
    """Builds the exact approval details for one command execution."""
    arguments = _arguments_dict(arguments, command, argv, cwd, timeout)
    raw_argv, cwd_path, timeout_value, display = _validate(arguments)
    details = (
        f"{display}; cwd={cwd_path}; {sandbox.sandbox_label()}; timeout={timeout_value:g}s"
    )
    if sandbox.is_restricted():
        details += f"; network={'allowed' if sandbox.network_allowed() else 'unshared'}"
    return details


def run_command(
    arguments=None,
    *,
    command=None,
    argv=None,
    cwd=None,
    timeout=None,
    cancel_event=None,
) -> str:
    """Executes one approved command and returns a structured JSON result."""
    arguments = _arguments_dict(arguments, command, argv, cwd, timeout)
    raw_argv, cwd, timeout, _display = _validate(arguments)
    if cancel_event is not None and cancel_event.is_set():
        raise TurnCancelled("command cancelled before it started")
    root = _workspace_root()
    wrapped = sandbox.build_command(
        raw_argv,
        workspace=root,
        cwd=cwd,
        network=sandbox.network_allowed(),
    )
    env = None
    if sandbox.is_restricted():
        env = {"PATH": os.environ.get("PATH", "")}
    started = time.monotonic()
    timed_out = False
    process = subprocess.Popen(
        wrapped,
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        env=env,
    )
    try:
        if cancel_event is None:
            out_bytes, err_bytes = process.communicate(timeout=timeout)
        else:
            deadline = time.monotonic() + timeout
            out_bytes, err_bytes = b"", b""
            while True:
                if cancel_event.is_set():
                    _terminate_process_group(process)
                    try:
                        process.communicate(timeout=2)
                    except (subprocess.TimeoutExpired, OSError):
                        pass
                    raise TurnCancelled("command cancelled")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    _terminate_process_group(process)
                    try:
                        out_bytes, err_bytes = process.communicate(timeout=2)
                    except (subprocess.TimeoutExpired, OSError):
                        out_bytes, err_bytes = b"", b""
                    break
                try:
                    out_bytes, err_bytes = process.communicate(
                        timeout=min(0.1, remaining)
                    )
                    break
                except subprocess.TimeoutExpired:
                    continue
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate_process_group(process)
        try:
            out_bytes, err_bytes = process.communicate(timeout=2)
        except (subprocess.TimeoutExpired, OSError):
            out_bytes, err_bytes = b"", b""
    except KeyboardInterrupt:
        _terminate_process_group(process)
        try:
            process.communicate(timeout=2)
        except (subprocess.TimeoutExpired, OSError):
            pass
        raise
    duration_ms = round((time.monotonic() - started) * 1000, 1)
    limit = int(getattr(config, "TOOL_OUTPUT_MAX_CHARS", 32000))
    stdout_text = (out_bytes or b"").decode("utf-8", errors="replace")
    stderr_text = (err_bytes or b"").decode("utf-8", errors="replace")
    stdout_text, stdout_clipped = _clip_output(stdout_text, limit)
    stderr_text, stderr_clipped = _clip_output(stderr_text, limit)
    result = {
        "stdout": stdout_text,
        "stderr": stderr_text,
        "exit_code": process.returncode if process.returncode is not None else -1,
        "cwd": str(cwd),
        "duration_ms": duration_ms,
        "timed_out": timed_out,
        "truncated": stdout_clipped or stderr_clipped,
    }
    return json.dumps(result)
