"""Restricted execution sandbox using bubblewrap (bwrap) on Linux.

``EXEC_SANDBOX_MODE=trusted`` is the default and preserves host execution.
``EXEC_SANDBOX_MODE=restricted`` wraps ``run_command`` in a bwrap namespace that
mounts the workspace writable, most of the system read-only, and hides the home
directory behind ``/tmp``. The sandbox fails closed when bwrap or unprivileged
user namespaces are unavailable; it never silently falls back to host execution.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from src import config

_ENV_PASSTHROUGH = ("PATH", "LANG", "LC_ALL", "TERM")
_PROBE_CACHE: tuple[bool, str] | None = None


def reset_probe_cache() -> None:
    """Drops the cached bwrap probe result (used by tests)."""
    global _PROBE_CACHE
    _PROBE_CACHE = None


def is_restricted() -> bool:
    return str(getattr(config, "EXEC_SANDBOX_MODE", "trusted")).strip().lower() == "restricted"


def sandbox_label() -> str:
    return "sandbox: bwrap (restricted)" if is_restricted() else "sandbox: off (trusted)"


def network_allowed() -> bool:
    return bool(getattr(config, "EXEC_SANDBOX_NET", False))


def probe_bwrap() -> tuple[bool, str]:
    """Checks bwrap and user namespaces once per process; returns (ok, detail)."""
    global _PROBE_CACHE
    if _PROBE_CACHE is not None:
        return _PROBE_CACHE
    executable = shutil.which("bwrap")
    if not executable:
        detail = (
            "Restricted execution requires bubblewrap (bwrap), but it was not found "
            "on PATH. Install bubblewrap or set EXEC_SANDBOX_MODE=trusted."
        )
        _PROBE_CACHE = (False, detail)
        return _PROBE_CACHE
    probe = [executable, "--ro-bind", "/", "/", "--unshare-pid", "--", "true"]
    try:
        result = subprocess.run(
            probe,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        detail = (
            "Restricted execution requires working bubblewrap user namespaces, but "
            f"the bwrap probe could not run: {type(exc).__name__}: {exc}. "
            "Enable unprivileged user namespaces or set EXEC_SANDBOX_MODE=trusted."
        )
        _PROBE_CACHE = (False, detail)
        return _PROBE_CACHE
    if result.returncode != 0:
        stderr = (result.stderr or result.stdout or "").strip()
        detail = (
            "Restricted execution requires working bubblewrap user namespaces, but "
            f"the bwrap probe exited {result.returncode}"
            + (f": {stderr[-400:]}" if stderr else "")
            + ". Unprivileged user namespaces may be disabled (for example on "
            "linux-hardened); enable them or set EXEC_SANDBOX_MODE=trusted."
        )
        _PROBE_CACHE = (False, detail)
        return _PROBE_CACHE
    _PROBE_CACHE = (True, executable)
    return _PROBE_CACHE


def ensure_available() -> str:
    """Returns the bwrap executable path or raises a clear fail-closed error."""
    ok, detail = probe_bwrap()
    if not ok:
        raise RuntimeError(detail)
    return detail


def _env_args(workspace: Path) -> list[str]:
    args: list[str] = []
    for key in _ENV_PASSTHROUGH:
        value = os.environ.get(key)
        if value:
            args.extend(["--setenv", key, value])
    args.extend(["--setenv", "HOME", "/tmp", "--setenv", "TMPDIR", "/tmp"])
    virtual_env = os.environ.get("VIRTUAL_ENV")
    if virtual_env:
        try:
            resolved = Path(virtual_env).expanduser().resolve()
            if resolved.is_relative_to(workspace):
                args.extend(["--setenv", "VIRTUAL_ENV", str(resolved)])
        except OSError:
            pass
    return args


def build_bwrap_args(
    argv: list[str],
    *,
    workspace: str | os.PathLike[str],
    cwd: str | os.PathLike[str],
    network: bool = False,
) -> list[str]:
    """Builds the bwrap arguments for one command, excluding the bwrap path."""
    workspace_path = Path(workspace).resolve()
    cwd_path = Path(cwd).resolve()
    args = [
        "--ro-bind", "/", "/",
        "--bind", str(workspace_path), str(workspace_path),
        "--dev", "/dev",
        "--proc", "/proc",
        "--tmpfs", "/tmp",
        "--clearenv",
    ]
    # A tmpfs over /tmp hides a workspace that lives under /tmp; re-bind it
    # after the tmpfs so restricted mode works for temporary test directories too.
    try:
        if workspace_path.is_relative_to(Path("/tmp").resolve()):
            args.extend(["--bind", str(workspace_path), str(workspace_path)])
    except OSError:
        pass
    args.extend(_env_args(workspace_path))
    args.extend(["--unshare-pid", "--unshare-ipc", "--die-with-parent"])
    args.extend(["--chdir", str(cwd_path)])
    if not network:
        args.append("--unshare-net")
    args.append("--")
    args.extend(list(argv))
    return args


def build_command(
    argv: list[str],
    *,
    workspace: str | os.PathLike[str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
    network: bool | None = None,
) -> list[str]:
    """Returns the full argv, wrapped in bwrap when restricted mode is active."""
    argv = list(argv)
    if not is_restricted():
        return argv
    executable = ensure_available()
    workspace_path = Path(workspace or config.WORKSPACE_DIR).resolve()
    cwd_path = Path(cwd or workspace_path).resolve()
    if network is None:
        network = network_allowed()
    return [executable, *build_bwrap_args(argv, workspace=workspace_path, cwd=cwd_path, network=network)]
