"""Pure workspace/state resolution; directory creation belongs to startup."""

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RuntimePaths:
    workspace: Path
    state: Path
    create_workspace: bool = False


def resolve_paths(
    workspace: str | Path | None = None,
    *,
    cwd: str | Path | None = None,
    source_root: str | Path | None = None,
    state_dir: str | Path | None = None,
    validate: bool = True,
) -> RuntimePaths:
    cwd = Path(cwd or Path.cwd()).resolve()
    source_root = Path(source_root or Path(__file__).resolve().parent.parent).resolve()
    # Installed wheels are not source checkouts. Git worktrees have a .git file.
    checkout = (source_root / ".git").exists() and (source_root / "pyproject.toml").is_file()
    fallback = workspace is None and checkout and cwd.is_relative_to(source_root)
    if fallback:
        target = source_root / "workspace"
    elif workspace is not None:
        target = Path(workspace).expanduser()
    else:
        target = cwd
    target = (cwd / target).resolve()
    if validate and not target.is_dir() and not (fallback and not target.exists()):
        raise ValueError(f"Workspace must be an existing directory: {target}")

    override = state_dir if state_dir is not None else os.getenv("PYHARN_STATE_DIR")
    if override:
        state = (cwd / Path(override).expanduser()).resolve()
    else:
        base = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local" / "share").expanduser()
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", target.name).strip("-") or "workspace"
        digest = hashlib.sha256(os.fsencode(str(target))).hexdigest()[:12]
        state = (cwd / base / "pyharn" / f"{slug[:48]}-{digest}").resolve()
    if validate and state.is_relative_to(target):
        raise ValueError(f"State directory must be outside the workspace: {state}")
    return RuntimePaths(target, state, fallback)
