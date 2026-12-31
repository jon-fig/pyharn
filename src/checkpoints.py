"""Lightweight per-turn file checkpoints for /undo.

A checkpoint captures the pre-edit bytes and mode of every file the agent
mutates during one user turn, plus the post-edit SHA-256 hash. It lives under
the resolved state directory, never inside the target repository. Undo restores
only agent-owned edits and refuses to overwrite files that changed after the
checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src import config

CHECKPOINT_DIRNAME = "checkpoints"
MAX_CHECKPOINTS = 20

_turn: dict | None = None


def _workspace_root() -> Path:
    return Path(config.WORKSPACE_DIR).resolve()


def _checkpoint_root() -> Path:
    return Path(config.STATE_DIR) / CHECKPOINT_DIRNAME


def _short_label(prompt: str) -> str:
    text = " ".join(str(prompt or "").split())
    if not text:
        return "(no prompt)"
    return text[:80] + ("…" if len(text) > 80 else "")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str | None:
    try:
        return _sha256_bytes(path.read_bytes())
    except OSError:
        return None


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=True, indent=2).encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(payload)
            tmp.close()
            os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)


def _git_status(root: Path) -> str | None:
    try:
        inside = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--is-inside-work-tree"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if inside.returncode != 0 or inside.stdout.strip() != "true":
            return None
        result = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain=v1", "-z"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=5,
            check=False,
        )
        if result.returncode != 0:
            return None
        return result.stdout.decode("utf-8", errors="surrogateescape")
    except (OSError, subprocess.SubprocessError):
        return None


def begin_turn(prompt: str = "") -> None:
    """Starts a new user-turn checkpoint scope."""
    global _turn
    _turn = {
        "label": _short_label(prompt),
        "root": str(_workspace_root()),
        "ran_command": False,
    }


def _ensure_turn() -> dict:
    global _turn
    root = str(_workspace_root())
    if _turn is None or _turn.get("root") != root:
        begin_turn("")
    return _turn


def _manifest_path(checkpoint_dir: Path) -> Path:
    return checkpoint_dir / "manifest.json"


def _save_turn_manifest(turn: dict) -> None:
    checkpoint = turn.get("checkpoint")
    if not checkpoint:
        return
    _atomic_write_json(_manifest_path(Path(checkpoint["dir"])), checkpoint["manifest"])


def _new_checkpoint(turn: dict) -> dict:
    root = Path(turn["root"])
    checkpoint_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f") + "-" + uuid.uuid4().hex[:4]
    cp_dir = _checkpoint_root() / checkpoint_id
    (cp_dir / "backups").mkdir(parents=True, exist_ok=True)
    manifest = {
        "id": checkpoint_id,
        "timestamp": _now_iso(),
        "label": turn.get("label", "(no prompt)"),
        "repo_root": str(root),
        "git_status": _git_status(root),
        "ran_command": bool(turn.get("ran_command")),
        "files": [],
    }
    checkpoint = {"id": checkpoint_id, "dir": str(cp_dir), "manifest": manifest}
    turn["checkpoint"] = checkpoint
    _save_turn_manifest(turn)
    return checkpoint


def _resolve_mutation(arguments: dict, tool_name: str) -> tuple[Path | None, str | None, str]:
    arguments = dict(arguments) if isinstance(arguments, dict) else {}
    op = ""
    if tool_name == "write_file":
        raw = arguments.get("path") or arguments.get("file_path")
        op = "write"
    elif tool_name == "apply_patch":
        patch = arguments.get("patch")
        raw = patch.get("path") if isinstance(patch, dict) else None
        op = str(patch.get("op", "")) if isinstance(patch, dict) else ""
    else:
        return None, None, op
    if not isinstance(raw, str) or not raw.strip():
        return None, None, op
    root = _workspace_root()
    try:
        target = (root / Path(raw)).resolve()
        rel = target.relative_to(root).as_posix()
    except (OSError, ValueError):
        return None, None, op
    return target, rel, op


def prepare_file_mutation(tool_name: str, arguments: dict) -> dict | None:
    """Snapshots one file before a write_file/apply_patch mutation."""
    target, relative, op = _resolve_mutation(arguments, tool_name)
    if target is None or relative is None:
        return None
    turn = _ensure_turn()
    checkpoint = turn.get("checkpoint")
    if checkpoint is None:
        checkpoint = _new_checkpoint(turn)
    manifest = checkpoint["manifest"]
    for entry in manifest["files"]:
        if entry["path"] == relative:
            return {
                "checkpoint_id": checkpoint["id"],
                "entry": entry,
                "dir": checkpoint["dir"],
                "new": False,
            }
    cp_dir = Path(checkpoint["dir"])
    index = len(manifest["files"]) + 1
    existed = target.is_file()
    backup = None
    mode = None
    pre_sha = None
    if existed:
        data = target.read_bytes()
        pre_sha = _sha256_bytes(data)
        mode = stat.S_IMODE(target.stat().st_mode)
        backup_name = f"backups/{index:04d}.bin"
        backup_path = cp_dir / backup_name
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        backup_path.write_bytes(data)
        backup = backup_name
    entry = {
        "path": relative,
        "abs_path": str(target),
        "existed": bool(existed),
        "backup": backup,
        "mode": mode,
        "pre_sha256": pre_sha,
        "post_sha256": None,
        "post_exists": None,
        "tool": tool_name,
        "op": op,
    }
    manifest["files"].append(entry)
    _save_turn_manifest(turn)
    return {
        "checkpoint_id": checkpoint["id"],
        "entry": entry,
        "dir": checkpoint["dir"],
        "new": True,
    }


def finish_file_mutation(token: dict | None, succeeded: bool) -> None:
    """Finalizes a file entry after the native tool ran."""
    if not token:
        return
    turn = _ensure_turn()
    checkpoint = turn.get("checkpoint")
    if not checkpoint or checkpoint.get("id") != token.get("checkpoint_id"):
        return
    manifest = checkpoint["manifest"]
    entry = token.get("entry")
    if not succeeded:
        if token.get("new", True) and entry in manifest["files"]:
            manifest["files"].remove(entry)
            if entry.get("backup"):
                Path(checkpoint["dir"], entry["backup"]).unlink(missing_ok=True)
        if not manifest["files"]:
            shutil.rmtree(checkpoint["dir"], ignore_errors=True)
            turn["checkpoint"] = None
        else:
            _save_turn_manifest(turn)
        return
    target = Path(entry["abs_path"])
    post_exists = target.is_file()
    entry["post_exists"] = post_exists
    entry["post_sha256"] = _sha256_file(target) if post_exists else None
    checkpoint["manifest"]["ran_command"] = bool(turn.get("ran_command"))
    _save_turn_manifest(turn)
    _prune_checkpoints()


def note_command() -> None:
    """Records that run_command executed during this turn/checkpoint."""
    turn = _ensure_turn()
    turn["ran_command"] = True
    checkpoint = turn.get("checkpoint")
    if checkpoint is not None:
        checkpoint["manifest"]["ran_command"] = True
        _save_turn_manifest(turn)


def _prune_checkpoints() -> None:
    root = _checkpoint_root()
    if not root.is_dir():
        return
    directories = [path for path in root.iterdir() if path.is_dir()]
    directories.sort(key=lambda path: path.name, reverse=True)
    for old in directories[MAX_CHECKPOINTS:]:
        shutil.rmtree(old, ignore_errors=True)


def _manifest_dirs() -> list[tuple[dict, Path]]:
    root = _checkpoint_root()
    if not root.is_dir():
        return []
    active = str(_workspace_root())
    entries: list[tuple[dict, Path]] = []
    for directory in root.iterdir():
        if not directory.is_dir():
            continue
        try:
            manifest = json.loads(_manifest_path(directory).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(manifest, dict) or not manifest.get("id"):
            continue
        if manifest.get("repo_root") not in (None, active):
            continue
        entries.append((manifest, directory))
    entries.sort(key=lambda item: (item[0].get("timestamp", ""), item[0].get("id", "")), reverse=True)
    return entries


def list_checkpoints() -> list[dict]:
    """Returns saved checkpoints for the active workspace, newest first."""
    return [manifest for manifest, _directory in _manifest_dirs()]


def format_list() -> str:
    """Formats saved checkpoints for /undo list and /checkpoints."""
    checkpoints = list_checkpoints()
    if not checkpoints:
        return "[Undo] No saved checkpoints for this workspace."
    lines = ["[Undo] Saved checkpoints (newest first):"]
    for manifest in checkpoints:
        paths = ", ".join(entry.get("path", "?") for entry in manifest.get("files", [])) or "(no files)"
        lines.append(
            f"  {manifest.get('id')} | {manifest.get('timestamp')} | "
            f"{manifest.get('label', '')} | {paths}"
        )
    return "\n".join(lines)


def undo(force: bool = False) -> str:
    """Reverts the latest checkpoint with hash protection for later edits."""
    entries = _manifest_dirs()
    if not entries:
        return "[Undo] No saved checkpoints to undo for this workspace."
    manifest, checkpoint_dir = entries[0]
    checkpoint_id = manifest.get("id")
    restored: list[str] = []
    removed: list[str] = []
    skipped: list[tuple[str, str]] = []
    for entry in manifest.get("files", []):
        if entry.get("undone"):
            continue
        target = Path(entry.get("abs_path") or (Path(manifest.get("repo_root", ".")) / entry["path"]))
        expected_post_exists = bool(entry.get("post_exists", entry.get("post_sha256") is not None))
        mismatch_reason = None
        if expected_post_exists:
            if not target.is_file():
                mismatch_reason = "file is missing or changed after the checkpoint"
            else:
                current_hash = _sha256_file(target)
                expected_hash = entry.get("post_sha256")
                if expected_hash is None or current_hash != expected_hash:
                    mismatch_reason = "current file hash differs from the checkpoint post-edit hash"
        elif target.exists():
            mismatch_reason = "file was recreated after the checkpoint"
        if mismatch_reason and not force:
            skipped.append((entry["path"], mismatch_reason))
            continue
        try:
            if entry.get("existed"):
                backup = entry.get("backup")
                if not backup:
                    skipped.append((entry["path"], "missing backup snapshot"))
                    continue
                data = (checkpoint_dir / backup).read_bytes()
                target.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                    tmp_path = Path(tmp.name)
                    try:
                        tmp.write(data)
                        tmp.close()
                        if entry.get("mode") is not None:
                            os.chmod(tmp_path, int(entry["mode"]))
                        os.replace(tmp_path, target)
                    finally:
                        tmp_path.unlink(missing_ok=True)
                restored.append(entry["path"])
            else:
                if target.exists():
                    target.unlink()
                removed.append(entry["path"])
            entry["undone"] = True
        except OSError as exc:
            skipped.append((entry["path"], f"restore failed: {exc}"))
    lines = [f"[Undo] Checkpoint {checkpoint_id} ({manifest.get('label', '')}):"]
    for path in restored:
        lines.append(f"  restored {path}")
    for path in removed:
        lines.append(f"  removed {path}")
    for path, reason in skipped:
        lines.append(f"  skipped {path}: {reason}; refusing to overwrite")
    if manifest.get("ran_command"):
        lines.append(
            "  note: run_command ran during this turn; arbitrary shell side effects "
            "(installs, external writes) are not automatically rolled back by file checkpoints."
        )
    if not restored and not removed and not skipped:
        lines.append("  no files to restore")
    if skipped:
        # Retain all backups, but don't replay successful restores on a retry.
        _atomic_write_json(_manifest_path(checkpoint_dir), manifest)
        if not force:
            lines.append("  checkpoint retained; use /undo --force to override hash conflicts.")
    else:
        shutil.rmtree(checkpoint_dir)
    global _turn
    if _turn and (_turn.get("checkpoint") or {}).get("id") == checkpoint_id:
        _turn = None
    return "\n".join(lines)
