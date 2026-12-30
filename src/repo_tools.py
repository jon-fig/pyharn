"""Bounded, synchronous repository tools. Paths are relative to the active workspace."""

import fnmatch
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path

from src import config

SKIP = {".git", ".venv", "__pycache__", "node_modules", "build", "dist", "target"}
ALWAYS_SKIP = {".git"}
MAX_FILE = 4 * 1024 * 1024
MAX_PATHS = 50000


def _root():
    return config.WORKSPACE_DIR.resolve()


def contained(raw):
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("expected a non-empty workspace-relative path")
    path = Path(raw)
    if ".." in path.parts or path.is_absolute() or raw.startswith("-"):
        raise ValueError(f"expected a workspace-relative path: {raw}")
    root = _root()
    target = (root / path).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"path outside workspace: {raw}")
    return target


def _command(argv, limit):
    # Keep large diffs out of Python memory even when the caller needs only a preview.
    try:
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            result = subprocess.run(argv, cwd=config.WORKSPACE_DIR, stdin=subprocess.DEVNULL,
                                    stdout=out, stderr=err, timeout=10, check=False)
            out.seek(0)
            err.seek(0)
            return result.returncode, out.read(limit + 1), err.read(512).decode(errors="replace").strip()
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"command timed out after 10s: {argv[0]}") from exc


def _git(*args, limit):
    if not shutil.which("git"):
        raise ValueError("git is not installed")
    code, data, error = _command(["git", "--no-optional-locks", "--literal-pathspecs", *args], limit)
    if code:
        raise ValueError(error or "git command failed")
    return data


def _git_preview(args):
    limit = config.TOOL_OUTPUT_MAX_CHARS
    try:
        data = _git(*args, limit=limit)
    except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
        return json.dumps({"error": str(exc)})
    notice = "\n[truncated; narrow by path]" if len(data) > limit else ""
    return data[:limit].decode(errors="replace").rstrip() + notice or "(no changes)"


def git_status():
    return _git_preview(["status", "--short", "--", "."])


def git_diff(path=None, staged=False):
    name = "." if path is None else contained(path).relative_to(_root()).as_posix()
    return _git_preview(["diff", "--relative", "--no-ext-diff", "--no-textconv",
                         *(["--cached"] if staged else []), "--", name])


def _path_or_root(path):
    """Empty/whitespace paths mean the workspace root, like an omitted path."""
    if path is None or (isinstance(path, str) and not path.strip()):
        return "."
    return path


def _files(path, include_ignored=False):
    root = _root()
    base = contained(path)
    if not base.exists():
        raise ValueError(f"missing path: {path}")
    if base.is_file():
        parts = set(base.relative_to(root).parts)
        if ALWAYS_SKIP & parts or (not include_ignored and not SKIP.isdisjoint(parts)):
            return []
        return [base]
    if not base.is_dir():
        raise ValueError("expected directory or regular file")
    names = []
    if shutil.which("git") and _command(["git", "rev-parse", "--is-inside-work-tree"], 64)[0] == 0:
        argv = ["ls-files", "-z", "--cached", "--others"]
        if not include_ignored:
            argv.append("--exclude-standard")
        argv.extend(["--", base.relative_to(root).as_posix()])
        data = _git(*argv, limit=MAX_FILE)
        if len(data) > MAX_FILE:
            raise ValueError("file inventory truncated; narrow path")
        names = [Path(os.fsdecode(item)) for item in data.split(b"\0") if item]
    else:
        skip_dirs = ALWAYS_SKIP if include_ignored else SKIP
        for directory, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in skip_dirs)
            names.extend(Path(directory, f).relative_to(root) for f in files)
            if len(names) > MAX_PATHS:
                raise ValueError("file inventory truncated; narrow path")
    if len(names) > MAX_PATHS:
        raise ValueError("file inventory truncated; narrow path")
    paths = []
    for name in sorted(set(names)):
        p = root / name
        if not ALWAYS_SKIP.isdisjoint(name.parts):
            continue
        if not include_ignored and not SKIP.isdisjoint(name.parts):
            continue
        try:
            if not p.resolve().is_relative_to(root):
                continue
            if not stat.S_ISREG(p.stat().st_mode):
                continue
        except OSError:
            continue
        paths.append(p)
    return paths


def _pattern(pattern):
    if Path(pattern).is_absolute() or ".." in Path(pattern).parts:
        raise ValueError("pattern must be workspace-relative")


def _matches(name, pattern):
    if "/" not in pattern:
        return fnmatch.fnmatchcase(Path(name).name, pattern)
    return Path(name).full_match(pattern, case_sensitive=True) if hasattr(Path, "full_match") else (
        Path(name).match(pattern) or (pattern.startswith("**/") and Path(name).match(pattern[3:]))
    )


class _Rows:
    def __init__(self, maximum):
        if maximum < 1:
            raise ValueError("max_results must be positive")
        self.maximum = min(maximum, 1000)
        self.rows = []
        self.size = self.omitted = 0

    def add(self, value):
        if self.omitted or len(self.rows) >= self.maximum or self.size + len(value) + 1 > config.TOOL_OUTPUT_MAX_CHARS:
            self.omitted += 1
        else:
            self.rows.append(value)
            self.size += len(value) + 1

    def result(self):
        if self.omitted:
            self.rows.append(f"[truncated: {self.omitted} more results]")
        return "\n".join(self.rows) or "(no matches)"


def glob(pattern, path=".", max_results=200, include_ignored=False):
    _pattern(pattern)
    path = _path_or_root(path)
    rows = _Rows(max_results)
    root = _root()
    for p in _files(path, include_ignored=include_ignored):
        name = p.relative_to(root).as_posix()
        if _matches(name, pattern):
            rows.add(name)
    return rows.result()


def _text(p):
    if not p.is_file() or p.stat().st_size > MAX_FILE:
        raise ValueError(f"not a regular text file within {MAX_FILE} bytes: {p.name}")
    with p.open("rb") as handle:
        data = handle.read(MAX_FILE + 1)
    if len(data) > MAX_FILE or b"\0" in data:
        raise ValueError(f"binary or oversized file: {p.name}")
    return data.decode("utf-8")


def grep(pattern, path=".", file_glob=None, case_sensitive=True, max_results=100,
         include_ignored=False):
    if file_glob:
        _pattern(file_glob)
    path = _path_or_root(path)
    try:
        regex = re.compile(pattern, 0 if case_sensitive else re.IGNORECASE)
    except re.error as exc:
        raise ValueError(f"invalid regex: {exc}") from exc
    rows = _Rows(max_results)
    files = _files(path, include_ignored=include_ignored)
    rg = shutil.which("rg")
    names = [p.relative_to(_root()).as_posix() for p in files]
    names = [n for n in names if not file_glob or _matches(n, file_glob)]
    # Use rg to select matching files in bounded argv batches. Format results
    # identically in both backends; unsupported rg regexes, errors and
    # over-limit output fall back to the safe Python scan for the same batch.
    for start in range(0, len(names), 64):
        batch = names[start:start + 64]
        if rg:
            code, data, _ = _command([rg, "--no-config", "-l", "-0",
                                      *(["-i"] if not case_sensitive else []),
                                      "-e", pattern, "--", *batch], MAX_FILE)
            if code in (0, 1) and len(data) <= MAX_FILE:
                found = set(data.split(b"\0"))
                batch = [n for n in batch if os.fsencode(n) in found]
        for name in batch:
            try:
                lines = _text(contained(name)).splitlines()
            except (OSError, ValueError):
                continue
            for number, line in enumerate(lines, 1):
                if regex.search(line):
                    excerpt = line if len(line) <= 200 else line[:200] + f"…[{len(line)-200} chars omitted]"
                    rows.add(f"{name}:{number}:{excerpt}")
    return rows.result()


def read_file(path=None, start_line=1, end_line=None, *, file_path=None):
    if path is None and file_path is not None:
        path = file_path
    lines = _text(contained(path)).splitlines()
    if start_line < 1 or (end_line is not None and end_line < start_line):
        raise ValueError("expected 1-based inclusive start_line <= end_line")
    output = []
    budget = config.TOOL_OUTPUT_MAX_CHARS
    clipped = False
    for n in range(start_line, min(len(lines), end_line or len(lines)) + 1):
        row = f"{n}: {lines[n-1]}"
        if len(row) + 1 > budget:
            clipped = True
            if not output:
                output.append(row[:budget] + "…[line clipped]")
            break
        output.append(row)
        budget -= len(row) + 1
    next_line = start_line + len(output)
    header = f"{path}: {len(lines)} total lines; truncated={clipped}"
    if next_line <= len(lines):
        header += f"; next start_line={next_line}"
    return "\n".join([header, *output])


def write_file(path=None, content=None, overwrite=False, *, file_path=None):
    """Writes UTF-8 text inside the workspace, atomically where possible."""
    if path is None and file_path is not None:
        path = file_path
    if not isinstance(path, str) or not path.strip():
        raise ValueError("expected a non-empty workspace-relative path")
    if not isinstance(content, str):
        raise ValueError("content must be a string")
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be boolean")
    target = contained(path)
    root = _root()
    if (root / path).is_symlink():
        raise ValueError("cannot write through a symlink")
    data = content.encode("utf-8")
    if len(data) > MAX_FILE:
        raise ValueError("content exceeds file size limit")
    if target.exists():
        if target.is_dir():
            raise ValueError(f"path is a directory: {path}")
        if not overwrite:
            raise ValueError(f"file exists (set overwrite=true to replace): {path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.close()
            if target.exists():
                tmp_path.chmod(stat.S_IMODE(target.stat().st_mode))
                os.replace(tmp_path, target)
            else:
                os.link(tmp_path, target)  # exclusive publication: never overwrite
        finally:
            tmp_path.unlink(missing_ok=True)
    return f"Successfully wrote to {path}. Size: {len(data) / 1024:.2f} KB"


def apply_patch(patch):
    """One file, exact UTF-8 preimage hunks at original 1-based line starts."""
    try:
        if not isinstance(patch, dict):
            raise ValueError("patch must be an object")
        missing = [key for key in ("op", "path", "hunks") if key not in patch]
        if missing:
            raise ValueError("patch is missing: " + ", ".join(missing))
        name, op, hunks = patch["path"], patch["op"], patch["hunks"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("patch path must be a non-empty string")
        if op not in ("create", "update", "delete"):
            raise ValueError("expected create, update or delete")
        if not isinstance(hunks, list) or not hunks:
            raise ValueError("at least one hunk required")
        p = contained(name)
        root = _root()
        if (root / name).is_symlink():
            raise ValueError("cannot replace a symlink")
        if op == "create" and p.exists():
            raise ValueError("file already exists")
        old = "" if op == "create" else _text(p)
        lines = old.splitlines(keepends=True)
        offsets = [0]
        for line in lines:
            offsets.append(offsets[-1] + len(line))
        cursor = added = removed = 0
        chunks = []
        for h in hunks:
            if not isinstance(h, dict) or any(key not in h for key in ("line", "old", "new")):
                raise ValueError("each hunk needs line, old and new")
            n, before, after = h["line"], h["old"], h["new"]
            if type(n) is not int or not 1 <= n <= len(offsets):
                raise ValueError(f"invalid original line: {n}")
            if not isinstance(before, str) or not isinstance(after, str):
                raise ValueError("hunk old/new must be strings")
            pos = offsets[n-1]
            if pos < cursor or not old.startswith(before, pos):
                raise ValueError(f"preimage mismatch at original line {n}")
            chunks.extend((old[cursor:pos], after))
            cursor = pos + len(before)
            added += len(after.splitlines())
            removed += len(before.splitlines())
        new = "".join(chunks) + old[cursor:]
        if op == "delete":
            if new:
                raise ValueError("deletion requires matching the complete file")
            p.unlink()
        else:
            if len(new.encode()) > MAX_FILE:
                raise ValueError("result exceeds file size limit")
            with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as tmp:
                tmp_path = Path(tmp.name)
                try:
                    tmp.write(new.encode())
                    tmp.close()
                    if op == "create":
                        os.link(tmp_path, p)  # exclusive publication: never overwrite
                    else:
                        tmp_path.chmod(stat.S_IMODE(p.stat().st_mode))
                        os.replace(tmp_path, p)
                finally:
                    tmp_path.unlink(missing_ok=True)
        return json.dumps({"path": name, "op": op, "added": added, "removed": removed})
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        return json.dumps({"error": str(exc)})
