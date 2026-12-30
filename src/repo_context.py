"""Workspace rules are loaded once per activation; nested rules are opt-in."""

from src.repo_tools import contained

rules = ""


def load_rules():
    global rules
    rules = ""
    try:
        path = contained("AGENTS.md")
        if not path.is_file():
            return
        with path.open("rb") as stream:
            data = stream.read(8193)
        lines = data[:8192].decode("utf-8", errors="replace").splitlines()
        rules = "\n".join(lines[:200])
        if len(lines) > 200 or len(data) > 8192:
            rules += "\n[AGENTS.md truncated at 200 lines / 8192 bytes; read remaining lines from AGENTS.md with read_file on demand]"
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"[Workspace] Could not load AGENTS.md: {exc}")
