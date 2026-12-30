"""Inspect the last attempted completion body, excluding transport credentials."""

import json
import os
import re
import tempfile
from pathlib import Path

from src import config, tokenization

request = None
reported = None


def reset():
    global request, reported
    request = reported = None


def capture(kwargs):
    global request, reported
    request = json.loads(json.dumps(kwargs))
    reported = None


def describe(static, rules, schemas, history, provider, model):
    schemas = schemas if request is None else request.get("tools", [])
    history = history if request is None else request["messages"][1:]
    groups = {"static system": static, "tool schemas": schemas, "AGENTS.md": rules,
              "conversation history": [m for m in history if m.get("role") != "tool"],
              "tool outputs": [m for m in history if m.get("role") == "tool"]}
    counts = [f"{k}: {tokenization.estimate_tokens(v, model, provider) if v else 0}" for k, v in groups.items()]
    source = "Last outgoing request" if request else "Preview (before compaction)"
    return "\n".join([source + " — estimated tokens by block", *counts,
                      "Provider usage: " + (reported.describe() if reported else "not reported")])


_SENSITIVE_KEY = re.compile(
    r"authorization|.*api[_-]?key|.*secret.*|token|.*[_-]token", re.I
)
_INLINE_SECRET = re.compile(
    r"(?i)((?:authorization\s*:\s*(?:bearer\s+|basic\s+)?|"
    r"(?:[\w-]*api[_-]?key|access[_-]?token|auth[_-]?token|token)\s*[:=]\s*))\S+"
)


def _redact(value, secrets):
    if isinstance(value, list):
        return [_redact(item, secrets) for item in value]
    if isinstance(value, dict):
        return {k: "[REDACTED]" if _SENSITIVE_KEY.fullmatch(k)
                else _redact(v, secrets) for k, v in value.items()}
    if isinstance(value, str):
        # Tool arguments may be serialized JSON rather than nested dictionaries.
        if value.lstrip().startswith(("{", "[")):
            try:
                parsed = json.loads(value)
            except ValueError:
                pass
            else:
                cleaned = _redact(parsed, secrets)
                if cleaned != parsed:
                    return json.dumps(cleaned, ensure_ascii=False)
        for secret in secrets:
            value = value.replace(secret, "[REDACTED]")
        return _INLINE_SECRET.sub(r"\1[REDACTED]", value)
    return value


def save(path=None):
    if request is None:
        return "No outgoing request to save yet."
    dest = Path(path).expanduser() if path else config.STATE_DIR / "context.json"
    if not dest.is_absolute():
        dest = config.WORKSPACE_DIR / dest
    secrets = sorted(
        (v for k, v in os.environ.items()
         if v and re.search(r"(?i)(api[_-]?key|token|secret|password)$", k)),
        key=len, reverse=True,
    )
    data = json.dumps(_redact(request, secrets), ensure_ascii=False, indent=2)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=dest.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(data + "\n")
        os.replace(temporary, dest)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return f"Saved redacted request to {dest}"
