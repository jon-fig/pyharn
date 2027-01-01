"""Tool-call parsing, argument validation and workspace path checks.

This module owns the protocol edge: turning native SDK messages and the two
provider-specific text serializations (bare JSON and MiniMax XML-ish text) into
the message/tool-call shapes stored in history, validating arguments against the
advertised schema, and checking workspace path containment.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from src import config

# --- Text tool-call protocols ------------------------------------------------
# Some providers return a tool call as ordinary text instead of the native
# tool_calls field. NVIDIA NIM serving MiniMax additionally degrades the model's
# tool-call special tokens into literal text, so its XML-ish serialization
# arrives with a noise string in front of every structural tag:
#
#   NOISE TOOL_OPEN \n NOISE <invoke name="read_file"> NOISE <file_path>...
#
# The tag strings below are assembled from chr() pieces so this file never
# contains the raw sequences: the same sequences are what other tool-call
# parsers scan for, which is the leakage being fixed here.
_MINIMAX_TOKEN_NOISE = "]<]minimax[>["


def _tag(name: str) -> str:
    """Builds an XML tag string without writing angle-bracket literals."""
    return f"{chr(60)}{name}{chr(62)}"


_MINIMAX_OPEN = _tag("tool_call")
_MINIMAX_CLOSE = _tag("/tool_call")
# <invoke name="..."> ... </invoke>, one or more per tool_call block.
_MINIMAX_INVOKE_RE = re.compile(
    chr(60) + r'invoke\s+name="([^"]*)"' + chr(62) + r"(.*?)" + chr(60) + r"/invoke",
    re.DOTALL,
)
# An opening <invoke that never found its </invoke>.
_MINIMAX_INVOKE_START_RE = re.compile(chr(60) + r"invoke\b")
# <param>value</param> inside one invoke.
_MINIMAX_PARAM_RE = re.compile(
    chr(60) + r"([A-Za-z_][\w-]*)" + chr(62) + r"(.*?)" + chr(60) + r"/\1" + chr(62),
    re.DOTALL,
)


THINKING_FIELDS = ("reasoning_content", "reasoning", "thought")


def _clean_extra_content(value):
    """Drops reasoning text from extra_content while keeping opaque signatures."""
    if isinstance(value, dict):
        return {
            key: _clean_extra_content(item)
            for key, item in value.items()
            if key not in THINKING_FIELDS
        }
    if isinstance(value, list):
        return [_clean_extra_content(item) for item in value]
    return value


def _strip_thinking(entry: dict) -> dict:
    """Drops provider reasoning text so it is never stored or replayed."""
    cleaned = {
        key: value for key, value in entry.items() if key not in THINKING_FIELDS
    }
    calls = cleaned.get("tool_calls")
    if isinstance(calls, list):
        for call in calls:
            if isinstance(call, dict) and "extra_content" in call:
                call["extra_content"] = _clean_extra_content(call["extra_content"])
    if "extra_content" in cleaned:
        cleaned["extra_content"] = _clean_extra_content(cleaned["extra_content"])
    return cleaned


def _message_dict(message) -> dict:
    """Normalises an SDK message into the dict shape stored in history.

    The last branch covers duck-typed message objects: dropping their tool_calls
    would leave a role:"tool" message answering a call the history does not
    contain, which the provider rejects. Provider reasoning fields are stripped
    because thinking stays on the event stream, never in the conversation.
    """
    if isinstance(message, dict):
        return _strip_thinking(message)
    if hasattr(message, "model_dump"):
        return _strip_thinking(message.model_dump(exclude_none=True))

    normalised = {
        "role": getattr(message, "role", "assistant"),
        "content": str(getattr(message, "content", "") or ""),
    }
    calls = getattr(message, "tool_calls", None)
    if calls:
        normalised["tool_calls"] = []
        for call in calls:
            entry = {
                "id": getattr(call, "id", ""),
                "type": "function",
                "function": {
                    "name": getattr(getattr(call, "function", None), "name", ""),
                    "arguments": getattr(getattr(call, "function", None), "arguments", "{}"),
                },
            }
            extra = getattr(call, "extra_content", None)
            if extra is not None:
                entry["extra_content"] = _clean_extra_content(extra)
            normalised["tool_calls"].append(entry)
    return normalised


def _parse_text_tool_call(content: str) -> tuple[str, str] | None:
    """Reads a tool call a model wrote as JSON text instead of the native field.

    Returns (tool name, arguments as a JSON string), or None when the text is a
    normal answer. Only a bare JSON object (optionally fenced) is accepted, so a
    prose reply that happens to mention a tool is left alone.
    """
    text = (content or "").strip()
    if not text:
        return None

    if text.startswith("```"):
        text = "\n".join(
            line for line in text.splitlines() if not line.strip().startswith("```")
        ).strip()
    if not text.startswith("{"):
        return None

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None

    # gpt-oss writes {"name", "arguments"}; other models use tool/function and
    # parameters. Placeholders such as "<tool_name>" are not a call.
    name = parsed.get("name") or parsed.get("tool") or parsed.get("function")
    if not isinstance(name, str) or not name.strip() or name.strip().startswith("<"):
        return None

    arguments = parsed.get("arguments", parsed.get("parameters", {}))
    if isinstance(arguments, dict):
        arguments_json = json.dumps(arguments)
    elif isinstance(arguments, str):
        arguments_json = arguments
    else:
        return None
    return name.strip(), arguments_json


def _decode_minimax_param(value: str):
    """Converts one MiniMax parameter from text to its JSON value.

    Only unambiguous JSON values (objects, arrays, true/false/null) are
    converted; numbers stay strings so a numeric-looking file path is not
    silently retyped. Wrong types surface through the schema validation, which
    the model can read and correct.
    """
    text = value.strip()
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return value
    if isinstance(parsed, (dict, list, bool)) or parsed is None:
        return parsed
    return value


def _parse_minimax_tool_calls(content: str) -> list[tuple[str, str]] | None:
    """Reads the tool calls a MiniMax response serialized as text.

    Returns None when the text contains no MiniMax tool-call serialization at
    all, so ordinary prose (even prose that mentions the format) is never
    rewritten. Returns a list of (tool name, arguments JSON) pairs, which is
    empty when serialization is present but no complete call could be read:
    a truncated or malformed call must not be executed.
    """
    if _MINIMAX_TOKEN_NOISE not in content and _MINIMAX_OPEN not in content:
        return None

    cleaned = content.replace(_MINIMAX_TOKEN_NOISE, "")
    calls: list[tuple[str, str]] = []
    for name, body in _MINIMAX_INVOKE_RE.findall(cleaned):
        arguments: dict = {}
        for tag, value in _MINIMAX_PARAM_RE.findall(body):
            arguments[tag] = _decode_minimax_param(value)
        if name.strip():
            calls.append((name.strip(), json.dumps(arguments)))

    if not calls and not (
        _MINIMAX_INVOKE_START_RE.search(cleaned)
        or _MINIMAX_OPEN in cleaned
        or _MINIMAX_CLOSE in cleaned
        # A degraded tag whose name was mangled still starts with a bracket
        # right after the noise, e.g. the open tag reduced to a bare word.
        # Checked against the original text: the noise is stripped from
        # `cleaned` above, so the adjacency can only be seen there.
        or (_MINIMAX_TOKEN_NOISE + chr(60)) in content
    ):
        # The degraded special tokens appeared in ordinary prose, with no
        # attempt at a tool call. Nothing to do and nothing to strip.
        return None
    return calls


_JSON_TYPES = {
    "string": str,
    "boolean": bool,
    "integer": int,
    "number": (int, float),
    "array": list,
    "object": dict,
}


# Tools whose path argument must already exist. write_file is absent on purpose:
# it creates the file, so a missing path is the normal case.
_PATH_ARGUMENTS = {
    "read_file": "path",
    "run_python_file": "file_path",
}

_WORKSPACE_PATH_ARGUMENTS = {
    **_PATH_ARGUMENTS,
    "list_directory": "directory_path",  # legacy path-validation callers
    "write_file": "path",
    "apply_patch": "patch",
}

_PATH_ALIASES = {
    "read_file": ("path", "file_path"),
    "write_file": ("path", "file_path"),
}


def normalize_arguments(name: str, arguments: dict) -> dict:
    """Returns a copy of arguments with backward-compatible path aliases applied."""
    arguments = dict(arguments) if isinstance(arguments, dict) else {}
    if name in ("read_file", "write_file") and "path" not in arguments and "file_path" in arguments:
        arguments["path"] = arguments.pop("file_path")
    return arguments


def _path_argument(name: str, arguments: dict):
    for key in _PATH_ALIASES.get(name, (_WORKSPACE_PATH_ARGUMENTS.get(name),)):
        if key and arguments.get(key) is not None:
            return arguments.get(key)
    return None


def _workspace_path_error(name: str, arguments: dict) -> str | None:
    """Reject paths that resolve outside the configured workspace.

    Resolving before checking also rejects symlinks (including symlinked parent
    directories) that leave the workspace. Python execution itself is not
    confined by this check and still has the host user's filesystem permissions.
    """
    key = _WORKSPACE_PATH_ARGUMENTS.get(name)
    raw = _path_argument(name, arguments) if key else None
    if name == "apply_patch":
        patch = arguments.get("patch")
        raw = patch.get("path") if isinstance(patch, dict) else None
        if not isinstance(raw, str) or not raw.strip():
            return None
    if name == "run_python_code":
        raw = arguments.get("save_as")
        if isinstance(raw, str) and raw:
            path = Path(raw)
            if path.suffix != ".py":
                path = path.with_suffix(".py")
        else:
            return None
    elif name == "apply_patch" or (isinstance(raw, str) and raw.strip()):
        path = Path(raw)
    else:
        return None

    try:
        workspace = config.WORKSPACE_DIR.resolve()
        target = (path if path.is_absolute() else workspace / path).resolve()
    except (OSError, RuntimeError) as exc:
        return f"Error: cannot safely resolve {name} path: {exc}"

    if target != workspace and workspace not in target.parents:
        return (
            f"Error: path '{raw}' resolves outside the workspace ({workspace}). "
            "Use a path within the workspace root."
        )
    return None


def _workspace_listing(limit: int = 25) -> str:
    """Names of the workspace entries, for a "that file does not exist" answer."""
    try:
        entries = sorted(
            entry.name + ("/" if entry.is_dir() else "")
            for entry in config.WORKSPACE_DIR.iterdir()
        )
    except OSError:
        return ""
    if not entries:
        return "(empty)"
    shown = ", ".join(entries[:limit])
    if len(entries) > limit:
        shown += f", … {len(entries) - limit} more"
    return shown


def _missing_path_error(name: str, arguments: dict) -> str | None:
    """Answers a missing workspace path with the workspace and what is in it.

    The server replies "File 'x' not found" without saying where it looked, so a
    turn used to be spent retrying guessed absolute paths. Absolute paths are left
    to the server, which owns the access check.
    """
    key = _PATH_ARGUMENTS.get(name)
    if key is None:
        return None
    raw = _path_argument(name, arguments)
    if not isinstance(raw, str) or not raw.strip():
        return None
    path = Path(raw)
    if path.is_absolute():
        return None

    try:
        workspace = config.WORKSPACE_DIR.resolve()
    except OSError:
        return None
    target = (workspace / path).resolve()
    if target.exists():
        return None
    if target != workspace and workspace not in target.parents:
        return (
            f"Error: '{raw}' resolves outside the workspace ({workspace}). "
            "Use a path relative to the workspace root."
        )

    # List the nearest existing directory: for "out/notes.md" that is "out/",
    # which is usually what the caller meant to look at.
    parent = target.parent
    while not parent.exists() and parent != workspace:
        parent = parent.parent
    listing = _workspace_listing()
    if parent != workspace:
        try:
            names = sorted(
                entry.name + ("/" if entry.is_dir() else "") for entry in parent.iterdir()
            )
            listing = ", ".join(names[:25]) or "(empty)"
        except OSError:
            pass

    return (
        f"Error: file '{raw}' does not exist in the workspace ({workspace}). "
        f"Paths are relative to the workspace root; available: {listing or '(empty)'}."
    )


def _validate_arguments(name: str, parameters: dict | None, arguments: dict) -> str | None:
    """Checks a call against the tool's advertised schema, cheaply.

    The server does validate, but its answer is a generic MCP error the model has
    to guess from. Naming the offending argument and the allowed set lets it
    self-correct on the next iteration instead of repeating the mistake.

    Only the plain JSON-Schema subset the servers actually advertise is checked;
    schemas using $ref/combinators or accepting extra properties are left to the
    server rather than rejected on a guess.
    """
    parameters = parameters if isinstance(parameters, dict) else {}
    properties = parameters.get("properties")
    required = parameters.get("required") or []
    # An empty properties object declares nothing: the MCP server advertises
    # every tool with {"properties": {}, "required": []}, so treating that as a
    # closed set would reject even the arguments the server itself expects
    # ("does not accept argument(s) 'file_path'. Allowed: (none)."). The server
    # owns the real schema and reports missing or unknown fields itself.
    declares_arguments = bool(properties)
    strict = (
        declares_arguments
        and parameters.get("additionalProperties") in (None, False)
        and not parameters.get("$ref")
        and not parameters.get("oneOf")
    )

    # Unknown keys first: "filepath" instead of "file_path" is a typo the model
    # can fix immediately, while "missing required" alone hides the cause.
    if strict:
        unknown = [key for key in arguments if key not in properties]
        if unknown:
            listed = ", ".join(f"'{key}'" for key in unknown)
            allowed = ", ".join(sorted(properties)) or "(none)"
            return (
                f"Error: tool '{name}' does not accept argument(s) {listed}. "
                f"Allowed: {allowed}."
            )

    if isinstance(required, list):
        missing = [key for key in required if key not in arguments]
        if missing:
            listed = ", ".join(f"'{key}'" for key in missing)
            return f"Error: tool '{name}' is missing required argument(s) {listed}."

    if not isinstance(properties, dict):
        return None  # nothing declared, so nothing to type-check

    for key, value in arguments.items():
        spec = properties.get(key)
        if value is None or not isinstance(spec, dict):
            continue
        declared = spec.get("type")
        expected = declared if isinstance(declared, list) else [declared]
        expected = [item for item in expected if item in _JSON_TYPES]
        if not expected:
            continue
        # bool is an int in Python, but not in JSON: {"n": true} is not a count.
        matches = any(
            isinstance(value, _JSON_TYPES[item]) and not (item in ("integer", "number") and isinstance(value, bool))
            for item in expected
        )
        if not matches:
            return (
                f"Error: argument '{key}' for tool '{name}' must be "
                f"{'/'.join(expected)}, got {type(value).__name__}."
            )

    return None
