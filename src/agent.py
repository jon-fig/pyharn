"""
Core agentic loop.

Every iteration resends the whole conversation, so on a token-limited provider
the cost of a turn grows with the square of the iteration count. This module keeps
that growth in check at the four points that matter:

* the tool surface - a filtered, compressed presentation of the server's schemas
  (Stages 1-2);
* the system prompt - short, with workspace rules after the static block;
* tool output - capped at the MCP bridge (Stage 4, see src/mcp_client.py);
* history - old tool exchanges collapsed (Stage 5, see src/budget.py);
* the request itself - explicit output overrides, reactive retries for overload and context overflow, and a pre-flight refusal
  instead of an oversized request (Stage 7).
"""

import json
import math
import random
import re
import time
import types
import uuid
from email.utils import parsedate_to_datetime
from pathlib import Path

from openai import APIConnectionError

from src import config, context_view, environment, models, native_tools, providers, repo_context, tokenization, usage
from src.budget import build_payload, compact_history, maybe_auto_compact
from src.config import LLM_MAX_RETRIES
from src.llm_client import get_llm_client
from src.memory import save_memory
from src.usage_report import TokenUsage

# Harness state is not a file/exec operation, so it stays in-process. The old
# save_memory alias remains callable without being advertised beside memory_save.
HARNESS_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "python_environment_info",
            "description": (
                "Report the interpreter, virtualenv, workspace directory and installed "
                "packages used by the Python tools. Call this before guessing why an import fails."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
]
HARNESS_TOOL_MAP = {
    "save_memory": save_memory,
    "python_environment_info": environment.python_environment_info,
}

# Stage 1: the tools a coding turn needs, plus the diagnostics that stop a turn
# from being spent guessing where code runs. install_package is exposed again now
# that one environment serves the whole agent, but dispatch() intercepts it: the
# harness asks the user before anything is installed. Deliberately hidden:
# list_sessions and the unused input helpers of the server.
# Legacy MCP filesystem tools are superseded by native tools. In particular
# list_directory crawls .venv/ and explodes the token budget; read_file and
# write_file have native ignore-aware/contained equivalents with the same names.
LEGACY_MCP_DUPLICATES = {"read_file", "write_file", "list_directory"}
KEEP_TOOLS = {
    "run_python_code",
    "run_python_file",
    "clear_session",
    "list_installed_packages",
    "list_python_environments",
    "install_package",
} - LEGACY_MCP_DUPLICATES

# Stage 2: presentation-only short descriptions. The server remains the source of
# truth for names, types and required arguments; this map only replaces prose that
# would otherwise be resent on every request (run_python_code's is 825 chars).
# Each one names the interpreter or directory the tool actually uses, because
# "which environment?" was the expensive question in practice.
SHORT_DESCRIPTIONS = {
    "read_file": "Read a text file (never a CSV); paths are workspace-relative.",
    "write_file": "Write a workspace file; overwrite to replace.",
    "run_python_code": "Run inline Python in the agent venv; relative paths start at the workspace.",
    "run_python_file": "Run a .py file from the workspace with the agent venv interpreter.",
    "clear_session": "Reset the Python session and its variables.",
    "list_installed_packages": "List packages installed in the venv that runs agent code.",
    "list_python_environments": "List the Python interpreters the tool server can use.",
    "install_package": "Install a package into the agent venv; the user must approve it.",
}
MAX_DESCRIPTION_CHARS = 90

# Stage 3: role, sandbox scope, and the two rules that prevent token blowups.
SYSTEM_PROMPT = """You are a coding agent. Paths are relative to the active workspace; Python executes with host privileges in trusted/local mode.
Follow the supplied AGENTS.md project rules. Read nested AGENTS.md on demand when working in subdirectories.
Locate code with glob/grep, read targeted line ranges with read_file, edit minimally with apply_patch, and review with git_diff/git_status. Reserve write_file for new files.
When the user names a file or folder, inspect that path directly with read_file or glob scoped to it; if a named file is missing from default glob results, try read_file or glob with include_ignored=True.
Use memory_read/memory_save only when requested or genuinely relevant, not every turn.
If an import fails, call python_environment_info or list_installed_packages before retrying; install_package asks the user first, so say why the package is needed.
Issue independent tool calls together in one response.
Reply with a short summary of what you did and what is left."""

# Appended (after the cacheable prefix) only to the request that has no tools, so
# the model writes the turn's summary instead of another plan it cannot execute.
FINAL_ITERATION_NOTE = """

--- Final iteration ---
No tools are available for this response. Do not describe a call you cannot make.
Summarise what you completed, what is left, and which files hold the result."""

# One identical repeat within a turn is always a loop, never a coincidence: the
# conversation has not changed, so the tool cannot return anything new. The head
# of the earlier result is enough for the model to continue.
DUPLICATE_HEAD_CHARS = 400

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


class BudgetExceeded(RuntimeError):
    """The conversation cannot be sent without the provider rejecting it."""


class AgentError(RuntimeError):
    """The turn did not finish; the CLI reports this instead of printing an answer."""


_DURATION = re.compile(r"(?:(\d+)m)?([\d.]+)s")


def _seconds_from_header(value) -> float:
    if not value:
        return 0.0
    match = _DURATION.fullmatch(str(value).strip())
    if match:
        minutes, seconds = match.groups()
        return float(minutes or 0) * 60 + float(seconds)
    try:
        return float(str(value).strip().rstrip("s"))
    except ValueError:
        return 0.0


def _present_schema(schema: dict) -> dict:
    """Compresses one server schema for the wire (presentation only)."""
    function = schema.get("function") or {}
    name = function.get("name", "")

    description = SHORT_DESCRIPTIONS.get(name) or (function.get("description") or "")
    description = " ".join(description.split())[:MAX_DESCRIPTION_CHARS]

    # Deep copy so the server's own definitions are never mutated.
    parameters = json.loads(json.dumps(function.get("parameters") or {}, default=str))
    parameters.pop("description", None)
    parameters.pop("title", None)
    for prop in (parameters.get("properties") or {}).values():
        if isinstance(prop, dict):
            prop.pop("description", None)
            prop.pop("title", None)

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


def get_tooling():
    """Returns (openai_schemas, dispatch) for the MCP tool server.

    dispatch(name, arguments) -> str, and is responsible for its own errors.
    """
    # Imported lazily so importing this module never pays the server startup cost.
    from src.mcp_client import get_bridge

    try:
        server_schemas = get_bridge().openai_schemas()
    except (RuntimeError, OSError) as exc:
        print(f"[Tools] MCP unavailable; using native tools: {exc}")
        server_schemas = []
    schemas = [
        _present_schema(schema)
        for schema in server_schemas
        if schema["function"]["name"] in KEEP_TOOLS - native_tools.HANDLERS.keys()
        and schema["function"]["name"] not in LEGACY_MCP_DUPLICATES
    ] + HARNESS_TOOL_SCHEMAS + native_tools.SCHEMAS
    parameters_by_name = {
        schema["function"]["name"]: schema["function"].get("parameters") or {}
        for schema in schemas
    }

    def dispatch(name, arguments):
        # Enforce the filter on the call path too: hiding a tool from the schema
        # does not stop a hallucinated call from reaching the server.
        if name not in parameters_by_name and name not in HARNESS_TOOL_MAP:
            return f"Error: tool '{name}' is not enabled in this harness."

        arguments = dict(arguments) if isinstance(arguments, dict) else {}
        # Backward-compatible alias for direct callers: the advertised schema
        # only names `path`, but legacy `file_path` calls are accepted here.
        if name in ("read_file", "write_file") and "path" not in arguments and "file_path" in arguments:
            arguments["path"] = arguments.pop("file_path")
        problem = _validate_arguments(name, parameters_by_name.get(name), arguments)
        if problem:
            return problem

        path_problem = _workspace_path_error(name, arguments)
        if path_problem:
            return path_problem

        if name == "install_package":
            # Never a pass-through: validation, the global-interpreter refusal, the
            # user's approval and the post-install import check all happen inside.
            # The model asking in prose does not install anything.
            return environment.install_package(arguments)
        if name in HARNESS_TOOL_MAP:
            try:
                return HARNESS_TOOL_MAP[name](**arguments)
            except (TypeError, ValueError, OSError, RuntimeError) as exc:
                return f"Error: {name}: {exc}"

        missing = _missing_path_error(name, arguments)
        if missing:
            return missing
        if name in native_tools.HANDLERS:
            try:
                return native_tools.HANDLERS[name](**arguments)
            except (ValueError, OSError, TypeError, RuntimeError, re.error, TimeoutError) as exc:
                return f"Error: {name}: {exc}"
        # Resolved per call so a bridge that died mid-turn is replaced instead of
        # failing every later tool call in the turn.
        return get_bridge().call(name, arguments)

    return schemas, dispatch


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
    "list_directory": "directory_path",
}

_WORKSPACE_PATH_ARGUMENTS = {
    **_PATH_ARGUMENTS,
    "write_file": "path",
}

_PATH_ALIASES = {
    "read_file": ("path", "file_path"),
    "write_file": ("path", "file_path"),
}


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
    if name == "run_python_code":
        raw = arguments.get("save_as")
        if isinstance(raw, str) and raw:
            path = Path(raw)
            if path.suffix != ".py":
                path = path.with_suffix(".py")
        else:
            return None
    elif name == "list_directory" and (raw is None or raw == ""):
        return None  # the server defines an empty directory as workspace root
    elif not isinstance(raw, str) or not raw.strip():
        return None
    else:
        path = Path(raw)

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

    kind = "directory" if name == "list_directory" else "file"
    return (
        f"Error: {kind} '{raw}' does not exist in the workspace ({workspace}). "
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


def build_system_prompt() -> str:
    return SYSTEM_PROMPT + ("\n\n--- AGENTS.md ---\n" + repo_context.rules if repo_context.rules else "")


def _message_dict(message) -> dict:
    """Normalises an SDK message into the dict shape stored in history.

    The last branch covers duck-typed message objects: dropping their tool_calls
    would leave a role:"tool" message answering a call the history does not
    contain, which the provider rejects.
    """
    if isinstance(message, dict):
        return message
    if hasattr(message, "model_dump"):
        return message.model_dump(exclude_none=True)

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
                entry["extra_content"] = extra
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


def _retry_after_seconds(headers, fallback: float) -> float:
    """Uses the provider's own retry hint instead of guessing."""
    hints = []
    for key, raw in (headers or {}).items():
        key = key.lower()
        if key not in ("retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
            continue
        text = str(raw).strip()
        try:
            if text.endswith("ms"):
                seconds = float(text[:-2]) / 1000
            elif key == "retry-after" and "," in text:
                seconds = max(0, parsedate_to_datetime(text).timestamp() - time.time())
            else:
                seconds = _seconds_from_header(text)
                if not seconds and text != "0":
                    continue
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(seconds) and seconds >= 0:
            if key == "retry-after":
                return seconds
            hints.append(seconds)
    return max(hints, default=fallback)


def _log_usage(
    approx_input: int,
    token_usage: TokenUsage,
    headers,
    model_name: str | None = None,
) -> None:
    if not config.DEBUG_TOKENS:
        return

    # A large gap between the estimate and the reported prompt means the
    # tokenizer needs attention; the headers show how much room is left.
    headroom = ""
    if headers is not None:
        try:
            remaining = headers.get("x-ratelimit-remaining-tokens")
            reset = headers.get("x-ratelimit-reset-tokens")
        except AttributeError:
            remaining = reset = None
        if remaining is not None or reset is not None:
            headroom = f" remaining={remaining} reset={reset}"

    prefix = f"{model_name} " if model_name else ""
    print(
        f"[Tokens] {prefix}estimated_input={approx_input} "
        f"reported={token_usage.describe()}{headroom}"
    )


def _create_completion(client, **kwargs):
    """Returns (response, headers); headers provide usage diagnostics when available."""
    completions = client.chat.completions
    raw_client = getattr(completions, "with_raw_response", None)
    if raw_client is None:
        return completions.create(**kwargs), None
    raw = raw_client.create(**kwargs)
    return raw.parse(), getattr(raw, "headers", None)


class ToolFallbackError(RuntimeError):
    """The provider refused a plain-text no-tools fallback request."""


FALLBACK_ACTION_CHARS = 200
FALLBACK_RESULT_CHARS = 600
NO_TOOLS_GUARD = (
    "\n\n--- No tools available ---\n"
    "Tools are not available for this response. Use the tool results already "
    "gathered and respond directly in plain text. Do not call or describe a "
    "tool call."
)


def _clip_text(value, limit: int) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[:limit] + "…[truncated]"


def _flatten_messages(messages: list) -> list[dict]:
    """Turns assistant tool_calls/tool messages into plain text chat messages.

    Returns a fresh list; the underlying session history is never mutated.
    """
    flattened: list[dict] = []
    for raw in messages:
        message = raw if isinstance(raw, dict) else _message_dict(raw)
        role = message.get("role")
        calls = message.get("tool_calls")
        if calls:
            parts = []
            content = str(message.get("content") or "").strip()
            if content:
                parts.append(content)
            for call in calls:
                if isinstance(call, dict):
                    function = call.get("function") or {}
                    if not isinstance(function, dict):
                        function = _message_dict(function)
                    name = function.get("name", "tool")
                    arguments = function.get("arguments", "{}")
                else:
                    function = getattr(call, "function", None)
                    name = getattr(function, "name", "tool")
                    arguments = getattr(function, "arguments", "{}")
                parts.append(
                    f"[Tool call: {name}({_clip_text(arguments, FALLBACK_ACTION_CHARS)})]"
                )
            flattened.append(
                {"role": "assistant", "content": "\n".join(parts) or "[Tool call requested]"}
            )
            continue
        if role == "tool":
            call_id = message.get("tool_call_id", "")
            label = f"[Tool result {call_id}]: " if call_id else "[Tool result]: "
            flattened.append(
                {
                    "role": "user",
                    "content": label
                    + _clip_text(message.get("content"), FALLBACK_RESULT_CHARS),
                }
            )
            continue
        clean_role = role if role in ("system", "user", "assistant") else "user"
        flattened.append(
            {"role": clean_role, "content": message.get("content", "")}
        )
    return flattened


def _flatten_payload(payload: list) -> list[dict]:
    """Returns a no-tools payload copy with no tool_calls or tool roles."""
    flattened: list[dict] = []
    for raw in payload:
        message = raw if isinstance(raw, dict) else _message_dict(raw)
        if message.get("role") == "system":
            content = str(message.get("content") or "")
            if NO_TOOLS_GUARD.strip() not in content:
                content += NO_TOOLS_GUARD
            flattened.append({"role": "system", "content": content})
        else:
            flattened.extend(_flatten_messages([message]))
    return flattened


def _is_tool_use_failure(error_text: str) -> bool:
    markers = (
        "tool_use_failed",
        "tool choice is none",
        "model called a tool",
        "tool_calls",
        "tool calls are not allowed",
    )
    return any(marker in error_text for marker in markers)


def _prepare_payload(
    system_prompt,
    messages,
    tool_schemas,
    budget,
    allow_tools,
    model_id=None,
    provider=None,
    measured_tokens=None,
):
    """Returns (payload, approx_tokens, fits, use_tools).

    Dropping the tool block is the cheapest way to keep a conversation that has
    grown close to the limit: fewer tokens, and a model that has to answer in
    prose instead of calling another tool. The outbound no-tools copy flattens
    raw tool_calls/tool messages into plain text and adds a direct-answer
    guard, without mutating the session history.
    """
    limit = budget if isinstance(budget, int) else budget.max_input_tokens
    if allow_tools:
        if measured_tokens is None:
            payload, approx, fits = build_payload(system_prompt, messages, tool_schemas, budget,
                                                  model_id=model_id, provider=provider)
            if fits:
                return payload, approx, True, True
        elif limit is None or measured_tokens <= limit:
            payload = [{"role": "system", "content": system_prompt}, *messages]
            return payload, measured_tokens, True, True

    payload = _flatten_payload([{"role": "system", "content": system_prompt}, *messages])
    approx = tokenization.estimate_tokens(payload, model_id, provider)
    fits = limit is None or approx <= limit
    if allow_tools and fits:
        print("[Agent] Input does not fit with the tool block; sending without tools to force an answer.")
    return payload, approx, fits, False


def _request_completion(
    client,
    provider,
    model_name,
    system_prompt,
    messages,
    tool_schemas,
    budget: models.RequestBudget,
    allow_tools=True,
):
    """Calls the provider once, handling reactive provider errors.

    413 or a context-length error compacts history once and retries once. 429
    waits for the provider's retry hint. 5xx and transport errors use bounded
    backoff. The client is built with max_retries=0 so these decisions are made
    here, visibly, instead of inside the SDK.
    """
    model_key = f"{provider}:{model_name}"

    # Automatic compaction is a request-path decision: it must see the system
    # prompt, the tool schemas and the whole history before it can know whether
    # the next request is expensive.
    measured_tokens = None
    if config.AUTO_COMPACT and (budget.context_window or config.AUTO_COMPACT_THRESHOLD > 1):
        compaction = maybe_auto_compact(
            system_prompt,
            messages,
            tool_schemas,
            budget,
            model_id=model_name,
            provider=provider,
            allow_tools=allow_tools,
        )
        measured_tokens = compaction.after_tokens
        if compaction.changed:
            messages[:] = compaction.messages
            print(
                "[Session] Auto-compacted: "
                f"~{compaction.before_tokens} -> ~{compaction.after_tokens} tokens, "
                f"saved ~{compaction.reduction} ({compaction.percent_reduction:.0f}%), "
                f"target {compaction.target_tokens:.0f} "
                f"{'reached' if compaction.reached_target else 'not reached'}. "
                f"Reason: {compaction.reason}."
            )
        elif (
            compaction.eligible
            and compaction.before_tokens > compaction.threshold_tokens
        ):
            # Eligible and over threshold, yet nothing was worth changing: say why,
            # including the protected floor, instead of silently retrying every turn.
            print(
                f"[Session] Auto-compaction left the request at ~{compaction.after_tokens} "
                f"tokens (floor ~{compaction.floor_tokens}): {compaction.reason}."
            )

    payload, approx, fits, use_tools = _prepare_payload(
        system_prompt,
        messages,
        tool_schemas,
        budget,
        allow_tools,
        model_id=model_name,
        provider=provider,
        measured_tokens=measured_tokens,
    )
    if not fits:
        raise BudgetExceeded(
            f"the complete request needs ~{approx} input tokens but the budget is "
            f"{budget.max_input_tokens} (context "
            f"{budget.context_window or 'unknown'}, max output "
            f"{budget.max_output_tokens}); auto-compaction could not reduce it "
            "enough. Use /clear or choose a model with a larger context window."
        )

    transient_retries = rate_retries = 0
    shrunk = False
    fallback_retried = False
    while True:
        kwargs = {"model": model_name, "messages": payload}
        if budget.max_output_tokens is not None:
            kwargs["max_tokens"] = budget.max_output_tokens
        if use_tools:
            kwargs["tools"] = tool_schemas
            kwargs["tool_choice"] = "auto"
        # When tools are omitted, tool_choice is omitted too: some strict
        # OpenAI-compatible backends reject tool_choice="none" beside an old
        # tool transcript or with a model that still emits tool syntax.

        try:
            context_view.capture(kwargs)
            response, headers = _create_completion(client, **kwargs)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            headers = getattr(getattr(exc, "response", None), "headers", None) or {}
            error_text = providers.redact_error(exc).lower()

            overflow = status == 413 or (status in (400, 422) and any(
                marker in error_text for marker in ("context_length_exceeded", "maximum context length",
                                                    "exceeds the context window", "context length limit", "context length exceeded",
                                                    "maximum number of tokens allowed", "input token count exceeds")
            ))
            if overflow and shrunk:
                raise RuntimeError(f"Context overflow after one compaction retry: {providers.redact_error(exc)}") from exc
            if overflow:
                shrunk = True
                messages[:] = compact_history(
                    system_prompt, messages, tool_schemas, budget, model_id=model_name,
                    provider=provider, allow_tools=use_tools, target_tokens=1, keep_tokens=0,
                ).messages
                payload, approx, fits, use_tools = _prepare_payload(
                    system_prompt,
                    messages,
                    tool_schemas,
                    budget,
                    allow_tools and use_tools,
                    model_id=model_name,
                    provider=provider,
                )
                if not fits:
                    raise BudgetExceeded(
                        f"the provider rejected the request as too large and "
                        f"compaction still leaves ~{approx} input tokens "
                        f"(budget {budget.max_input_tokens})."
                    ) from exc
                print(
                    f"[Agent] HTTP {status} context overflow; retry 1/1 now with ~{approx} input tokens."
                )
                continue

            if status == 400 and _is_tool_use_failure(error_text):
                if use_tools and not fallback_retried:
                    fallback_retried = True
                    use_tools = False
                    payload = _flatten_payload(payload)
                    print(
                        "[Agent] HTTP 400; retry 1/1 now "
                        "as a plain-text request without tools."
                    )
                    continue
                raise ToolFallbackError(
                    "provider rejected the plain-text fallback (400): "
                    f"{providers.redact_error(exc)}"
                ) from exc

            if status == 429:
                maximum = 2
                if rate_retries >= maximum:
                    raise RuntimeError(f"Provider 429 kept failing after {maximum} retries.") from exc
                wait = _retry_after_seconds(headers, 2 ** (rate_retries + 1))
                rate_retries += 1
                print(f"[Agent] HTTP 429; retry {rate_retries}/{maximum} in {wait:.2f}s.")
                time.sleep(wait)
                continue

            transport_error = isinstance(exc, (APIConnectionError, ConnectionError, TimeoutError))
            if status in (500, 502, 503, 504) or (status is None and transport_error):
                label = f"HTTP {status}" if status else type(exc).__name__
                maximum = min(4, LLM_MAX_RETRIES)
                if transient_retries >= maximum:
                    raise RuntimeError(f"{label} kept failing after {maximum} retries.") from exc
                wait = min(20, 2 ** min(transient_retries, 5) + random.uniform(0, 0.5))
                wait = _retry_after_seconds(headers, wait)
                transient_retries += 1
                print(f"[Agent] {label}; retry {transient_retries}/{maximum} in {wait:.2f}s.")
                time.sleep(wait)
                continue

            raise
        else:
            token_usage = TokenUsage.from_response(response)
            context_view.reported = token_usage
            _log_usage(approx, token_usage, headers, model_key)
            # Learn this model's real chars/token ratio from the provider's own
            # count, so a fallback estimate stops undercounting later requests.
            if token_usage.input:
                tokenization.record_calibration(
                    model_name,
                    provider,
                    tokenization.request_characters(
                        payload, tool_schemas if use_tools else None
                    ),
                    token_usage.input,
                )
            usage.record(
                model_name,
                token_usage,
                provider=provider,
                estimated_tokens=approx,
            )
            return response


def _truncation_notice() -> str:
    """Marks an answer the provider cut off, instead of passing it off as complete."""
    return (
        "\n\n[Answer truncated at the model's output limit. "
        "Ask for the rest, or raise that limit for one turn.]"
    )


def run_agent(user_prompt: str, messages: list, provider: str | None = None) -> str:
    """
    Takes a user prompt and the conversation message history, then executes
    the agentic loop (calling tools iteratively) until the model provides a final text response.

    Raises AgentError when the turn could not finish (provider failure, context
    overflow, truncated tool call). Returning that text as if it were an answer
    made a failed turn look successful, and saved it as history.
    """
    provider = providers.normalize(provider or config.LLM_PROVIDER)
    client, model_name = get_llm_client(provider)
    tool_schemas, dispatch_tool = get_tooling()

    # Context metadata comes from the models.dev catalog; explicit env
    # overrides win. Rate limits stay reactive with the provider.
    budget = models.request_budget(model_name, provider)

    # Append the new user message to the history
    messages.append({"role": "user", "content": user_prompt})

    # Keep the root rules fixed across the turn.
    system_prompt = build_system_prompt()

    # The server's default REPL session persists across turns; reset it so code
    # state from an earlier turn cannot leak into this one.
    try:
        dispatch_tool("clear_session", {})
    except Exception:
        pass  # older servers may not expose it

    max_iterations = config.MAX_ITERATIONS
    # MAX_ITERATIONS bounds model calls, not tool executions: a single response can
    # ask for many calls, so executions have their own ceiling per turn.
    max_tool_calls = max(1, config.MAX_TOOL_CALLS_PER_TURN)
    executed_tool_calls = 0
    # Only used when DEDUPE_TOOL_CALLS is enabled: identical arguments do not
    # guarantee identical results, so repeats execute by default.
    seen: dict[tuple[str, str], str] = {}

    # Agentic loop. The last iteration gets no tools, so the model has to write
    # its summary from what it already has instead of opening new work.
    for current_iteration in range(1, max_iterations + 1):
        final_iteration = current_iteration == max_iterations
        iteration_prompt = system_prompt + (FINAL_ITERATION_NOTE if final_iteration else "")

        try:
            response = _request_completion(
                client,
                provider,
                model_name,
                iteration_prompt,
                messages,
                tool_schemas,
                budget,
                allow_tools=not final_iteration,
            )
        except BudgetExceeded as exc:
            message = (
                f"I stopped before sending the request: {exc}. "
                "Everything done so far is saved in the workspace; ask for a smaller step."
            )
            print(f"[Agent Warning] {message}")
            messages.append({"role": "assistant", "content": message})
            raise AgentError(message) from exc
        except ToolFallbackError as exc:
            # Flatten the stored transcript once so a strict backend does not
            # lock every later user turn into the same failing no-tools branch.
            messages[:] = _flatten_messages(messages)
            message = (
                f"I stopped because the provider rejected the plain-text fallback: {exc}. "
                "I flattened the old tool transcript so the next message can continue; "
                "ask me to continue or use /clear."
            )
            print(f"[Agent Warning] {message}")
            messages.append({"role": "assistant", "content": message})
            raise AgentError(message) from exc
        except Exception as exc:
            raise AgentError(
                f"Error communicating with LLM provider: {providers.redact_error(exc)}"
            ) from exc

        choice = response.choices[0]
        response_message = choice.message
        content = response_message.content or ""
        finish_reason = getattr(choice, "finish_reason", None)

        # Check native tool_calls first; on the final iteration tools were not
        # offered, so anything tool-shaped in the text is not executed.
        detected_tool_calls = [] if final_iteration else (response_message.tool_calls or [])

        # A call the provider cut off mid-arguments cannot be run: half a
        # write_file body would replace a good file with a broken one.
        if finish_reason == "length" and detected_tool_calls:
            message = (
                "I reached the model's output limit while "
                "composing a tool call, so I did not run it. Ask me to retry that "
                "step in smaller pieces."
            )
            print(f"[Agent Warning] {message}")
            messages.append({"role": "assistant", "content": message})
            raise AgentError(message)

        # Fallback for models that write the tool call as text instead of using
        # the native field. The result is replayed as real assistant.tool_calls
        # entries: a role:"tool" message without one is rejected with a 400,
        # which is why the old fabricated id stopped the loop on the next
        # iteration.
        fallback_assistant = None
        if not detected_tool_calls and not final_iteration:
            bare_json = _parse_text_tool_call(content)
            minimax_calls = (
                None if bare_json is not None else _parse_minimax_tool_calls(content)
            )

            if bare_json is not None:
                func_name, arguments_json = bare_json
                call_id = f"call_{uuid.uuid4().hex[:12]}"
                print(f"[Agent Info] Captured text-based tool call -> '{func_name}'")

                detected_tool_calls = [
                    types.SimpleNamespace(
                        id=call_id,
                        function=types.SimpleNamespace(
                            name=func_name, arguments=arguments_json
                        ),
                    )
                ]
                # No content: the JSON is already in tool_calls and would otherwise
                # be resent (and paid for) on every later iteration.
                fallback_assistant = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": func_name, "arguments": arguments_json},
                        }
                    ],
                }
            elif minimax_calls is not None:
                if not minimax_calls:
                    # Serialization was present but no complete call could be
                    # read: half an invoke must not run, and the raw protocol
                    # text must not be shown to the user as an answer. The raw
                    # message stays in the history so a retry has the context.
                    message = (
                        "I wrote a tool call as text, but it was malformed or cut "
                        "off, so nothing was executed. Ask me to retry that step."
                    )
                    print(f"[Agent Warning] {message}")
                    messages.append(_message_dict(response_message))
                    raise AgentError(message)

                call_ids = [f"call_{uuid.uuid4().hex[:12]}" for _ in minimax_calls]
                names = ", ".join(f"'{name}'" for name, _ in minimax_calls)
                print(f"[Agent Info] Captured text-based tool call(s) -> {names}")
                detected_tool_calls = [
                    types.SimpleNamespace(
                        id=call_id,
                        function=types.SimpleNamespace(name=name, arguments=arguments),
                    )
                    for call_id, (name, arguments) in zip(call_ids, minimax_calls)
                ]
                fallback_assistant = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        }
                        for call_id, (name, arguments) in zip(call_ids, minimax_calls)
                    ],
                }

        # Execute tools if detected (native or fallback)
        if detected_tool_calls:
            # Append the assistant's response to history so the model remembers its
            # action (as a dict: pydantic objects do not serialise for accounting).
            messages.append(fallback_assistant or _message_dict(response_message))

            for tool_call in detected_tool_calls:
                function_name = tool_call.function.name
                raw_arguments = tool_call.function.arguments

                print(f"\n[Agent Action] Executing tool -> '{function_name}'")

                try:
                    arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else (raw_arguments or {})
                except json.JSONDecodeError as jde:
                    error_feedback = f"Error: Failed to parse tool arguments as valid JSON: {str(jde)}."
                    print(f"[Agent Warning] {error_feedback}")
                    messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": error_feedback})
                    continue

                key = (function_name, json.dumps(arguments, sort_keys=True, default=str))
                if executed_tool_calls >= max_tool_calls:
                    tool_result = (
                        f"Error: this turn reached its limit of {max_tool_calls} tool "
                        f"executions, so '{function_name}' was not run. Summarise what "
                        "is done and continue in the next turn."
                    )
                    print(
                        f"[Agent Warning] Per-turn tool-call limit reached "
                        f"({max_tool_calls}); '{function_name}' was not executed."
                    )
                elif config.DEDUPE_TOOL_CALLS and key in seen:
                    earlier = seen[key]
                    head = (
                        earlier
                        if len(earlier) <= DUPLICATE_HEAD_CHARS
                        else earlier[:DUPLICATE_HEAD_CHARS] + "…"
                    )
                    tool_result = (
                        f"[Not executed again: '{function_name}' already ran with these exact "
                        f"arguments this turn. Earlier result:]\n{head}"
                    )
                    print(f"[Agent Info] Skipped duplicate '{function_name}' call.")
                else:
                    # Execute through the MCP bridge
                    try:
                        tool_result = dispatch_tool(function_name, arguments)
                    except KeyError:
                        tool_result = f"Error: Tool '{function_name}' does not exist in the environment."
                    except Exception as tool_exc:
                        tool_result = f"Error executing tool '{function_name}': {str(tool_exc)}"
                    executed_tool_calls += 1
                    seen[key] = str(tool_result)

                preview = str(tool_result)[:150].replace('\n', ' ')
                print(f"[Agent Result] Output -> {preview}...")

                # Feed the tool execution result back into the loop
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(tool_result)
                })
        else:
            # No tool calls required; model returned a final text answer to the user
            if not content.strip():
                content = (
                    "I hit the iteration limit for this turn without a final answer. "
                    "The work so far is in the workspace; ask me to continue."
                )
                messages.append({"role": "assistant", "content": content})
                return content

            messages.append({"role": "assistant", "content": content})
            if finish_reason == "length":
                print(
                    "[Agent Warning] Answer hit the provider's "
                    "output limit; it is truncated."
                )
                return content + _truncation_notice()
            return content
