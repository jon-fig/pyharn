import json
import math
import os
import sys
from pathlib import Path
from dotenv import dotenv_values
from src.paths import resolve_paths

_CONFIG_ERRORS: list[str] = []


def _number(name: str, default, kind):
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = kind(raw)
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("must be finite")
        return value
    except (TypeError, ValueError):
        _CONFIG_ERRORS.append(f"{name} must be a valid {kind.__name__}; using {default} temporarily")
        return default


def _json_list(name: str, default: list):
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = json.loads(raw)
    except ValueError:
        _CONFIG_ERRORS.append(f"{name} must contain a JSON array")
        return default
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        _CONFIG_ERRORS.append(f"{name} must contain a JSON array of strings")
        return default
    return value


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value == "auto":
        return default
    if value in ("1", "true", "yes", "on", "enabled"):
        return True
    if value in ("0", "false", "no", "off", "disabled"):
        return False
    _CONFIG_ERRORS.append(
        f"{name} must be a boolean (true/false, yes/no, on/off, or 1/0)"
    )
    return default


def _choice(name: str, default: str, choices: tuple[str, ...], aliases: tuple[str, ...] = ()) -> str:
    raw = None
    for candidate in (name, *aliases):
        value = os.getenv(candidate)
        if value is not None and value.strip():
            raw = value
            break
    if raw is None:
        return default
    value = raw.strip().lower()
    if name == "THINKING_REQUEST" and value in ("on", "enabled", "yes", "true", "1"):
        value = "auto"
    elif name == "THINKING_REQUEST" and value in ("off", "disabled", "no", "false", "0"):
        value = "off"
    if value not in choices:
        _CONFIG_ERRORS.append(f"{name} must be one of: {', '.join(choices)}; using {default} temporarily")
        return default
    return value


def _approval_mode(name: str, default: str = "ask", aliases: tuple[str, ...] = ()) -> str:
    raw = None
    for candidate in (name, *aliases):
        value = os.getenv(candidate)
        if value is not None and value.strip():
            raw = value
            break
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in ("allow", "allowed", "yes", "on", "1", "true", "always"):
        mode = "allow"
    elif value in ("deny", "denied", "no", "off", "0", "false", "never"):
        mode = "deny"
    elif value in ("ask", "prompt", ""):
        mode = "ask"
    else:
        _CONFIG_ERRORS.append(f"{name} must be one of ask, allow, deny; using {default} temporarily")
        return default
    return mode


def validate_config() -> None:
    """Raise a concise startup error for malformed or unsafe scalar settings."""
    errors = list(_CONFIG_ERRORS)
    for name, value, minimum in (
        ("MCP_CALL_TIMEOUT", MCP_CALL_TIMEOUT, 0.1),
        ("MCP_STARTUP_TIMEOUT", MCP_STARTUP_TIMEOUT, 0.1),
        ("LLM_TIMEOUT", LLM_TIMEOUT, 0.1),
        ("MODEL_DISCOVERY_TIMEOUT", MODEL_DISCOVERY_TIMEOUT, 0.1),
        ("MODELS_DEV_TIMEOUT", MODELS_DEV_TIMEOUT, 0.1),
        ("RUN_COMMAND_TIMEOUT", RUN_COMMAND_TIMEOUT, 0.1),
        ("RUN_COMMAND_MAX_TIMEOUT", RUN_COMMAND_MAX_TIMEOUT, 0.1),
        ("MAX_ITERATIONS", MAX_ITERATIONS, 1),
        ("MAX_TOOL_CALLS_PER_TURN", MAX_TOOL_CALLS_PER_TURN, 1),
        ("MAX_OUTPUT_TOKENS", MAX_OUTPUT_TOKENS, 1),
        ("LLM_MAX_RETRIES", LLM_MAX_RETRIES, 0),
        ("TOOL_OUTPUT_MAX_CHARS", TOOL_OUTPUT_MAX_CHARS, 1),
        ("MEMORY_MAX_CHARS", MEMORY_MAX_CHARS, 1),
    ):
        if value is not None and value < minimum:
            errors.append(f"{name} must be at least {minimum}")
    for name, value in (("AUTO_COMPACT_THRESHOLD", AUTO_COMPACT_THRESHOLD), ("AUTO_COMPACT_TARGET", AUTO_COMPACT_TARGET)):
        if not math.isfinite(value) or value < 0:
            errors.append(f"{name} must be a finite, non-negative number")
    if RUN_COMMAND_TIMEOUT > RUN_COMMAND_MAX_TIMEOUT:
        errors.append("RUN_COMMAND_TIMEOUT must not exceed RUN_COMMAND_MAX_TIMEOUT")
    if errors:
        raise ValueError("Invalid configuration:\n- " + "\n- ".join(errors))

# Project root directories
ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT_DIR / ".env"


def _models_dev_cache_path() -> Path:
    """Workspace-independent location for the shared models.dev catalog cache."""
    override = os.getenv("PYHARN_MODELS_DEV_CACHE") or os.getenv("MODELS_DEV_CACHE_FILE")
    if override and override.strip():
        return Path(override.strip()).expanduser()
    xdg = os.getenv("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg and xdg.strip() else Path.home() / ".local" / "share"
    return base / "pyharn" / "models-dev-cache.json"


def _load_env(path: Path) -> None:
    """Loads the project's .env with predictable precedence.

    python-dotenv's default search starts at the CWD and never overrides an
    existing variable, so a shell-level LLM_PROVIDER silently masked the file and
    every os.getenv fell back to defaults. Here a non-blank value in .env wins; a
    blank assignment (AI_API_KEY=) means "not configured here" and leaves the
    shell value in place.
    """
    if not path.exists():
        return
    for key, value in dotenv_values(path).items():
        if value:
            os.environ[key] = value


_load_env(ENV_FILE)
MODELS_DEV_URL = os.getenv("MODELS_DEV_URL", "https://models.dev/api.json").strip() or "https://models.dev/api.json"
MODELS_DEV_CACHE_FILE = _models_dev_cache_path()
MODELS_DEV_TIMEOUT = _number("MODELS_DEV_TIMEOUT", 8.0, float)


def _set_paths(paths):
    global WORKSPACE_DIR, STATE_DIR, MEMORY_FILE, SESSION_FILE
    global MEMORY_BACKUP, USAGE_FILE, MODEL_STATE_FILE, CALIBRATION_FILE
    WORKSPACE_DIR, STATE_DIR = paths.workspace, paths.state
    MEMORY_FILE = STATE_DIR / "memory.md"
    SESSION_FILE = STATE_DIR / "session.json"
    MEMORY_BACKUP = STATE_DIR / "memory.bak"
    USAGE_FILE = STATE_DIR / "usage.json"
    MODEL_STATE_FILE = STATE_DIR / "models.json"
    CALIBRATION_FILE = STATE_DIR / "tokenizer.json"


# Provisional read-only defaults for library consumers. Validate only at startup:
# a CLI workspace may differ from cwd, including its relationship to state.
_set_paths(resolve_paths(source_root=ROOT_DIR, validate=False))


def initialize_runtime(workspace=None, *, state_dir=None):
    """Resolve startup paths and lazily create only the dev workspace fallback.

    State files/directories are created by their writers, never by importing config.
    Call once before using models, sessions, memory, or starting the MCP bridge.
    """
    global MCP_SERVER_ARGS
    paths = resolve_paths(workspace, source_root=ROOT_DIR, state_dir=state_dir)
    if paths.create_workspace:
        paths.workspace.mkdir(exist_ok=True)
    _set_paths(paths)
    MCP_SERVER_ARGS = _CUSTOM_MCP_SERVER_ARGS or [
        "--dir", str(WORKSPACE_DIR), "--python-path", MCP_PYTHON,
    ]
    return paths

# LLM Configurations
# LLM_PROVIDER is any OpenAI-compatible provider name: a built-in preset
# (groq, nvidia, gemini, openai, openrouter, together, deepseek, mistral,
# cerebras, fireworks, perplexity, ollama) or an arbitrary name configured with
# NAME_BASE_URL / NAME_API_KEY / NAME_MODEL. See src/providers.py.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:coder")
# One key/URL/model block for whichever remote provider is active. A provider's
# own prefixed variables (NVIDIA_API_KEY, GROQ_BASE_URL, ...) take precedence.
AI_API_KEY = os.getenv("AI_API_KEY") or os.getenv("OPENAI_API_KEY")
AI_BASE_URL = os.getenv("AI_BASE_URL") or os.getenv("LLM_BASE_URL") or ""
# Model id for the active provider, using that provider's own naming. When this
# is empty the provider preset supplies a default.
AI_MODEL = os.getenv("AI_MODEL") or ""

# ----------------------------------------------------------------- Tool backend
# Every file/execution tool is served by an MCP server over stdio. The two
# in-process tools are save_memory (harness state) and python_environment_info.
#
# One virtual environment serves the whole agent. The server is a console script
# installed next to the interpreter that runs the harness, so the harness
# interpreter, the server executable, the interpreter used by run_python_code /
# run_python_file, the uv package-install target and the package query all name the same
# environment (`.venv` by default). That is what keeps `import pandas` from
# succeeding in one tool and failing in another.
#
# It must be launched through its console script: the package has no __main__, so
# `python -m mcp_python_interpreter` is not supported upstream.
SERVER_SCRIPT_NAME = "mcp-python-interpreter"
# The interpreter the tools execute code with, and the one uv installs into.
MCP_PYTHON = sys.executable
# Virtualenv layout: Scripts\ on Windows, bin/ everywhere else.
BIN_DIR_NAME = "Scripts" if os.name == "nt" else "bin"


def environment_bin_dir(prefix: str | os.PathLike[str]) -> Path:
    """The script directory of a virtual environment on this platform."""
    return Path(prefix) / BIN_DIR_NAME


def project_python() -> Path:
    """The interpreter of the project's documented ``.venv`` on this platform."""
    name = "python.exe" if os.name == "nt" else "python"
    return environment_bin_dir(ROOT_DIR / ".venv") / name


def interpreter_problem() -> str | None:
    """Explains why this interpreter cannot serve the harness, or returns None.

    The harness and the MCP server must share one virtual environment. A system
    interpreter would load the client from one site-packages while the server and
    the code tools used another, which is the mismatch the unified setup exists to
    prevent, so it is refused instead of silently repaired from ``PATH`` or from a
    different checkout's ``.venv``.
    """
    if sys.prefix != sys.base_prefix:
        return None
    return (
        "the harness is not running inside a virtual environment "
        f"(interpreter: {sys.executable}, prefix: {sys.prefix}). "
        "Start it with the uv-managed project environment (run `uv sync --locked`): "
        f"\"{project_python()}\" -m src.main"
    )


def require_supported_interpreter() -> None:
    """Raises a clear error when the harness was started from a global Python."""
    problem = interpreter_problem()
    if problem:
        raise RuntimeError(problem)


def mcp_server_candidates() -> list[Path]:
    """The console-script path inside the active environment.

    Only ``sys.prefix`` is considered. Falling back to the project's ``.venv``
    used to launch a server from one environment while ``--python-path`` named
    another interpreter; if the active environment lacks the server, the bridge
    now says how to install it instead of starting a mismatched one.

    A bare command name is deliberately never used: resolving through PATH would
    launch a globally installed server whose site-packages differ from the ones
    run_python_code imports from.
    """
    name = f"{SERVER_SCRIPT_NAME}.exe" if os.name == "nt" else SERVER_SCRIPT_NAME
    return [environment_bin_dir(sys.prefix) / name]


def resolve_mcp_server_command() -> str:
    """The server executable inside an existing environment, or "" if none."""
    for candidate in mcp_server_candidates():
        if candidate.is_file():
            return str(candidate)
    return ""


MCP_SERVER_COMMAND = os.getenv("MCP_SERVER_COMMAND") or resolve_mcp_server_command()
_CUSTOM_MCP_SERVER_ARGS = _json_list("MCP_SERVER_ARGS", [])
MCP_SERVER_ARGS = _CUSTOM_MCP_SERVER_ARGS or [
    "--dir", str(WORKSPACE_DIR),
    "--python-path", MCP_PYTHON,
]
MCP_CALL_TIMEOUT = _number("MCP_CALL_TIMEOUT", 300.0, float)
MCP_STARTUP_TIMEOUT = _number("MCP_STARTUP_TIMEOUT", 60.0, float)
# Optional OS sandbox: this launcher and its arguments are prepended to the MCP
# server command, so bwrap/firejail/nsjail/container-exec can confine the tools.
MCP_SANDBOX_COMMAND = os.getenv("MCP_SANDBOX_COMMAND", "").strip()
MCP_SANDBOX_ARGS = _json_list("MCP_SANDBOX_ARGS", [])
# Package installation mutates the environment, so the harness itself asks before
# it runs: "ask" prompts on the terminal that started the agent, "deny" refuses
# every request. The model cannot approve its own install by writing about it.
MCP_INSTALL_APPROVAL = os.getenv("MCP_INSTALL_APPROVAL", "ask").strip().lower() or "ask"
# Unified permission modes for mutating or external actions (ask | allow | deny).
# MCP_INSTALL_APPROVAL remains supported as the legacy alias for package_install.
APPROVAL_FILE_WRITE = _approval_mode("APPROVAL_FILE_WRITE", aliases=("PYHARN_APPROVAL_FILE_WRITE",))
APPROVAL_SHELL = _approval_mode("APPROVAL_SHELL", aliases=("PYHARN_APPROVAL_SHELL",))
APPROVAL_PACKAGE_INSTALL = _approval_mode(
    "APPROVAL_PACKAGE_INSTALL",
    aliases=("PYHARN_APPROVAL_PACKAGE_INSTALL",),
)
if not os.getenv("APPROVAL_PACKAGE_INSTALL") and os.getenv("MCP_INSTALL_APPROVAL"):
    APPROVAL_PACKAGE_INSTALL = _approval_mode("MCP_INSTALL_APPROVAL")
APPROVAL_NETWORK = _approval_mode("APPROVAL_NETWORK", aliases=("PYHARN_APPROVAL_NETWORK",))
APPROVAL_EXTERNAL_MCP = _approval_mode("APPROVAL_EXTERNAL_MCP", aliases=("PYHARN_APPROVAL_EXTERNAL_MCP",))

# Sandbox and bounded command execution.
EXEC_SANDBOX_MODE = _choice(
    "EXEC_SANDBOX_MODE", "trusted", ("trusted", "restricted"), aliases=("PYHARN_EXEC_SANDBOX_MODE",)
)
EXEC_SANDBOX_NET = _env_flag("EXEC_SANDBOX_NET", False)
RUN_COMMAND_TIMEOUT = _number("RUN_COMMAND_TIMEOUT", 60.0, float)
RUN_COMMAND_MAX_TIMEOUT = _number("RUN_COMMAND_MAX_TIMEOUT", 300.0, float)

# NOTE: every value in this module is read once, when the harness starts. Editing
# .env while the agent is running has no effect until it is restarted (the REPL's
# /provider and /model commands change the connection, not these limits).

# ------------------------------------------------------- Token budget / LLM
MAX_ITERATIONS = _number("MAX_ITERATIONS", 25, int)
# MAX_ITERATIONS bounds model calls; one response can request many tool calls, so
# executions get their own per-turn ceiling.
MAX_TOOL_CALLS_PER_TURN = _number("MAX_TOOL_CALLS_PER_TURN", 40, int)
# Identical arguments do not guarantee identical results (a clock, a random seed,
# a file another call just wrote), so repeats execute by default. Set to 1 only
# for providers that loop on the same call.
DEDUPE_TOOL_CALLS = os.getenv("DEDUPE_TOOL_CALLS", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
# Only explicit generation limits are sent to the provider.
MAX_OUTPUT_TOKENS = _number("MAX_OUTPUT_TOKENS", None, int)
LLM_TIMEOUT = _number("LLM_TIMEOUT", 60.0, float)
LLM_MAX_RETRIES = _number("LLM_MAX_RETRIES", 4, int)
# Streaming is the default; 0 uses the single-response path.
LLM_STREAM = _env_flag("LLM_STREAM", True)
# Show provider reasoning live when the provider returns it; 0 hides it.
SHOW_THINKING = _env_flag("SHOW_THINKING", True)
# off keeps requests strictly OpenAI-compatible. auto opts in only for known
# providers and retries once without the field when a server rejects it.
THINKING_REQUEST = _choice("THINKING_REQUEST", "off", ("off", "auto"))
# GET /models is a control-plane call, not a completion: a slow or blocked
# discovery endpoint should not hold up the REPL for the completion timeout.
MODEL_DISCOVERY_TIMEOUT = _number("MODEL_DISCOVERY_TIMEOUT", 20.0, float)

# Enforced before a request is built: one tool result and the on-demand memory cap. TOOL_OUTPUT_MAX_CHARS is a
# *character* cap applied where tool output enters history; it is not a token
# limit and does not have to equal MAX_OUTPUT_TOKENS.
TOOL_OUTPUT_MAX_CHARS = _number("TOOL_OUTPUT_MAX_CHARS", 32000, int)
MEMORY_MAX_CHARS = _number("MEMORY_MAX_CHARS", 1200, int)


AUTO_COMPACT = _env_flag("AUTO_COMPACT", True)
if os.getenv("AUTO_COMPACT_THRESHOLD"):
    AUTO_COMPACT_THRESHOLD = _number("AUTO_COMPACT_THRESHOLD", 0.85, float)
else:
    AUTO_COMPACT_THRESHOLD = _number("AUTOCOMPACT_TOKEN_FRACTION", 0.85, float)
AUTO_COMPACT_TARGET = _number("AUTO_COMPACT_TARGET", 0.65, float)
# The chars/4 fallback self-calibrates from provider-reported prompt tokens so a
# model with an exotic tokenizer does not silently undercount the request. The
# learned ratios live in .agent/tokenizer.json; set this to 0 to keep it fixed.
TOKENIZER_CALIBRATION = _env_flag("TOKENIZER_CALIBRATION", True)
DEBUG_TOKENS = os.getenv("DEBUG_TOKENS", "0") == "1"
