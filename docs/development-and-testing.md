# pyharn development and testing

The console entrypoint is `pyharn = src.main:main`. An editable tool install
(`uv tool install -e .`) can use the existing `src` package without renaming it.
Use `pyharn -C /path/to/repo` to select a workspace.

For tests or scratch runs, set `PYHARN_STATE_DIR` to a temporary directory outside
the workspace. Harness state otherwise lives in the XDG per-workspace data
directory, not the checkout's `.agent/`. Existing state is not auto-migrated.

## Setting up

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and
Python 3.12 or later. One uv-managed virtual environment serves the harness, MCP
server executable, Python tools and approved package installs. `uv.lock` pins
the complete resolved graph; `pyproject.toml` pins the direct dependencies.

```bash
uv sync --locked
# Optional pandas and NumPy for data-analysis tasks:
uv sync --locked --extra data

cp .env.example .env        # POSIX; then configure provider and credentials
```

On Windows PowerShell, use `Copy-Item .env.example .env` for the copy step.
`uv sync` creates and synchronizes `.venv`; use `--locked` to fail if the lock
file needs an update. Syncing an existing `.venv` may remove packages that are
not in the project lock. The `data` extra is optional because core modules do
not import pandas or NumPy.

The compatible MCP pair is intentionally pinned: `mcp==1.30.0` and
`mcp-python-interpreter==1.2.3`. The interpreter server imports
`mcp.server.fastmcp`, which the MCP SDK 2.x line removed. Keep both in one
environment and rerun the suite before changing either pin. `pip==26.3` is
also a direct runtime pin because the upstream server's package-listing tool
calls `python -m pip list`; uv-created environments otherwise need not include
pip.

## Starting the harness

Always start it with the venv's interpreter, as a module:

```bash
.venv/Scripts/python.exe -m src.main          # Windows PowerShell
.venv/bin/python -m src.main                  # POSIX
```

Or use the single-command launcher (TUI by default, Python REPL with `--cli`):

```bash
./bin/pyharn --help
./bin/pyharn --workspace /path/to/repo
./bin/pyharn --cli
ln -s "$PWD/bin/pyharn" ~/.local/bin/pyharn
```

For a client that speaks the JSON-lines protocol instead of the console REPL:

```bash
.venv/bin/python -m src.main --protocol jsonl --workspace /path/to/repo
```

The protocol reserves stdout for versioned JSON objects and sends incidental
diagnostics to stderr. A client sends one object per line (`submit`, `command`,
`approval_response`, `cancel`, or `shutdown`). The Python server reuses
`src/runtime.py` for turns, queued prompts, approval handshakes and session
persistence.

The Rust `tui/` client requires Rust and Cargo 1.88 or newer. Build or run it
from the repository root (arguments after `--` are forwarded to Python):

```bash
cargo build --manifest-path tui/Cargo.toml
cargo build --release --locked --manifest-path tui/Cargo.toml
cargo run --manifest-path tui/Cargo.toml -- --workspace .
```

The launcher prefers `tui/target/release/pyharn-tui` when present. When the
workspace has saved chats, the TUI shows a slim recent-session tab strip below
the header: click a pill to replay that chat, `×` to delete it, or `+` to start
a new chat.

Its Rust unit suite includes a local Python JSONL smoke test; that test skips
when the repository `.venv/bin/python` is absent. The launcher smoke check is
`./bin/pyharn --help`; `--cli` uses `.venv/bin/python -m src.main` and forwards
remaining flags. In the TUI, left-drag selects without copying; `Ctrl+C` copies
the selection without losing the draft, or use `y` with an empty composer.
Plain left-click toggles `▸ Thought`; `Esc`/right-click clears the selection.
`Ctrl+V`/`Alt+V` probes clipboard MIME types on a worker and attaches images or
pastes text. Linux requires `wl-clipboard` (`sudo pacman -S wl-clipboard` on Arch)
or `xclip`; each subprocess times out after 1.5 seconds. Bracketed paste preserves
newlines, and the composer wraps/grows to six lines with cursor-follow scrolling.
Bracketed paste of local image paths attaches chips
(`/detach [n|all]`, `Backspace` on an empty composer, or `Alt+Backspace`).
Images are capped at 4 per message and 10 MiB each.

`/clear` only clears the display and keeps chat context; `/delete` removes the
active saved chat and starts a fresh one; `/new` saves the old chat before
starting fresh. `/delete` and `/new` cannot run during an active turn.
`/rename TITLE` persists a sanitized custom title and refreshes the active tab;
an empty chat retains it until the first save. It is also busy-guarded.
Bare `/rename` reports the current title and usage.

- `python src/main.py` does not work (absolute `src.*` imports); use
  `-m src.main`.
- A global interpreter is refused with an install/start command instead of
  silently mixing the client and tool environments. This is enforced by
  `config.require_supported_interpreter()`.
- The MCP server executable is resolved from the running interpreter's
  environment (`sys.prefix`), never from `PATH` or another checkout's `.venv`.

## Running the tests

The suite uses the standard library's `unittest` (no extra dependency):

```bash
uv run --locked python -m unittest discover -s tests -v
```

The equivalent direct interpreter commands are
`.venv/bin/python -m unittest discover -s tests -v` (POSIX) and
`.venv\Scripts\python.exe -m unittest discover -s tests -v` (Windows).
Run one test module with
`uv run --locked python -m unittest discover -s tests -p 'test_budgets.py' -v`.

## Module split

`src/agent.py` is the slim turn orchestrator (static prompt, dispatch, gates,
iteration loop and public API re-exports). Tool-call parsing and argument/message
normalization live in `src/tool_parsing.py`; payload preparation, no-tools
flattening, retry policy, streaming assembly and usage recording live in
`src/provider_calls.py`. Existing `agent.*` imports keep working through thin
re-exports. Approval lives in `src/approval.py` (no `readline`), commands in
`src/command_runner.py`, optional isolation in `src/sandbox.py`, and undo
snapshots in `src/checkpoints.py`. `src/events.py` defines the typed JSON event
schema; `src/runtime.py` runs the interactive asyncio controller (worker-thread
turn, foreground event queue, FIFO prompt queue, approval bridge, foreground
session saves) and the compact TTY renderer.

## Test organization

| File | Covers |
|---|---|
| `tests/test_agent_limits.py` | Iteration limits, per-turn tool-call cap, duplicate-call handling, honest final no-tools notice/prompt |
| `tests/test_approval.py` | Unified ask/allow/deny policy, prompts, session scope, legacy install alias, headless deny |
| `tests/test_attachments.py` | Image magic bytes/caps, multimodal content parts, token estimates, session placeholders, protocol submit and multimodal cancellation rollback |
| `tests/test_argument_validation.py` | Harness-side argument validation and workspace path errors |
| `tests/test_checkpoints.py` | Per-turn file snapshots, Git/non-Git undo, hash refusal, `run_command` side-effect note, list/bounds |
| `tests/test_command_runner.py` | `run_command` cwd containment, command/argv execution, JSON result, truncation, approval gate, timeout/KeyboardInterrupt process-group cleanup |
| `tests/test_budgets.py` | Catalog-backed context budgets and explicit environment overrides |
| `tests/test_calibration.py` | Chars/token calibration learning and clamping |
| `tests/test_cancellation.py` | Stream/retry cancellation (`TurnCancelled`), child process-group termination, agent history rollback |
| `tests/test_events.py` | Typed event schema JSON serialization and frozen dataclasses |
| `tests/test_compaction.py` | Auto-compaction eligibility, thresholds, targets, preservation rules, idempotency, unreachable targets |
| `tests/test_config_defaults.py` | Configuration defaults checked against `.env.example` |
| `tests/test_environment_tools.py` | `python_environment_info`, requirement parsing, import-name resolution, install approval flow |
| `tests/test_mcp_lifecycle.py` | Bridge lifecycle: startup failure reporting, dead-bridge replacement, truncation |
| `tests/test_model_catalog.py` | Cached `models.dev` metadata, 24h TTL, offline fallback, aliases, overrides and `/models` output |
| `tests/test_provider_retries.py` | 413 compaction retry, 429 retry-after waiting, bounded 5xx backoff |
| `tests/test_provider_compat.py` | Gemini preset/catalog metadata and `extra_content` thought-signature round-tripping |
| `tests/test_readline_editing.py` | prompt_toolkit entry, no `readline` imports in `src/`, approval input boundary |
| `tests/test_runtime.py` | FIFO prompt queue, `/queue`, `/cancel`, `/steer`, busy guards, foreground approval handshake, renderer and non-TTY fallback |
| `tests/test_streaming.py` | Streamed text/tool deltas, thinking extraction, `SHOW_THINKING`, `stream_options` / thinking 400 fallbacks, length parity, non-stream path |
| `tests/test_sandbox.py` | bwrap flags/env/network toggle, trusted/restricted labels, fail-closed probes, optional live smoke check |
| `tests/test_repo_tools.py` | Native glob/grep/read_file/apply_patch/git behavior, ignored-path search, empty path normalization, containment, truncation and failure paths |
| `tests/test_session_safety.py` | `--no-session` never loads, saves or clears the real session file |
| `tests/test_session_strip.py` | Workspace `recent_sessions`, sanitized `/history open` replay, active/inactive delete semantics, state updates, busy guards and `/cd` refresh |
| `tests/test_runtime_paths.py` | Side-effect-free config import, CLI workspace selection, dev fallback, external state and resolved path guards |
| `tests/test_tokenization.py` | Tokenizer resolution, explicit specs, fallbacks, caching |
| `tests/test_tool_call_parsing.py` | Native, bare-JSON and MiniMax text tool-call parsing |
| `tests/test_tool_output_truncation.py` | Middle truncation, including the truncated-JSON marker |
| `tests/test_unified_env.py` | Server resolution from the active environment **plus a live-server check** that both Python tools and the package query use the harness interpreter |
| `tests/test_usage_accounting.py` | Daily reported/estimated usage accounting |
| `tests/test_usage_report.py` | Normalisation of provider-reported token usage |
| `tests/test_workspace_context.py` | AGENTS.md caps/static prefix, on-demand memory, `/mem`, live `/cd`, `/context` breakdown/redaction |

## MCP integration tests

`tests/test_unified_env.py` starts the **real** MCP server. It is skipped
automatically when `mcp-python-interpreter` is not installed in the active
environment. It checks that `run_python_code`, `run_python_file` and package
queries use the harness interpreter. Its pandas import check runs only when the
optional package is installed (`uv sync --locked --extra data`).

Because it launches a child process, it is slower than the rest of the suite;
everything else runs in-process with fakes.

## Common environment issues

| Symptom | Cause / fix |
|---|---|
| `RuntimeError: the harness is not running inside a virtual environment` | Started with a system Python. Run `uv sync --locked`, then use `.venv/bin/python -m src.main` (or the Windows equivalent). |
| `MCP server executable not found` | `uv sync --locked` was not run for the environment running the harness, or a custom `MCP_SERVER_COMMAND` points nowhere. |
| Startup error mentioning a `TaskGroup` | The server failed during the stdio handshake; the bridge prints the server's stderr and probes the executable directly to separate "cannot run" from "handshake failed". |
| `ModuleNotFoundError` for `mcp.server.fastmcp` | The MCP SDK and interpreter server versions are incompatible. Restore the locked environment with `uv sync --locked`. |
| An obsolete `.venv-mcp` directory | Not used by any current version; it can be deleted by hand. |
| Imports work in one tool and fail in another | Two different environments are involved. Verify with `python_environment_info`, which runs code through the actual server and warns about interpreter mismatches. |

## Dependency updates

Direct dependencies use exact versions in `pyproject.toml`; `uv.lock` records
the complete graph. For a deliberate direct-dependency update, change its
specifier, run `uv lock`, inspect the lockfile diff and upstream release notes,
then run `uv sync --locked` and the test suite. Use `uv audit --locked` to query
OSV for known advisories when network access is available. Do not treat a
successful audit as proof that packages are safe or that the tool server is
sandboxed.

Agent-approved runtime installs use `uv pip install` in the active environment.
They are not added to `pyproject.toml` or `uv.lock`; a later `uv sync` may remove
them. Add durable dependencies to `pyproject.toml` instead.

## Conventions for contributions

- Tests do not call an LLM API or `models.dev`; catalog tests use a local JSON
  fixture and mocked fetches. Tokenizer tests may download tiktoken encoding data
  on first use if it is not already cached. The unified-environment test spawns
  the real local server and skips cleanly when it is unavailable.
- `tests/test_config_defaults.py` cross-checks defaults against `.env.example`,
  so changing a default means updating both.
- Best-effort writers (usage, calibration, session) must treat a read-only
  state directory as non-fatal; the existing tests assert this.
