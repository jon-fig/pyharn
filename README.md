# pyharn

A local, single-process coding agent with no external orchestration. It runs an
OpenAI-compatible chat model in a tool loop with native repository tools and an
[MCP](https://modelcontextprotocol.io) server for Python execution.

**Execution is workspace-oriented.** In trusted/local mode (the default),
Python tools and `run_command` use the host user's filesystem and network
access. File-tool path checks are not OS isolation; optional restricted mode
wraps `run_command` in bubblewrap (`EXEC_SANDBOX_MODE=restricted`) and fails
closed when `bwrap` or user namespaces are unavailable.

## Workspace and state

Run `pyharn --workspace /path/to/repo` (or `pyharn -C /path/to/repo`).
Explicit paths must already be directories. Without a flag, pyharn uses the
current directory; from inside this source checkout it instead uses
`<checkout>/workspace`, created only at runtime startup.

Harness-owned files live outside the workspace in
`${XDG_DATA_HOME:-~/.local/share}/pyharn/<workspace-slug>-<short-hash>/`.
Set `PYHARN_STATE_DIR` to override that directory (it must be outside the
workspace). Session, memory, memory backup, model selection, usage, tokenizer
calibration and `/context` dumps use this directory, called `<state>` below.
Existing checkout `.agent/` and `workspace/memory.md` files are not automatically
migrated or deleted.

## What it does

- **Vendor-agnostic model access** — Groq, NVIDIA NIM, OpenAI, OpenRouter,
  Together, DeepSeek, Mistral, a self-hosted vLLM/LM Studio server, or any other
  OpenAI-compatible API, selected with a base URL, key and model. Switching
  providers or models at runtime keeps the conversation.
- **Repository-aware coding loop** — native `glob`/`grep`, ranged `read_file`,
  strict `apply_patch`, read-only `git_status`/`git_diff`, root `AGENTS.md` rules,
  and on-demand per-workspace memory, plus a workspace-scoped `run_command`
  with bounded time/output and process-group cleanup. Python code/files use MCP;
  package installs and other mutating actions go through unified ask/allow/deny
  approvals. `/undo` reverts the latest turn's agent file edits safely.
  Argument validation and self-correcting errors apply throughout.
- **Token discipline** — a model-aware token estimate, cached `models.dev`
  model metadata, `/context` block breakdown with redacted request export,
  history compaction, tool-output truncation, pre-flight refusals, and reactive
  413/429/5xx handling. Today's usage is recorded locally for visibility.
- **Streaming, thinking and queued prompts** — responses stream live by default
  (`LLM_STREAM=1`), provider reasoning is shown separately when available
  (`SHOW_THINKING=1`), and the interactive TTY REPL keeps accepting prompts while
  a turn runs. Type normal text to queue it, or use `/cancel`, `/steer` or
  `/queue`; state-changing slash commands wait for the turn to finish.
- **Live workspace switching** — `/cd` validates before switching, persists the
  outgoing session, starts fresh, reloads the incoming state/`AGENTS.md`, and restarts MCP.
- **Session persistence** — conversation history, model choices, usage counters
   and learned tokenizer ratios survive a restart under `<state>/`.

## Architecture in one paragraph

`src/main.py` runs the REPL and calls `run_agent` in `src/agent.py` for each
turn. The agent builds a system prompt (static text + capped root `AGENTS.md`), measures
the complete request with a model-aware tokenizer (`src/budget.py`,
`src/tokenization.py`), compacts older tool exchanges when it exceeds the
configured threshold, and sends the request through an OpenAI-compatible client
(`src/llm_client.py`, endpoint resolved by `src/providers.py`, model metadata by
`src/model_catalog.py` and `src/models.py`). Tool calls are
executed over a stdio MCP bridge (`src/mcp_client.py`) or handled in-process
(repository and memory tools, `python_environment_info`), and results are appended to the
history until the model answers in prose. Details:
[docs/architecture.md](docs/architecture.md).

## Quick start

**Requirements:** Python 3.12 or later and
[uv](https://docs.astral.sh/uv/getting-started/installation/).

**One virtual environment serves everything.** The MCP tool server is installed
next to the interpreter that runs the harness, so the harness interpreter, the
server executable, the interpreter used by `run_python_code` / `run_python_file`,
the package target and the package query are all the same uv-managed `.venv`.

```bash
uv sync --locked                         # Windows and POSIX
uv run pyharn --help
```

Copy `.env.example` to `.env` (`Copy-Item .env.example .env` in PowerShell,
`cp .env.example .env` on POSIX), then configure the provider and credentials.

Then start with the environment's interpreter:

```powershell
.\.venv\Scripts\python.exe -m src.main
```

```bash
.venv/bin/python -m src.main
```

- `python src/main.py` does not work (absolute `src.*` imports); use
  `-m src.main` with the venv's interpreter. A system Python is refused with a
  clear message instead of mixing the client and tool environments.
- `pyproject.toml` pins direct dependencies and `uv.lock` pins the resolved
  dependency graph, including `mcp==1.30.0` and
  `mcp-python-interpreter==1.2.3`
  (the server imports `mcp.server.fastmcp`, removed in `mcp` 2.x), so client and
  server share one `mcp` release in one environment.

## Essential commands

| Command | Effect |
|---|---|
| `/cd PATH` | Save the current session and switch workspace (relative to the active workspace) |
| `/mem [show\|add TEXT\|clear]` | Inspect or change the current workspace's external notes |
| `/context [save [PATH]]` | Inspect estimated token blocks and reported usage, or export the last outgoing body |
| `/models` | Show catalog limits, capabilities, cost and cache status |
| `/models refresh` | Refresh the cached `models.dev` catalog |
| `/model` | Show the active provider, model and today's usage |
| `/model list` | Query the provider's catalogue over `GET /models` |
| `/model <id\|#>` | Switch model (id, or a number from the last list) |
| `/provider` | Show the active endpoint and every provider configured here |
| `/provider <name>` | Switch provider for this session (the conversation is kept) |
| `/undo` | Revert agent-owned file edits from the latest turn checkpoint |
| `/undo list` (`/checkpoints`) | List saved checkpoints with timestamp, label and paths; `/undo --force` overrides hash checks |
| `/compact [target_tokens]` | Shorten older tool exchanges toward the default or specified token target |
| `/queue` / `/queue clear` | List or clear pending queued prompts while a turn runs |
| `/cancel` (`/stop`) | Cancel the active turn immediately |
| `/steer <prompt>` | Cancel the active turn and run `<prompt>` next |
| `/detach [n\|all]` | TUI: remove a pending image attachment (or all) |
| `/new` | Save this chat and start a fresh one |
| `/rename TITLE` | Rename this chat; keeps the title across saves (bare `/rename` shows title/usage) |
| `/clear` | Clear the display only; keep current context and saved chat |
| `/delete` | Discard the current chat and saved copy, then start fresh |
| `/history [list [N]]` | List saved chats in this workspace, newest first |
| `/history [open\|resume\|delete] ID-or-number` | Resume or delete a listed chat |
| `/help` | List commands |
| `exit` / `quit` | Quit (history is saved automatically) |

CLI flags: `--provider <name>`, `--model <id>`, `--list-models`,
`--list-providers`, `--debug-tokens`, `--no-session`, and `--protocol jsonl`
(versioned JSON-lines stdio mode for external clients).

The Phase 3 JSONL bridge is available without changing the normal REPL:

```bash
.venv/bin/python -m src.main --protocol jsonl --workspace /path/to/repo
```

It emits a `hello` envelope, typed turn events, and command results on stdout;
send one JSON object per input line (`submit`, `command`, `approval_response`,
`cancel`, or `shutdown`).

The Rust `ratatui` client is optional and requires Rust/Cargo 1.88 or newer:

```bash
cargo run --manifest-path tui/Cargo.toml -- --workspace .
```

It launches the Python JSONL bridge and forwards CLI flags after `--`.
`cargo build --manifest-path tui/Cargo.toml` builds the standalone client.
`cargo build --release --manifest-path tui/Cargo.toml` builds the preferred release binary.

The single-command launcher picks the release binary if present, else the debug
binary, keeps the caller's current directory as the default `--workspace`, and
follows symlinks back to this repository:

```bash
./bin/pyharn
./bin/pyharn --cli --provider gemini   # Python REPL via .venv/bin/python
ln -s "$PWD/bin/pyharn" ~/.local/bin/pyharn
```

`--cli` or `PYHARN_MODE=cli` uses `.venv/bin/python -m src.main` and forwards
remaining arguments. If neither TUI binary is built, the launcher prints the
build command instead of failing obscurely. `./bin/pyharn --help` shows the
launcher options.

In the TUI, left-drag highlights transcript text; release keeps the highlight.
Press `Ctrl+C` to copy the selection while preserving your draft, or `y` with an
empty composer. `Esc` or right-click clears it; plain left-click still toggles
`▸ Thought`. Copy uses an OS tool plus OSC 52 for VS Code, SSH and tmux.
`Ctrl+V` or `Alt+V` probes clipboard MIME types asynchronously and attaches images
or pastes text. On Linux install `wl-clipboard` (Arch: `sudo pacman -S wl-clipboard`)
for Wayland or `xclip` for X11. Clipboard commands have a 1.5-second timeout.
Terminal `Ctrl+Shift+V` bracketed text paste preserves line breaks; the composer
wraps and grows up to six lines, scrolling to keep the cursor visible.
Bracketed-pasted local image paths attach chips; VS Code file drops may arrive
as ordinary path text. Limits are 4 images per
message and 10 MiB per image; use `/detach [n|all]`, `Backspace` on an empty
composer, or `Alt+Backspace` to remove chips. Assistant replies render fenced
code blocks, diff highlighting, headings, inline spans and lists with hanging
indents. When the workspace has saved chats, a slim tab strip below the header
shows `+` and recent session pills (`<title> ×`); clicking a pill replays that
chat into the transcript, clicking `×` deletes it, and `+` starts a new chat.
Inline image data URLs stay intact for the active turn but saved
session files replace them with readable `[attached image: ...]` placeholders.

`/rename` updates the active saved title immediately, or remembers a title for
an empty chat until its first save. `/clear` is display-only and works during a
turn. `/delete`, `/new`, and `/rename` are
refused while a turn is active. Launches and workspace switches start fresh.
Use `-c` / `--continue` to resume
the latest chat, or `-s ID` / `--session ID` for a specific ID or unique prefix.
Non-empty chats are saved atomically in `<state>/sessions/<id>.json`. On first
use an old `session.json` is imported into an empty archive and kept as backup.
`--no-session` disables archive access, including migration and deletion.
Ctrl-C during a turn discards its incomplete transcript; use `/undo` to revert
file edits from the latest checkpoint (shell side effects from `run_command`
are not automatically rolled back). Resuming also removes incomplete crash tails.

## Providers

A provider is three values: **base URL**, **API key**, **model id**, resolved
from `NAME_BASE_URL`/`NAME_API_KEY`/`NAME_MODEL`, then the generic
`AI_*` block, then the built-in preset. Any custom name works as a
self-hosted endpoint. Model context/output metadata comes from the cached
`models.dev` catalog; explicit environment overrides win over catalog values.
Unknown models stay unknown and rate limits are handled reactively through
provider HTTP 429 responses. Examples, the preset table and per-model budget
overrides: [docs/providers-and-models.md](docs/providers-and-models.md).

## Features at a glance

- **Token management** — estimates carry provenance (exact tokenizer vs
  approximate, with self-calibration from reported usage), model limits come
  from the cached `models.dev` catalog, tool output is character-truncated where
  it enters history, older tool exchanges are collapsed, auto-compaction fires
  against the complete request, and 413/429/5xx are handled reactively. See
  [docs/token-budget-and-compaction.md](docs/token-budget-and-compaction.md).
- **Workspace context** — root `AGENTS.md` is loaded once per activation and
  appended after the byte-stable static prompt (capped at 200 lines / 8 KB);
  nested rules are opt-in. `/context` reports estimated tokens by block plus
  reported usage/cache hits and can save a redacted request dump.
- **Memory** — `memory_save` appends capped, atomic notes to
  `<state>/memory.md`; `memory_read` retrieves them on demand (never injected
  automatically). `/mem show|add|clear` manages the same external notes; the
  previous version is backed up to `<state>/memory.bak` before every save.
- **MCP tooling and approvals** — tools are discovered at runtime from the
  server, filtered and compressed for the wire. Unified `ask`/`allow`/`deny`
  policies gate file writes, shell commands, package installs and external/network
  actions; headless `ask` denies by default, and interactive prompts offer yes
  once, session allow or no. See [docs/tools-and-mcp.md](docs/tools-and-mcp.md).
- **Configuration** — every tunable is an environment variable, documented with
  defaults in [docs/configuration.md](docs/configuration.md) and
  [.env.example](.env.example).

## Project structure

```
.
├── .env.example
├── bin/pyharn              # single-command launcher (TUI or --cli Python REPL)
├── docs/                   # the documentation described below
├── pyproject.toml          # direct dependencies and optional data extra
├── uv.lock                 # full resolved dependency graph
├── tests/                  # unittest suite
├── workspace/              # lazy development-checkout workspace (no harness state)
└── src/
    ├── main.py             # CLI, slash commands, provider/model switching
    ├── runtime.py          # asyncio worker-turn controller, FIFO queue, approvals
    ├── attachments.py      # image validation, multimodal content and session placeholders
    ├── events.py           # typed JSON-serializable turn event schema
    ├── agent.py            # slim turn loop, prompt, dispatch, public API
    ├── tool_parsing.py     # tool-call parsing, argument and message normalization
    ├── provider_calls.py   # payload prep, no-tools fallback, retries and usage
    ├── llm_client.py       # OpenAI-compatible client factory + model discovery
    ├── providers.py        # provider presets and env resolution
    ├── model_catalog.py    # cached models.dev metadata (24h TTL, offline fallback)
    ├── models.py           # per-provider model state and context budgets
    ├── budget.py           # request measurement, compaction, payload building
    ├── tokenization.py     # model-aware tokenizer resolution and calibration
    ├── usage.py            # daily request/token accounting
    ├── usage_report.py     # normalised provider-reported token usage
    ├── mcp_client.py       # stdio MCP bridge with output truncation
    ├── environment.py      # environment diagnostic + approved uv package install
    ├── approval.py         # unified ask/allow/deny permission gate
    ├── command_runner.py   # bounded workspace run_command + cleanup
    ├── sandbox.py          # optional bwrap restricted command sandbox
    ├── checkpoints.py      # per-turn file checkpoints and /undo
    ├── memory.py           # capped, atomic external notes + /mem helper
    ├── repo_tools.py       # bounded native glob/grep/read/patch/git tools
    ├── native_tools.py     # native tool schemas and dispatch table
    ├── repo_context.py     # capped root AGENTS.md loader
    ├── context_view.py     # /context estimates and redacted request dump
    ├── workspace.py        # validated live /cd transition helper
    ├── session.py          # persisted conversation history
    ├── paths.py            # pure workspace/state path resolution
    └── config.py           # explicit runtime initialization, .env, tunables
```

## Known limitations

- **`workspace/` is not a security boundary by itself.** `run_python_code`
  executes real Python with the host user's filesystem and network access even
  when `run_command` uses restricted `bwrap` mode. Wrap the MCP server with a
  launcher you trust (`MCP_SANDBOX_COMMAND` / `MCP_SANDBOX_ARGS`) when that
  matters — see [docs/tools-and-mcp.md](docs/tools-and-mcp.md).
- Model discovery lists what a provider advertises, not what the key can call.
- Models missing from the `models.dev` catalog (including local models and brand
  new ids) have unknown limits, so proactive auto-compaction is skipped and
  context errors use reactive compact-once/retry-once recovery.
- Auto-compaction only collapses tool exchanges; long user prompts and assistant
  prose stay verbatim until `/clear` (deliberate: they carry the requirements).
- Daily usage counters are local to this machine; they are not billing. A second
  machine using the same key is invisible to them.
- Non-OpenAI model families start from an approximate chars/4 estimate unless a
  compatible tokenizer is configured via `TOKENIZER_*`.
- A model that hangs without sending response bytes is indistinguishable from a
  slow one; the harness waits up to `LLM_TIMEOUT` (default 60 s).
- Mutating and external actions cannot run without approval: headless `ask`
  categories deny by default, and `/undo` refuses to overwrite files changed
  after the checkpoint unless `/undo --force` is used.

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Components, execution flow, state files, design boundaries |
| [docs/providers-and-models.md](docs/providers-and-models.md) | Presets, custom providers, precedence, model discovery, budgets |
| [docs/token-budget-and-compaction.md](docs/token-budget-and-compaction.md) | Estimation, calibration, truncation, compaction, retries, usage |
| [docs/tools-and-mcp.md](docs/tools-and-mcp.md) | MCP server lifecycle, tool surface, validation, installs, sandbox |
| [docs/configuration.md](docs/configuration.md) | Complete environment-variable reference with defaults |
| [docs/development-and-testing.md](docs/development-and-testing.md) | Dev setup, running and organizing the test suite |
