# pyharn architecture

Workspace and state paths are resolved explicitly at CLI startup, before
loading sessions or models. `src/paths.py` performs read-only resolution;
`config.initialize_runtime()` creates only the development workspace fallback.
State writers use live config paths, not import-time copies. All `<state>` paths
below refer to the external per-workspace directory described in
[configuration](configuration.md#workspace-and-state).

The harness is a local, single-process coding agent. One Python process runs the
REPL, the agent loop and the MCP client; a child process runs the MCP tool
server. There is no external orchestration: a turn is a loop of chat completions
and tool calls against one OpenAI-compatible endpoint.

## Main components

| Module | Responsibility |
|---|---|
| `src/main.py` | CLI entry point, REPL, slash commands, session persistence calls |
| `src/runtime.py` | Asyncio interactive controller: one worker-thread turn, event queue, FIFO prompt queue, foreground approval bridge and session save |
| `src/events.py` | Typed frozen event dataclasses (`.to_dict()` JSON wire format) shared by the agent and runtime |
| `src/stdio_server.py` | Versioned JSON-lines stdio protocol backed by the shared runtime; protocol output is isolated from incidental stdout |
| `src/attachments.py` | Image magic-byte validation, multimodal content parts, token-safe placeholders and session sanitization |
| `bin/pyharn` | Launcher resolving the repo root through symlinks, picking the TUI binary or `--cli` Python REPL |
| `tui/src/backend.rs` | Rust subprocess manager and dedicated JSONL/stdout and stderr reader threads |
| `tui/src/app.rs`, `tui/src/ui.rs` | Rust `ratatui` state, input handling, transcript selection, attachment chips, approval modal and rendering |
| `tui/src/clipboard.rs` | OS clipboard/OSC 52 copy, image clipboard probe, temp image store and pasted-path parsing |
| `tui/src/markdown.rs` | Zero-dependency UTF-8-safe Markdown and diff renderer |
| `src/agent.py` | Slim turn orchestrator: static prompt, tool dispatch, gates, iteration loop and public API re-exports |
| `src/tool_parsing.py` | Native/JSON/MiniMax tool-call parsing, message/argument normalization and path validation |
| `src/provider_calls.py` | Payload preparation, no-tools flattening, timeout/retry loop and usage recording |
| `src/llm_client.py` | OpenAI-compatible client factory (`max_retries=0`) and `GET /models` discovery |
| `src/providers.py` | Provider registry: turns a provider name into base URL + API key + model |
| `src/model_catalog.py` | Cached `models.dev` metadata with 24h TTL and offline fallback |
| `src/models.py` | Per-provider model state and per-request context budget |
| `src/budget.py` | Request measurement, history compaction, automatic compaction |
| `src/tokenization.py` | Model-aware token estimation and tokenizer calibration |
| `src/usage.py` | Daily per-provider/model usage accounting |
| `src/usage_report.py` | Normalises provider-reported token usage into one `TokenUsage` value |
| `src/mcp_client.py` | Stdio MCP bridge: spawns the server, exposes tools, truncates output |
| `src/environment.py` | `python_environment_info` diagnostic and approval-gated `install_package` |
| `src/approval.py` | Unified `ask`/`allow`/`deny` gate with session allows and no `readline` import |
| `src/command_runner.py` | Workspace-scoped `run_command`: bounded cwd, JSON result, timeout/group cleanup |
| `src/sandbox.py` | Optional bubblewrap restricted executor with fail-closed probing |
| `src/checkpoints.py` | Per-turn file snapshots under `<state>/checkpoints/` for `/undo` |
| `src/memory.py` | Capped, atomic writer for `<state>/memory.md` and `/mem` helper |
| `src/repo_tools.py` | Bounded native `glob`, `grep`, ranged `read_file`, `apply_patch`, read-only Git tools |
| `src/native_tools.py` | Provider schemas and dispatch table for native repository/state/command tools |
| `src/repo_context.py` | Loads capped root `AGENTS.md` for the active workspace |
| `src/context_view.py` | `/context` block estimates, reported usage and redacted request dump |
| `src/workspace.py` | Validates and performs live `/cd` workspace transitions |
| `src/session.py` | Load/save/clear of `<state>/sessions/<id>.json` |
| `src/paths.py` | Pure workspace/state path resolution |
| `src/config.py` | Runtime paths, `.env` loading, every tunable (read once at startup) |

## Execution flow

1. **Startup** — `main.py` parses CLI flags, disables session persistence for
   `--no-session`, refuses a global interpreter, resolves the provider
   (`--provider` or `LLM_PROVIDER`), optionally switches the model, starts fresh or resumes an explicitly selected chat and prints the workspace/connection/budget summary.
2. **User turn** — interactive TTY runs go through `src/runtime.py`, which executes
   `run_agent(prompt, messages, provider, on_event=..., cancel_event=..., approval_handler=...)`
   in a worker thread while the foreground loop keeps accepting input. Non-TTY
   stdin keeps the synchronous REPL fallback. Streamed turns emit `text_delta`,
   `thinking_delta`/`thinking_done` and `usage_updated`; tool calls emit
   `tool_requested`/`tool_started`/`tool_completed`; retries and limits emit
   `status`. Cancellation rolls history back to the pre-turn state.
3. **Prompt assembly** — the new user message is appended to the history and the
   system prompt is built: a short static block plus root `AGENTS.md`,
   capped and placed after the static text so the
   cacheable prefix stays byte-identical across iterations. The server's Python
   session is reset so state cannot leak between turns.
4. **Request preparation** (`src/budget.py`, `src/models.py`, `src/provider_calls.py`) — the complete
   request (system prompt + tool schemas + history) is measured with a
   model-aware tokenizer. Automatic compaction runs first if the measured request
   is over the known-window threshold (or an explicit absolute threshold).
   Under threshold the normal tools-enabled payload is replayed verbatim.
5. **Provider call** (`src/provider_calls.py`) — no local rate-limit guard or
   minute pacing. Context overflow compacts once; 429 and transient failures
   back off reactively using provider headers. Usage is recorded and the
   chars/token calibration is updated.
7. **Response handling** — native `tool_calls` are executed; otherwise two text
   protocols are parsed as a fallback (a bare JSON object, and the MiniMax
   XML-ish serialization with its token noise). Arguments are validated against
   the advertised schema, path arguments are normalised and checked, and results
   are appended as `role:"tool"` messages.
8. **Tool execution** — MCP tools go through the stdio bridge
   (`src/mcp_client.py`); native repo tools, `run_command`, memory and
   `python_environment_info` are handled in-process. Unified approval gates in
   dispatch cover `file_write`, `shell`, `package_install`, `network` and
   `external_mcp`; session allows live in memory and clear on `/new`, `/clear`,
   `/cd` and exit. Before the first file mutation in a turn, checkpoints snapshot
   only the affected files under `<state>/checkpoints/`. Duplicate calls
   re-execute by default (opt-in dedup) and a per-turn execution cap bounds how
   many run.
9. **Loop and answer** — the loop repeats until the model returns text with no
   tool calls, or the iteration or tool-call cap is reached. The forced final
   turn runs without tools and with an appended note requiring an honest report
   of what completed, what remains undone, and that no further edits ran. A CLI
   notice names the reached limit. Truncated answers get a visible marker; a
   truncated tool call is never executed and the turn fails loudly (`AgentError`)
   rather than saving a fake answer as history.

## Event-driven runtime and streaming

Every turn emits typed events from `src/events.py` (`turn_started`, `thinking_*`,
`text_delta`, `tool_*`, `approval_*`, `usage_updated`, `status`, `prompt_queued`,
`queue_updated`, `turn_completed`, `turn_error`). The runtime runs at most one
turn at a time in a worker thread via `asyncio.to_thread`; worker events cross to
the foreground loop through an `asyncio.Queue` using `loop.call_soon_threadsafe`.

- **Prompt queue** — normal text submitted while a turn runs is appended FIFO and
  runs automatically when the active turn finishes. `/queue` lists pending
  prompts, `/queue clear` empties them, `/cancel` (alias `/stop`) stops the active
  turn immediately, and `/steer <prompt>` cancels the active turn and puts
  `<prompt>` at the front of the queue. `/help` stays available.
- **Guarded commands** — `/new`, `/clear`, `/cd`, `/history <id|delete>`, `/undo`,
  `/compact`, `/provider`, `/model` and `/models refresh` refuse while busy with
  `Turn in progress — wait or run /cancel first.` so they never race in-flight
  messages, checkpoints or session files.
- **Approvals** — the worker never reads stdin. `approval.check` routes to the
turn-scoped handler bound on the worker thread; the foreground displays the exact
  action and collects `[y]es once / [s]ession allow / [n]o (deny)`. EOF, empty
  input or cancelling during approval denies the action; `/cancel` during an
  approval prompt denies and cancels cleanly.
- **Session saves** — `<state>/sessions/<id>.json` is saved on the foreground loop
  after a turn completes, errors or cancels, never concurrently from the worker.
- **Streaming** — `LLM_STREAM=1` assembles chunked text and `delta.tool_calls`
  (preserving `extra_content` such as Gemini `thought_signature`) into the same
  response shape as non-streaming. `stream_options` and optional provider thinking
  fields (`THINKING_REQUEST=auto`) each have a one-shot HTTP 400 fallback.
  Reasoning fields (`reasoning_content`, `reasoning`, `thought`) go only to the
  event stream and are never stored or replayed in conversation history;
  `SHOW_THINKING=0` hides them. A cancelled stream/retry closes immediately and
  never retries; `run_command` polls its child process group and terminates it on
  cancel.

## JSON-lines client protocol

`python -m src.main --protocol jsonl` replaces the console REPL with a
versioned, line-delimited JSON interface. The server reuses `Runtime` for turn
execution, queuing, cancellation, approvals and foreground session saves; it
does not implement a second agent loop. Stdout is reserved for one JSON object
per line, while incidental application output is redirected to stderr.

The server first sends a `hello` object with protocol version 1 and active
workspace/provider/model/budget/sandbox/session metadata. It then forwards the
typed `src/events.py` objects as JSON, accepts `submit` (with an optional
`attachments` array of `{path, mime_type, name}`), `command`,
`approval_response`, `cancel` and `shutdown` messages, returns correlated
`command_result` envelopes, and reports malformed input as `protocol_error`.
EOF and shutdown cancel active work and end with `bye`.

The optional `tui/` Rust client uses `ratatui 0.30.2` and the compatible
`crossterm 0.29` backend. It launches the Python bridge as a child process;
dedicated standard-library reader threads forward stdout JSON and buffer stderr
while the terminal loop handles input and renders at a short poll interval.
Build and run it with `cargo run --manifest-path tui/Cargo.toml -- --workspace .`,
or use the single-command `./bin/pyharn` launcher (`--cli` for the Python REPL).
The TUI enables bracketed paste and mouse capture, selects/copies transcript text
from rendered line coordinates, probes clipboard images on `Ctrl+V`/`Alt+V`, attaches
pasted image paths as chips, and renders assistant Markdown/diff output without
new dependencies. On submit, the Python backend validates attachment magic
bytes/size/count, builds multimodal content parts only when images are present,
counts a fixed token estimate per image instead of base64 characters, and strips
inline image blobs to readable placeholders before saving session JSON. Gemini
thinking opt-in sends the verified double-nested
`extra_body={"extra_body":{"google":{"thinking_config":{"include_thoughts":true}}}}`
shape and still retries once without it on HTTP 400.

Clipboard MIME discovery and byte retrieval run on workers with bounded child
process waits (1.5 seconds per invocation), using `wl-paste` from `wl-clipboard`
on Wayland or `xclip` TARGETS on X11. Results return to the UI through a channel.
Text paste normalizes CRLF/CR to LF; a shared cell/byte layout wraps the composer,
caps it at six visible lines and keeps the cursor in view. Left-drag only selects;
`Ctrl+C` (or `y` with an empty composer) deliberately copies, while Esc/right-click
clears the highlight.

`/rename TITLE` sanitizes and persists the active chat title (100-character cap).
Empty chats remember a pending title until saved. Subsequent saves preserve
titles; `/rename` is busy-guarded and command-result state refreshes tab labels.

Session commands are intentionally distinct: `/clear` clears only the visible
terminal/TUI transcript and is busy-safe; `/delete` removes the active archived
chat and starts fresh, while `/new` archives the current chat and starts fresh.
The latter two are busy-guarded. `/history delete` removes an inactive saved
file without touching the active chat, or resets the chat when it targets the
active session. `hello` and `command_result.state` carry up to five newest
workspace sessions as `recent_sessions`; a first save of a new chat also emits a
lightweight `state` update. Successful `/history open|resume` replies include a
sanitized user/assistant `transcript` (no system prompt, tool payloads or inline
image data URLs) so the TUI replayed conversation appears immediately. The Rust
TUI renders those sessions as a one-line tab strip below the header (`+`,
pills, `×`), with width-aware `+N` overflow and mouse hitboxes that dispatch
`/new`, `/history open` and `/history delete` while respecting busy and approval
guards. Release builds use `cargo build --release --locked --manifest-path
tui/Cargo.toml`, and `bin/pyharn` prefers that binary.

## Workspace switching and context visibility

`/cd PATH` is handled by `src/workspace.py`. It resolves the target against the
active workspace, rejects missing/non-directory targets and state-directory
overlaps before changing anything, persists the outgoing session, re-resolves
all runtime paths, restarts the MCP bridge with refreshed default arguments,
reloads the incoming session and root `AGENTS.md`, and clears model overrides,
tokenizer/calibration caches and the last `/context` capture. Custom
`MCP_SERVER_ARGS` stay authoritative and produce a warning.

Root `AGENTS.md` is capped at 200 lines / 8192 bytes and appended after the
byte-identical static system prompt; nested `AGENTS.md` files are never
preloaded. Memory is not injected at all: tools (`memory_read`/`memory_save`)
and `/mem` access `<state>/memory.md` on demand. `/context` estimates the static
prompt, tool schemas, `AGENTS.md`, conversation history and tool outputs from the
last outgoing request (or a preview before the first request), reports the latest
provider usage including cache hits, and `/context save [PATH]` atomically writes
a redacted JSON copy (default `<state>/context.json`).

```mermaid
flowchart TD
    U[User input] --> RA[run_agent]
    RA --> SP[Build system prompt<br/>static text + project rules]
    SP --> AC{Auto-compact?}
    AC -- over threshold --> CH[Collapse old tool exchanges]
    AC -- under threshold --> ME[Measure complete request]
    CH --> ME
    ME -- does not fit --> BX[BudgetExceeded: turn refused]
    ME -- fits --> LLM[Chat completion]
    LLM -- 413 --> CH
    LLM -- 429 --> WAIT[Wait retry-after] --> LLM
    LLM -- 5xx --> BACK[Bounded backoff] --> LLM
    LLM -- ok --> TC{Tool calls?}
    TC -- none --> ANS[Final answer to user]
    TC -- yes --> EXE[Dispatch: MCP / harness tools]
    EXE --> RA
```

## How state is stored

| File | Contents | Owner |
|---|---|---|
| `<state>/sessions/<id>.json` | Conversation history | `src/session.py` |
| `<state>/models.json` | Active model per provider | `src/models.py` |
| `<state>/usage.json` | Today's request/token counters per `provider:model` | `src/usage.py` |
| `<state>/tokenizer.json` | Learned chars-per-token ratios per model | `src/tokenization.py` |
| `<state>/memory.bak` | Previous memory | `src/memory.py` |
| `<state>/memory.md` | Workspace notes retrieved on demand | `src/memory.py` |
| `<state>/context.json` | Optional default `/context save` redacted request dump | `src/context_view.py` |
| `<state>/checkpoints/<id>/` | Turn manifest, backup bytes and post-edit hashes for `/undo` (bounded) | `src/checkpoints.py` |

All state files are written atomically (temp file + `os.replace`), and every
best-effort writer treats a read-only or missing state directory as
non-fatal.

## Key design boundaries

- **Estimates vs. reported usage.** Local token counts always carry provenance
  (`exact` / approximate) and are never written to history or accounting as if
  the provider had reported them. Reported usage is preferred everywhere it
  exists.
- **Request budget vs. usage accounting.** `src/budget.py` and
  `src/model_catalog.py` decide whether a request fits the model's context
  window; `src/usage.py` only records what was used locally. Rate limits stay
  with the provider and are handled reactively through HTTP 429 responses.
- **Harness state vs. agent files.** Memory, conversation history and
  checkpoints live outside the workspace; `save_memory` is an in-process
  compatibility alias for `memory_save`. This separation avoids repository
  pollution and keeps file tools from reaching harness state; it does not
  restrict arbitrary Python's host filesystem access. Undo never runs blind
  `git checkout`, `git restore` or `git reset --hard`.
- **Stable prompt prefix.** The static system prompt never depends on workspace
  contents. Capped `AGENTS.md` content is appended after it and loaded once per
  activation, keeping the cacheable prefix byte-identical across workspaces.
- **One environment.** The harness interpreter, the MCP server executable, the
  interpreter used by the Python tools, the uv package-install target and the
  package query are all the same virtual environment; a global interpreter is
  refused.
