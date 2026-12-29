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
| `src/agent.py` | The agentic loop: system prompt, request lifecycle, retries, tool-call parsing and dispatch |
| `src/llm_client.py` | OpenAI-compatible client factory (`max_retries=0`) and `GET /models` discovery |
| `src/providers.py` | Provider registry: turns a provider name into base URL + API key + model |
| `src/models.py` | Per-provider model state, bundled limits, and the per-request budget |
| `src/budget.py` | Request measurement, history compaction, automatic compaction |
| `src/tokenization.py` | Model-aware token estimation and tokenizer calibration |
| `src/usage.py` | Daily per-provider/model usage counters and the projected request guard |
| `src/usage_report.py` | Normalises provider-reported token usage into one `TokenUsage` value |
| `src/mcp_client.py` | Stdio MCP bridge: spawns the server, exposes tools, truncates output |
| `src/environment.py` | `python_environment_info` diagnostic and approval-gated `install_package` |
| `src/approval.py` | The yes/no gate used by package installation |
| `src/memory.py` | Capped, atomic writer for `<state>/memory.md` and `/mem` helper |
| `src/repo_tools.py` | Bounded native `glob`, `grep`, ranged `read_file`, `apply_patch`, read-only Git tools |
| `src/native_tools.py` | Provider schemas and dispatch table for native repository/state tools |
| `src/repo_context.py` | Loads capped root `AGENTS.md` for the active workspace |
| `src/context_view.py` | `/context` block estimates, reported usage and redacted request dump |
| `src/workspace.py` | Validates and performs live `/cd` workspace transitions |
| `src/session.py` | Load/save/clear of `<state>/session.json` |
| `src/paths.py` | Pure workspace/state path resolution |
| `src/config.py` | Runtime paths, `.env` loading, every tunable (read once at startup) |

## Execution flow

1. **Startup** — `main.py` parses CLI flags, disables session persistence for
   `--no-session`, refuses a global interpreter, resolves the provider
   (`--provider` or `LLM_PROVIDER`), optionally switches the model, loads
   `<state>/session.json` and prints the workspace/connection/budget summary.
2. **User turn** — the REPL calls `run_agent(prompt, messages, provider)`.
3. **Prompt assembly** — the new user message is appended to the history and the
   system prompt is built: a short static block plus root `AGENTS.md`,
   capped and placed after the static text so the
   cacheable prefix stays byte-identical across iterations. The server's Python
   session is reset so state cannot leak between turns.
4. **Request preparation** (`src/budget.py`, `src/models.py`) — the complete
   request (system prompt + tool schemas + history) is measured with a
   model-aware tokenizer. Automatic compaction runs first if the measured request
   is over the configured threshold; otherwise history is collapsed just enough
   (`build_payload`) to fit the model's input budget. A request that still does
   not fit is refused before it is sent (`BudgetExceeded`).
5. **Daily guard** (`src/usage.py`) — before the request is sent, the projected
   size (estimated input + reserved output) is checked against today's RPD/TPD
   counters where bundled limits exist. A projected violation is refused with the
   reset time instead of waiting out a 429.
6. **Provider call** (`src/agent.py`) — pacing waits when the provider's
   `x-ratelimit-remaining-tokens` header says the window cannot cover the
   request, then the completion is sent. 413 compacts once and retries, 429 waits
   for the provider's `retry-after`, 5xx backs off with jitter, and a 400 about
   `max_tokens` switches to `max_completion_tokens`. Usage is recorded
   (reported first, estimate only as a fallback) and the chars/token calibration
   is updated.
7. **Response handling** — native `tool_calls` are executed; otherwise two text
   protocols are parsed as a fallback (a bare JSON object, and the MiniMax
   XML-ish serialization with its token noise). Arguments are validated against
   the advertised schema, path arguments are normalised and checked, and results
   are appended as `role:"tool"` messages.
8. **Tool execution** — MCP tools go through the stdio bridge
   (`src/mcp_client.py`); native repo tools, memory and `python_environment_info` are handled
   in-process by the harness; `install_package` is intercepted and routed through
   the approval gate, then installed with `uv pip install` into the active
   interpreter. Duplicate calls re-execute by default (opt-in dedup) and a
   per-turn execution cap bounds how many run.
9. **Loop and answer** — the loop repeats until the model returns text with no
   tool calls, or the final iteration is reached. The last iteration runs
   without tools and with an appended note telling the model to summarise.
   Truncated answers get a visible marker; a truncated tool call is never
   executed and the turn fails loudly (`AgentError`) rather than saving a fake
   answer as history.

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
    ME -- fits --> GU{Daily usage guard}
    GU -- blocked --> BX
    GU -- ok --> PC[Pace against rate-limit headers]
    PC --> LLM[Chat completion]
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
| `<state>/session.json` | Conversation history | `src/session.py` |
| `<state>/models.json` | Active model per provider | `src/models.py` |
| `<state>/usage.json` | Today's request/token counters per `provider:model` | `src/usage.py` |
| `<state>/tokenizer.json` | Learned chars-per-token ratios per model | `src/tokenization.py` |
| `<state>/memory.bak` | Previous memory | `src/memory.py` |
| `<state>/memory.md` | Workspace notes retrieved on demand | `src/memory.py` |
| `<state>/context.json` | Optional default `/context save` redacted request dump | `src/context_view.py` |

All state files are written atomically (temp file + `os.replace`), and every
best-effort writer treats a read-only or missing state directory as
non-fatal.

## Key design boundaries

- **Estimates vs. reported usage.** Local token counts always carry provenance
  (`exact` / approximate) and are never written to history or accounting as if
  the provider had reported them. Reported usage is preferred everywhere it
  exists.
- **Request budget vs. daily allowance.** `src/budget.py` decides whether a
  request *may be sent* (size); `src/usage.py` decides whether the *account* can
  absorb it (rate limits). A local budget never overrides a provider limit.
- **Harness state vs. agent files.** Memory and conversation history live outside
  the workspace; `save_memory` is an in-process compatibility alias for
  `memory_save`. This separation avoids repository pollution and keeps file tools
  from reaching harness state; it does not restrict arbitrary Python's host
  filesystem access.
- **Stable prompt prefix.** The static system prompt never depends on workspace
  contents. Capped `AGENTS.md` content is appended after it and loaded once per
  activation, keeping the cacheable prefix byte-identical across workspaces.
- **One environment.** The harness interpreter, the MCP server executable, the
  interpreter used by the Python tools, the uv package-install target and the
  package query are all the same virtual environment; a global interpreter is
  refused.
