# pyharn configuration reference

## Workspace and state

`--workspace PATH` (alias `-C PATH`) selects an existing directory. Relative
paths are resolved against cwd and symlinks are resolved before use. Without a
flag, cwd is selected; inside the pyharn source checkout, `<checkout>/workspace`
is the safe development fallback and is created lazily at startup.

State defaults to
`${XDG_DATA_HOME:-~/.local/share}/pyharn/<workspace-slug>-<short-hash>/`. The
shared `models.dev` catalog cache lives one level up at
`${XDG_DATA_HOME:-~/.local/share}/pyharn/models-dev-cache.json` (overridable with
`PYHARN_MODELS_DEV_CACHE` / `MODELS_DEV_CACHE_FILE`).
`PYHARN_STATE_DIR` overrides the entire state directory, including in tests.
State must be outside the selected workspace. `<state>` below means that
resolved directory. It holds session, memory, backup, model selection, usage,
tokenizer calibration and optional `/context save` dumps. Writers create files on
demand; importing config does not create any files or directories.

Old `.agent/` and `workspace/memory.md` files are not migrated automatically.
To retain old state, copy the desired files into the selected state directory
before starting a session. `/cd PATH` switches runtime paths, saves the outgoing
session, starts fresh in the destination, reloads the incoming `AGENTS.md` and restarts the tool server; model
overrides and tokenizer/calibration caches are reset. With an exact
`PYHARN_STATE_DIR` override, the initial workspace keeps that directory and
additional workspaces in this REPL use `workspaces/<slug>-<hash>/` beneath it.
The root `AGENTS.md` rules are capped at 200 lines / 8192 bytes; nested files are
read only on demand.

Everything is configured through environment variables, typically via a `.env`
file copied from `.env.example`. Every value is read **once, at startup**:
editing `.env` while the agent runs has no effect on budgets, compaction,
timeouts or the tool server until the process is restarted. The REPL's
`/provider` and `/model` commands change the live connection, not these limits.

## `.env` precedence

A non-blank value in `.env` **overrides** the shell environment; a blank
assignment (`AI_API_KEY=`) means "not set here" and leaves a shell value in
place. This exists because a shell-level `LLM_PROVIDER` used to silently mask
the file.

## Provider selection and credentials

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | Any OpenAI-compatible provider name: a preset (`groq`, `nvidia`, `gemini`, `openai`, `openrouter`, `together`, `deepseek`, `mistral`, `cerebras`, `fireworks`, `perplexity`, `ollama`) or an arbitrary custom name. Overridable per run with `--provider` or in the REPL with `/provider <name>`. |
| `NAME_BASE_URL` / `NAME_API_KEY` / `NAME_MODEL` | — | Provider-specific connection values, where `NAME` is the upper-cased provider name (e.g. `GROQ_API_KEY`, `NVIDIA_BASE_URL`, `MYHOST_MODEL`). Highest precedence. |
| `AI_BASE_URL` | *(empty)* | Generic base URL for the active provider; also reads legacy `LLM_BASE_URL`. |
| `AI_API_KEY` | *(empty)* | Generic API key; also reads `OPENAI_API_KEY`. A `gsk_…` value pointed at the `openai` preset is rejected with a hint. |
| `AI_MODEL` | *(empty)* | Generic model id for the active provider; also reads `LLM_MODEL`. Empty means the preset default. |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | Local Ollama endpoint. |
| `OLLAMA_MODEL` | `qwen2.5:coder` (code default; `.env.example` suggests `qwen3:1.7b`) | Local Ollama model. |

Precedence per value: `NAME_*` → `AI_*` → built-in preset. See
[providers-and-models.md](providers-and-models.md).

## Model selection and request limits

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_CONTEXT_WINDOW` | *(none)* | Global context-window override when no per-model/provider value applies. |
| `NAME_CONTEXT_WINDOW` | *(none)* | Context window for one provider. |
| `MODEL_<TAG>_CONTEXT_WINDOW` | *(none)* | Context window for one model (`<TAG>` = model id upper-cased, non-alphanumerics → `_`). |
| `NAME_MAX_OUTPUT_TOKENS` / `MODEL_<TAG>_MAX_OUTPUT_TOKENS` | *(none)* | Explicit output cap override; wins over catalog metadata. |
| `MAX_OUTPUT_TOKENS` | *(unset)* | Global explicit `max_tokens` override; wins over catalog metadata. |
| `MODEL_DISCOVERY_TIMEOUT` | `20` | Seconds for the `GET /models` discovery call. |
| `MODELS_DEV_URL` | `https://models.dev/api.json` | Source of cached model metadata. |
| `MODELS_DEV_TIMEOUT` | `8` | Fetch timeout in seconds for `models.dev`. |
| `PYHARN_MODELS_DEV_CACHE` / `MODELS_DEV_CACHE_FILE` | `${XDG_DATA_HOME:-~/.local/share}/pyharn/models-dev-cache.json` | Shared catalog cache path override (24h TTL). |
| `LLM_TIMEOUT` | `60` | Numeric SDK timeout in seconds. SDK retries are disabled. |

Context metadata comes from the cached `models.dev` catalog unless a provider,
model or global environment override is set. Rate limits are not configured
locally; providers are handled reactively through HTTP 429 responses.

## Token budgeting and compaction

| Variable | Default | Purpose |
|---|---|---|
| `TOOL_OUTPUT_MAX_CHARS` | `4000` | **Character** cap on one tool result as it enters history (middle-truncated). |
| `MEMORY_MAX_CHARS` | `1200` | Character cap for per-workspace notes returned on demand. |
| `AUTO_COMPACT` | `auto` | Set `off` for manual `/compact` only; boolean spellings still work. |
| `AUTO_COMPACT_THRESHOLD` | `0.85` | Trigger above this fraction or absolute token count (>1), of the known model context; unknown windows need an absolute threshold. Legacy `AUTOCOMPACT_TOKEN_FRACTION` is accepted. |
| `AUTO_COMPACT_TARGET` | `0.65` | Target fraction or token count, capped at the trigger. `/compact [target_tokens]` can supply its own target. |

## Agent iteration and tool execution

| Variable | Default | Purpose |
|---|---|---|
| `MAX_ITERATIONS` | `8` | Model calls per user turn. |
| `MAX_TOOL_CALLS_PER_TURN` | `20` | Tool *executions* per user turn (one model call can request many). |
| `DEDUPE_TOOL_CALLS` | `0` | By default identical calls re-execute (results can differ). `1`/`true`/`yes`/`on` replays the earlier result instead. |
| `LLM_MAX_RETRIES` | `4` | Up to four retries after a transient failure (five attempts total). HTTP 429 allows two retries. The OpenAI SDK itself is built with `max_retries=0`. |

Native repository tools share `TOOL_OUTPUT_MAX_CHARS` for their result caps:
`glob` defaults to 200 results and `grep` to 100 (both capped at 1,000), grep
excerpts cap at 200 characters, `read_file` caps each numbered response at the
output limit, and `git_diff` truncates with a narrow-by-path notice. Text tools
reject binary/null files and files over 4 MiB; inventories cap at 4 MiB / 50,000
paths, and Git/`rg` subprocesses have a 10-second timeout. `apply_patch` edits
one file per call atomically and never overwrites on a preimage mismatch.

## Usage accounting and tokenizer calibration

| Variable | Default | Purpose |
|---|---|---|
| `TOKENIZER_CALIBRATION` | on (`1`) | Learns chars/token ratios for the approximate tokenizer from provider-reported prompt tokens; stored in `<state>/tokenizer.json`. `0` keeps the fixed chars/4 estimate. |
| `TOKENIZER_<SANITIZED_MODEL_ID>` | *(none)* | Explicit tokenizer spec for one model, e.g. `TOKENIZER_MINIMAXAI_MINIMAX_M3_1_FLASH=hf:some/repo`. |
| `TOKENIZER_MAP` | *(none)* | JSON object of `fnmatch` pattern → tokenizer spec, e.g. `{"qwen/*": "tiktoken:cl100k_base"}`. |
| `TOKENIZER_DEFAULT` | *(none)* | Fallback tokenizer spec for all other models. |

Specs: `tiktoken:<encoding>`, `approx[:chars_per_token]`, `hf:<repo>`,
`file:<path>`. The `hf:`/`file:` forms need the optional `tokenizers` package;
without it they degrade to the approximate tokenizer. Usage counters live in
`<state>/usage.json` and reset automatically at midnight UTC; there are no local
rate-limit variables.

## MCP server configuration and timeouts

| Variable | Default | Purpose |
|---|---|---|
| `MCP_SERVER_COMMAND` | resolved automatically | Path to the `mcp-python-interpreter` console script. Resolution looks only inside the environment running the harness (`sys.prefix`), never `PATH` or another `.venv`. Set it only to override that. |
| `MCP_SERVER_ARGS` | `["--dir", "<workspace>", "--python-path", "<harness interpreter>"]` | JSON list of server arguments. |
| `MCP_STARTUP_TIMEOUT` | `60` | Seconds for the server to become ready. |
| `MCP_CALL_TIMEOUT` | `300` | Seconds for one tool call. A timed-out call is cancelled best-effort. |

## Package installation approval

| Variable | Default | Purpose |
|---|---|---|
| `MCP_INSTALL_APPROVAL` | `ask` | `ask` prompts on the terminal that started the agent; `deny` refuses every install without asking. A session without an interactive terminal denies by default. |
| `UV_COMMAND` | `uv` | Executable name or path used for user-approved runtime package installs. The command must resolve on `PATH` or be an executable path. |

## Optional sandbox configuration

| Variable | Default | Purpose |
|---|---|---|
| `MCP_SANDBOX_COMMAND` | *(empty)* | OS-level launcher (e.g. `bwrap`, `firejail`, `nsjail`) prepended to the MCP server command. |
| `MCP_SANDBOX_ARGS` | *(empty)* | JSON list of launcher arguments, prepended before the server command. |

Note that `workspace/` is **not** a security boundary by itself; see
[tools-and-mcp.md](tools-and-mcp.md#workspace-behaviour-and-limitations).

## Debugging and diagnostics

| Variable | Default | Purpose |
|---|---|---|
| `DEBUG_TOKENS` | `0` | Logs estimated vs. reported usage per request, provider rate-limit headers, and why an eligible compaction reduced nothing. Also settable with `--debug-tokens`. |

## CLI flags (not environment variables)

| Flag | Effect |
|---|---|
| `--provider <name>` | Provider for this run. |
| `--model <id>` | Model for this run (overrides `.env`, persisted per provider). |
| `--list-models` | Print the provider's catalogue and exit. |
| `--list-providers` | Print configured providers and exit. |
| `--debug-tokens` | Enable token logging for this run. |
| `--no-session` | Start empty without reading or writing saved chats. |
| `-c`, `--continue` | Resume the latest saved chat; otherwise startup is fresh. |
| `-s ID`, `--session ID` | Resume a session by ID or unique prefix. |
| `--workspace PATH`, `-C PATH` | Select the target workspace. |
