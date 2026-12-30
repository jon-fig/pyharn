# Providers and models

The harness is vendor-agnostic: a provider is nothing more than a **base URL**,
an **API key** and a **model id** for an OpenAI-compatible endpoint. Model
context/output metadata comes from the cached `models.dev` catalog; rate limits
are handled reactively through provider HTTP 429 responses.

## Built-in presets

| Preset | Default endpoint | Default model |
|---|---|---|
| `groq` | `https://api.groq.com/openai/v1` | `openai/gpt-oss-120b` |
| `nvidia` | `https://integrate.api.nvidia.com/v1` | `deepseek-ai/deepseek-v4.1-flash` |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta/openai/` | `gemini-3.8-flash` |
| `openai` | `https://api.openai.com/v1` | `gpt-4o-mini` |
| `openrouter` | `https://openrouter.ai/api/v1` | `openrouter/auto` |
| `together` | `https://api.together.xyz/v1` | `meta-llama/Llama-3.3-70B-Instruct-Turbo` |
| `deepseek` | `https://api.deepseek.com/v1` | `deepseek-chat` |
| `mistral` | `https://api.mistral.ai/v1` | `mistral-large-latest` |
| `cerebras` | `https://api.cerebras.ai/v1` | `llama3.3-70b` |
| `fireworks` | `https://api.fireworks.ai/inference/v1` | `accounts/fireworks/models/llama-v3p3-70b-instruct` |
| `perplexity` | `https://api.perplexity.ai` | `sonar` |
| `ollama` | `OLLAMA_BASE_URL` (default `http://localhost:11434/v1`) | `OLLAMA_MODEL` |
| `custom` | `AI_BASE_URL` / `CUSTOM_BASE_URL` | `AI_MODEL` / `CUSTOM_MODEL` |

Shorthand aliases exist for convenience (`nim`/`nvidia-nim` → `nvidia`,
`open-router` → `openrouter`, `local` → `ollama`, `openai-compatible` →
`custom`, …). Any other name is accepted as a custom provider; it simply has no
preset defaults.

## Custom providers

A provider name never has to be a preset:

```dotenv
LLM_PROVIDER=myhost
MYHOST_BASE_URL=http://192.168.1.20:8000/v1
MYHOST_API_KEY=not-needed
MYHOST_MODEL=my-model
```

An unknown name resolves from its own prefixed variables (upper-cased, with
non-alphanumerics replaced by `_`). Endpoints on `localhost`, `127.0.0.1`, `::1`,
`0.0.0.0` or a `*.local` host are treated as local: they are allowed to run
without a real API key.

## Resolution precedence

For a provider called `NAME`, each of the three values comes from the first
source that has one:

1. `NAME_BASE_URL` / `NAME_API_KEY` / `NAME_MODEL` (provider-specific)
2. `AI_BASE_URL` / `AI_API_KEY` / `AI_MODEL` (the active provider's values;
   legacy `LLM_BASE_URL`, `LLM_API_KEY`, `OPENAI_API_KEY`, `LLM_MODEL` spellings
   are also read)
3. the preset in `PRESETS` (known providers only)

The generic `AI_*` block belongs to the provider named by `LLM_PROVIDER`, and it
is also the fallback when the configured provider is local or the name is
custom. That prevents switching from NVIDIA to Groq from sending the NVIDIA key
and model to Groq: instead you get a clear "not configured" error.

Notes:

- Ollama deliberately never inherits a remote `AI_API_KEY` just because one is
  present; it always uses the placeholder `"local"`.
- A legacy `OPENAI_API_KEY=gsk_…` value is still accepted as a Groq key, and a
  Groq key mistakenly pointed at the `openai` preset produces an explicit error
  instead of a 401 from the wrong host.
- Gemini uses `GEMINI_API_KEY` (also respecting the generic `AI_API_KEY`
  fallback when Gemini is the active provider). `GEMINI_BASE_URL` and
  `GEMINI_MODEL` can override the preset endpoint and default model.
- Switching providers with `--provider` or `/provider` keeps the conversation;
  the next turn simply uses the new endpoint. Each provider remembers its own
  active model in `<state>/models.json` (the external per-workspace state directory).

## Model selection and discovery

- `/models` shows the active provider/model, resolved context/output limits,
  capabilities/cost when present, and cache status/age (`fresh` / `stale` /
  `missing`). `/models refresh` forces a cache refresh and reports failure cleanly.
- `/model` shows the active model, context budget and today's usage.
- `/model list` (or `--list-models`) calls the provider's OpenAI-compatible
  `GET /models` endpoint. Discovery works for any provider without a bundled
  table. The list is fetched on demand (bounded by `MODEL_DISCOVERY_TIMEOUT`,
  default 20 s) and remembered for the session, so `/model 7` works without
  retyping a long vendor id.
- `/model <id|#>` switches the model.

Caveat: a catalogue can advertise models the key cannot actually call;
`/model <id>` is the source of truth.

## Request budgets

A request is bounded by the model's **context window** and optional explicit
output override, resolved per provider **and** model (`src/models.py`):

- **context window** — catalog `limit.context`, or an explicit override;
- **maximum input** — the context window for local sizing and compaction;
- **maximum output** — omitted unless explicitly configured.

Precedence for each value:

```
MODEL_<TAG>_*  >  NAME_* (provider prefix)  >  models.dev catalog  >  globals
```

`<TAG>` is the model id upper-cased with non-alphanumerics replaced by `_`
(`minimaxai/minimax-m3.1-flash` → `MINIMAXAI_MINIMAX_M3_1_FLASH`). The
provider prefix follows the same rule as the connection variables
(`NVIDIA_MAX_OUTPUT_TOKENS`, `GEMINI_CONTEXT_WINDOW`, …). A plain
`MODEL_CONTEXT_WINDOW` global is also read.

The model context window drives compaction. Rate limits are not configured
locally: no TPM/RPM/RPD presets, proactive sleep or local quota guard. Provider
429 responses with `Retry-After` are handled reactively.

## `models.dev` catalog

Model metadata is loaded from `https://models.dev/api.json` (overridable with
`MODELS_DEV_URL`) and cached atomically at
`${XDG_DATA_HOME:-~/.local/share}/pyharn/models-dev-cache.json` (overridable with
`PYHARN_MODELS_DEV_CACHE` or `MODELS_DEV_CACHE_FILE`). The 24-hour TTL means a
fresh cache loads without network access. A missing or stale cache is refreshed
with `MODELS_DEV_TIMEOUT` (default 8 s); failures use stale data when available,
or report unknown metadata when no cache exists, without blocking startup.

Provider aliases map to catalog keys (`gemini`/`google` → `google`, `groq` →
`groq`, `openai` → `openai`, `together` → `togetherai`, `fireworks` →
`fireworks-ai`, and so on). Local Ollama/LM Studio/vLLM and custom providers are
not mapped; unknown models have unknown limits and skip proactive auto-compaction
unless an absolute threshold is configured. Context overflow errors still compact
once and retry once. Parsed fields are `limit.context`, `limit.input`,
`limit.output`, reasoning/tool-call/attachment/structured flags, modalities, and
cost data; parsing is defensive so minor upstream schema changes do not crash.

## Request-format compatibility

- The OpenAI SDK is built with `max_retries=0`, so retries are made visibly in
  the agent loop instead of inside the SDK (see
  [token budget](token-budget-and-compaction.md)).
- Some providers return a tool call as ordinary text instead of the native
  `tool_calls` field. Two text protocols are recognised: a bare JSON object
  (`{"name", "arguments"}` or `{"tool"/"function", "parameters"}`), and the
  MiniMax XML-ish serialization degraded into literal text with its token-noise
  string. Prose replies are never rewritten; a malformed or truncated text call
  fails the turn instead of executing half a call.
- Providers differ in how they report usage (`prompt_tokens` vs
  `input_tokens`, nested details objects); `src/usage_report.py` normalises all
  of them into one value. Missing fields stay `None` and are never invented.
- Gemini's multi-turn tool calling requires `extra_content.google.thought_signature`
  on assistant `tool_calls`. The harness preserves `extra_content` verbatim in
  session history, compaction and outgoing requests; providers that omit it get
  no extra field.

## Limitations

- Model discovery lists what a provider advertises, not what the key can call.
- Unknown models and providers without catalog metadata have no proactive
  auto-compaction; reactive context/429 handling still applies.
- A model that hangs without sending response bytes cannot be distinguished
  from a slow one; the harness waits up to `LLM_TIMEOUT` (default 60 s).
- Tool calls written as prose rather than JSON or a recognised text protocol
  are not executed.

For the complete variable list see
[configuration.md](configuration.md).
