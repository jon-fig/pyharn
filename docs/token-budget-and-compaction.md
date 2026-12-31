# pyharn token budget and compaction

Every agent iteration resends the whole conversation, so the cost of a turn
grows with the square of the iteration count. The harness bounds that growth at
the points that matter: the tool surface, the system prompt, tool output,
history, and the request itself.

## Three different things called "tokens"

The harness deliberately keeps these apart:

1. **Estimate** — made locally before a request is sent. Always carries
   provenance (exact tokenizer vs. approximate fallback).
2. **Reported usage** — what the provider returned in `response.usage`. This is
   what history accounting prefers.
3. **Context budget** — the model's context window from the cached `models.dev`
   catalog or an explicit environment override.

An estimate is never presented as provider-reported usage.

## Context window vs. input/output limits

- The **context window** is the model's total capacity (input + reserved
  output together).
- Context metadata comes from the cached `models.dev` catalog. A known context
  window informs compaction; an unknown model has no guessed input ceiling and
  skips proactive auto-compaction.
- `max_tokens` is omitted unless `MAX_OUTPUT_TOKENS` (or a provider/model
  override) is explicitly set.

## Token estimation and tokenizer selection

`src/tokenization.py` resolves the best tokenizer for the active model, in this
order:

1. An explicit per-model variable: `TOKENIZER_<SANITIZED_MODEL_ID>` (e.g.
   `TOKENIZER_MINIMAXAI_MINIMAX_M3_1_FLASH`).
2. `TOKENIZER_MAP` — a JSON object of `fnmatch` pattern → spec, e.g.
   `{"qwen/*": "tiktoken:cl100k_base"}`.
3. `TOKENIZER_DEFAULT`.
4. A known OpenAI model family, matched by regex on the model id: `gpt-oss` →
   `o200k_harmony`, `gpt-4o`/`gpt-4.1`/`gpt-5`/`o1…` → `o200k_base`,
   `gpt-4`/`gpt-3.5`/embeddings → `cl100k_base`, codex models → `p50k_base`.
5. The approximate fallback: `characters / 4`, rounded up.

A spec can be `tiktoken:<encoding>`, `approx[:chars_per_token]`, `hf:<repo>` or
`file:<tokenizer.json>`. The `hf:`/`file:` forms need the optional `tokenizers`
package; without it they degrade to the approximate tokenizer instead of
failing. Only a *string* counted with an exact tokenizer is reported as exact;
any structured payload (chat messages) is always labelled approximate because
chat framing is not represented by a raw tokenizer count.

### Calibration

Models without a compatible tokenizer start from chars/4 and **self-calibrate**:
after each response the observed characters-per-reported-input-token ratio is
clamped to [1.5, 8.0], smoothed (`TOKENIZER_CALIBRATION` smoothing factor 0.5)
and persisted per provider/model in `<state>/tokenizer.json`. One odd response
cannot skew later estimates, and a later process starts from the learned value
instead of 4.0. Only the approximate tokenizer is re-based; an exact one
already agrees with the provider. `TOKENIZER_CALIBRATION=0` keeps the fixed
ratio.

## Tool-output truncation

`src/mcp_client.py` is the single point where tool output enters history. Output
longer than `TOOL_OUTPUT_MAX_CHARS` (default 32,000 **characters**) is
middle-truncated: the head (column names, top of output) and the tail
(traceback, last rows) are kept, the middle is dropped, and the notice names how
many characters were omitted. A truncated JSON document is explicitly marked as
no longer valid JSON, so the model cannot mistake the fragment for a complete
result.

Native repository tools enforce the same `TOOL_OUTPUT_MAX_CHARS` character cap
themselves and append explicit truncation notices: `glob`/`grep` include an
omitted-result count, grep excerpts clip long lines at 200 characters, ranged
`read_file` reports whether output was clipped and the next `start_line`, and
`git_diff` tells the model to narrow by `path`.

Characters and tokens are different units: 32,000 characters is roughly 8,000
tokens of English prose, fewer for code/JSON, more for non-Latin scripts. The
character cap is applied where output is produced; the token cost is only known
as part of the request estimate.

## `/context` visibility

`/context` prints a local token estimate for each request block — static system
prompt, tool schemas, `AGENTS.md`, conversation history and tool outputs — using
the active model's tokenizer/calibration. After the first provider response it
also shows the latest reported usage, including cached-prompt fields when the
provider supplies them (OpenAI-style `cached_tokens`, DeepSeek
`prompt_cache_hit_tokens`, or `cache_read_input_tokens`). Estimates remain
labelled as estimates and are never mixed into reported usage or daily
accounting.

`/context save [PATH]` atomically writes the exact last outgoing request body
(default `<state>/context.json`) with `Authorization`, API-key/auth-token dict
keys and credential-looking inline values redacted, and configured secret values
from the environment replaced. The payload kept in memory is never mutated.

## Conversation history management

Compaction prices the **complete request** (system prompt including workspace
rules, tool schemas and history). With `AUTO_COMPACT=auto` it triggers above
85% of the known context window (891,289 tokens for 1,048,576 context).
`AUTO_COMPACT_THRESHOLD` overrides this with a ratio or absolute token count.
Unknown models skip proactive compaction unless given an absolute threshold;
env overrides win over catalog values.
`AUTO_COMPACT_TARGET` defaults to 65%; manual compaction of an unknown window
uses the measured request size as its basis.

The recent suffix has a keep budget of 25% of the input window, up to 16,384
tokens. Tool calls and replies stay together. Oldest unprotected tool exchanges
are shortened first: long string arguments retain 160 characters and results
retain the first line and original size (errors retain up to 240 characters).
Only edits saving at least four estimated tokens are applied. System text,
schemas, user messages and assistant prose are preserved. If these or recent
messages prevent reaching the target, the result reports that limitation.
Under threshold the ordinary tools-enabled request replays history verbatim.

`/compact [target_tokens]` uses the same policy on demand, including when
`AUTO_COMPACT=off`. The optional positive integer replaces the default target.
The command reports estimated tokens before, after and saved.

## Request sizing and pre-flight checks

If the request still exceeds its hard limit, the agent prices a plain-text
copy without tools. If that also exceeds the budget it refuses the request.

Before the request is sent:

- **Size check** — estimated input must be within the known context window;
  otherwise `BudgetExceeded`. Unknown models defer to reactive provider errors.
- No local rate-limit guard, proactive sleep or generation-cap adjustment is
  made from provider headers. Rate limits are handled reactively on HTTP 429.

## HTTP responses

- Context-length rejection (including HTTP 413): shorten tool history once and
  retry once, even with proactive compaction disabled. A second overflow fails.
- HTTP 429: at most three attempts, honoring `Retry-After` or reset durations.
- HTTP 500/502/503/504 and connection/timeouts: `LLM_MAX_RETRIES` retries (five attempts by default), with
  exponential backoff (1 second doubling plus jitter, capped at 20 seconds) or
  the provider's `Retry-After`. Provider wait hints, including 429 resets, are capped at 60 seconds. Ctrl-C stops immediately. Ordinary client errors
  propagate; a rejected tool transcript gets one flattened plain-text fallback.
- The OpenAI SDK has a numeric timeout (`LLM_TIMEOUT`, default 60 seconds) and
  `max_retries=0`; pyharn owns the retries.

## Output and daily limits

- `finish_reason=length` on a final answer: the answer is returned with a
  visible `[Answer truncated at the model's N-token output limit…]` marker.
- `finish_reason=length` while composing a tool call: the call is **not**
  executed (half a `write_file` body would replace a good file) and the turn
  reports the problem.
- `MAX_ITERATIONS` (default 25) caps model calls per user turn;
  `MAX_TOOL_CALLS_PER_TURN` (default 40) separately caps tool executions, since
  one model call can request many.
- Reaching either cap forces a final no-tools response with an appended note
  requiring an honest report of what completed vs. what remains undone, stating
  that no further tools execute and never claiming a file was modified unless a
  write/patch succeeded. A CLI notice names the reached limit.
- `TOOL_OUTPUT_MAX_CHARS` defaults to 32,000 so normal source files and READMEs
  can be read in one call without artificial chunking.

## Daily usage accounting

`src/usage.py` counts requests and tokens per provider/model per day in
`<state>/usage.json`, keyed by UTC date. Two kinds of tokens are stored
**separately**:

- **reported** — accumulated from `response.usage`;
- **estimated** — the local estimate, used only when the provider returned no
  usable total, never double-counted.

There is no local daily quota guard. The counters are local visibility only:
they are not billing, and rate limits stay with the provider. `/model` reports
today's usage with the same reported/estimated distinction (`usage.describe`).
