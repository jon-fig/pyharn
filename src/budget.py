"""
Request measurement, history compaction and automatic context compaction.

Three responsibilities live in this module, deliberately without enforcing a
daily quota:

* **estimation** - delegated to ``src.tokenization`` so it is model-aware;
* **measurement** - prices the *complete* request (system prompt + tool schemas +
  messages) before it is sent;
* **compaction** - collapses older tool exchanges, either to fit the hard budget
  or proactively when the configured threshold is reached.

The agent loop decides whether a measured request fits the known context window;
``src.usage`` only records what was used locally. Estimates are never mistaken
for provider-reported usage, and rate limits stay reactive with the provider.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from src import config, models, tokenization

# A collapsed old call keeps this much of each long string argument (file
# contents, code, patterns) so the model still knows what it did.
ARG_HEAD_CHARS = 160

# Upper bound for the text of a tool error.
SUMMARY_CHARS = 240

# An old tool result keeps its first line
# (a DataFrame header, a row count, a saved path) up to this many characters.
RESULT_FIRST_LINE_CHARS = 120

# A compaction that saves fewer tokens than this is noise: retrying it on every
# iteration would not make the next request meaningfully cheaper.
MIN_REDUCTION_TOKENS = 4


@dataclass(frozen=True)
class RequestMeasurement:
    """The payload to send and the estimate attached to it."""

    payload: list[dict]
    tokens: int
    estimate: tokenization.TokenEstimate
    fits: bool
    includes_tools: bool
    limit: int | None


@dataclass(frozen=True)
class CompactionResult:
    """Outcome of one automatic-compaction decision."""

    messages: list[dict]
    changed: bool
    eligible: bool
    before_tokens: int
    after_tokens: int
    threshold_tokens: int
    target_tokens: int
    before_estimate: tokenization.TokenEstimate
    after_estimate: tokenization.TokenEstimate
    reason: str = ""
    # Measured remainder when compaction exhausts the eligible exchanges.
    floor_tokens: int | None = None
    reached_target: bool = False

    @property
    def reduction(self) -> int:
        return max(self.before_tokens - self.after_tokens, 0)

    @property
    def percent_reduction(self) -> float:
        if self.before_tokens <= 0:
            return 0.0
        return 100.0 * self.reduction / self.before_tokens


def estimate_tokens(
    value: Any,
    model_id: str | None = None,
    provider: str | None = None,
) -> int:
    """Token count for a string or a JSON-serialisable object."""
    return tokenization.estimate_tokens(value, model_id, provider)


def estimate_value(
    value: Any,
    model_id: str | None = None,
    provider: str | None = None,
) -> tokenization.TokenEstimate:
    """Token count plus its provenance (exact tokenizer vs. fallback)."""
    return tokenization.estimate_value(value, model_id, provider)


def _as_dict(message: Any) -> dict:
    """Normalises a message to a dict, including SDK objects that slipped through."""
    if isinstance(message, dict):
        return message

    dump = getattr(message, "model_dump", None)
    if callable(dump):
        try:
            return dump(exclude_none=True)
        except TypeError:
            return dump()

    return {"role": getattr(message, "role", "assistant"), "content": str(message)}


def _tool_calls(message: dict) -> list[dict]:
    """Reads a message's tool calls in a uniform dict shape."""
    calls = []
    for call in message.get("tool_calls") or []:
        if not isinstance(call, dict):
            call = _as_dict(call)
        function = call.get("function")
        if not isinstance(function, dict):
            function = _as_dict(function)
        normalised = {
            "id": call.get("id", ""),
            "type": "function",
            "function": {
                "name": function.get("name", "tool"),
                "arguments": function.get("arguments", "{}"),
            },
        }
        extra = call.get("extra_content")
        if extra is not None:
            normalised["extra_content"] = extra
        calls.append(normalised)
    return calls


def _collapse_arguments(raw: Any) -> str:
    """Keeps the head of long string arguments (file bodies, code) only."""
    if not isinstance(raw, str):
        raw = json.dumps(raw or {}, default=str)

    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return json.dumps({"note": "arguments collapsed"}, ensure_ascii=False)

    if not isinstance(parsed, dict):
        return json.dumps({"note": "arguments collapsed"}, ensure_ascii=False)

    collapsed = {}
    for key, value in parsed.items():
        if isinstance(value, str) and len(value) > ARG_HEAD_CHARS and not value.endswith(" chars collapsed]"):
            omitted = len(value) - ARG_HEAD_CHARS
            collapsed[key] = f"{value[:ARG_HEAD_CHARS]}…[{omitted} chars collapsed]"
        else:
            collapsed[key] = value
    return json.dumps(collapsed, ensure_ascii=False, default=str)


def _is_collapsed(text: str, name: str) -> bool:
    """True when this tool message already *is* a compaction summary.

    Without this check every later compaction would rewrite "ok (3.1 KB)" as
    "ok (0.0 KB omitted)", losing information while saving nothing.
    """
    return text.startswith(f"{name}(...) ->")


def _summarize_outcome(name: str, text: str) -> str:
    """Keep clipped errors or the first result line and its original size."""
    stripped = text.strip()
    if stripped.startswith("Error") or "Traceback (most recent call last)" in stripped[:400]:
        return stripped[:SUMMARY_CHARS] + ("…" if len(stripped) > SUMMARY_CHARS else "")
    if not stripped:
        return f"{name}(...) -> ok (no output)"

    size = len(text) / 1024
    first = next((line.strip() for line in stripped.splitlines() if line.strip()), "")
    if first:
        return f"{name}(...) -> ok ({size:.1f} KB); first line: {first[:RESULT_FIRST_LINE_CHARS]}"
    return f"{name}(...) -> ok ({size:.1f} KB omitted)"


def _collapse_exchange(exchange: list[dict]) -> list[dict]:
    """Shorten one call and its contiguous replies without mutating history."""
    copied = [dict(message) for message in exchange]
    names: dict[str, str] = {}
    message = copied[0]
    calls = _tool_calls(message)
    for call in calls:
        names[call["id"]] = call["function"]["name"]

    message["tool_calls"] = [
        {
            **call,
            "function": {
                "name": call["function"]["name"],
                "arguments": _collapse_arguments(call["function"]["arguments"]),
            },
        }
        for call in calls
    ]

    for message in copied:
        if message.get("role") != "tool":
            continue
        name = names.get(message.get("tool_call_id", ""))
        if name is None:
            continue

        text = str(message.get("content") or "")
        if _is_collapsed(text, name):
            continue
        message["content"] = _summarize_outcome(name, text)

    return copied


def _budget_limit(budget):
    return budget.context_window if isinstance(budget, models.RequestBudget) else budget


def _measure(
    system_prompt: str,
    body: list[dict],
    tool_schemas: list,
    limit: int | None,
    model_id: str | None,
    provider: str | None,
    include_tools: bool,
) -> RequestMeasurement:
    payload = [{"role": "system", "content": system_prompt}] + body
    payload_estimate = tokenization.estimate_value(payload, model_id, provider)

    schema_tokens = 0
    if include_tools:
        schema_tokens = tokenization.estimate_value(
            tool_schemas, model_id, provider
        ).tokens

    tokens = payload_estimate.tokens + schema_tokens
    note = "chat framing estimated"
    if include_tools:
        note = "chat framing and tool schemas estimated"
    combined = tokenization.TokenEstimate(
        tokens=tokens,
        exact=False,
        tokenizer=payload_estimate.tokenizer,
        note=note,
    )
    return RequestMeasurement(
        payload=payload,
        tokens=tokens,
        estimate=combined,
        fits=limit is None or tokens <= limit,
        includes_tools=include_tools,
        limit=limit,
    )


def measure_request(system_prompt, messages, tool_schemas, budget=None,
                    include_tools=True, model_id=None, provider=None):
    body = [_as_dict(message) for message in messages]
    return _measure(system_prompt, body, tool_schemas, _budget_limit(budget),
                    model_id, provider, include_tools)


def _tokens(value, limit):
    return max(1, int(value * limit if value <= 1 else value))


def _shorten_to_target(before, tool_schemas, target, keep_tokens, model_id, provider):
    body = before.payload[1:]
    after = before

    def measure():
        return _measure(before.payload[0]["content"], body, tool_schemas, before.limit,
                        model_id, provider, before.includes_tools)

    # Only a contiguous suffix fits the keep budget. Never split parallel
    # tool replies from their assistant call at the protection boundary.
    boundary = len(body)
    for index in reversed(range(len(body))):
        keep_tokens -= estimate_tokens(body[index], model_id, provider)
        if keep_tokens < 0:
            break
        boundary = index

    # Use local deltas to avoid re-tokenizing a large prefix for each exchange.
    remaining = before.tokens
    for start, message in enumerate(body):
        if start >= boundary:
            break
        if not message.get("tool_calls") or message.get("role") != "assistant":
            continue
        end = start + 1
        while end < len(body) and body[end].get("role") == "tool":
            end += 1
        if end > boundary:
            break
        original = body[start:end]
        collapsed = _collapse_exchange(original)
        saved = (estimate_tokens(original, model_id, provider)
                 - estimate_tokens(collapsed, model_id, provider))
        if saved < MIN_REDUCTION_TOKENS:
            continue
        body[start:end] = collapsed
        remaining -= saved
        if remaining <= target:
            after = measure()
            remaining = after.tokens
            if remaining <= target:
                break
    if remaining > target and body != before.payload[1:]:
        after = measure()
    if after.tokens >= before.tokens:
        return before
    return after


def compact_history(system_prompt, messages, tool_schemas, budget, *, model_id=None,
                    provider=None, allow_tools=True, target_tokens=None, automatic=False,
                    keep_tokens=None):
    """Price the full request; shorten oldest tool exchanges only under pressure."""
    limit = _budget_limit(budget)
    before = measure_request(system_prompt, messages, tool_schemas, budget,
                             allow_tools, model_id, provider)
    # A ratio has no meaning for an unknown window. An absolute override still
    # works there; manual compaction without a target shortens the current body.
    basis = limit or max(1, before.tokens)
    threshold = _tokens(config.AUTO_COMPACT_THRESHOLD, basis)
    target = target_tokens if target_tokens is not None else min(threshold, _tokens(config.AUTO_COMPACT_TARGET, basis))
    if keep_tokens is None:
        keep_tokens = min(16_384, basis // 4)
    after = before
    eligible = not automatic or (config.AUTO_COMPACT and (limit is not None or config.AUTO_COMPACT_THRESHOLD > 1))
    trigger = threshold if automatic else target
    reason = "disabled" if not eligible else "below token threshold"
    if eligible and before.tokens > trigger:
        after = _shorten_to_target(before, tool_schemas, target, keep_tokens, model_id, provider)
        reason = ("token target reached" if after.tokens <= target else
                  "target unreachable with protected prefix, prose and recent history")
    return CompactionResult(
        messages=after.payload[1:], changed=after.tokens < before.tokens, eligible=eligible,
        before_tokens=before.tokens, after_tokens=after.tokens,
        threshold_tokens=threshold, target_tokens=target,
        before_estimate=before.estimate, after_estimate=after.estimate, reason=reason,
        floor_tokens=after.tokens if eligible and before.tokens > trigger and after.tokens > target else None,
        reached_target=after.tokens <= target,
    )


def maybe_auto_compact(system_prompt, messages, tool_schemas, budget, **kwargs):
    return compact_history(system_prompt, messages, tool_schemas, budget, automatic=True, **kwargs)


def build_payload(system_prompt, messages, tool_schemas, budget=None,
                  include_tools=True, model_id=None, provider=None):
    measured = measure_request(system_prompt, messages, tool_schemas, budget,
                               include_tools, model_id, provider)
    return measured.payload, measured.tokens, measured.fits
