"""Provider request preparation, retries and usage diagnostics.

The agent loop calls :func:`request_completion` for one model request. This
module owns the outbound payload, no-tools fallback flattening, reactive retry
behavior for context overflow, 429 and transient failures, and usage recording.
"""

from __future__ import annotations

import math
import random
import re
import time
from email.utils import parsedate_to_datetime

from openai import APIConnectionError

from src import config, context_view, providers, tokenization, usage
from src.budget import build_payload, compact_history, maybe_auto_compact
from src.config import LLM_MAX_RETRIES
from src.tool_parsing import _message_dict
from src.usage_report import TokenUsage


class BudgetExceeded(RuntimeError):
    """The conversation cannot be sent without the provider rejecting it."""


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


_DURATION = re.compile(r"(?:(\d+)m)?([\d.]+)s")
MAX_RETRY_WAIT_SECONDS = 60.0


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
                return min(seconds, MAX_RETRY_WAIT_SECONDS)
            hints.append(seconds)
    return min(max(hints, default=fallback), MAX_RETRY_WAIT_SECONDS)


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


def _agent_attr(name: str, default):
    """Returns a patchable attribute from src.agent when available.

    Existing tests patch helpers on the public agent module; routing these calls
    through that module keeps the split transparent to those tests.
    """
    try:
        from src import agent as agent_module

        return getattr(agent_module, name, default)
    except Exception:  # pragma: no cover - defensive during partial imports
        return default


def _request_completion(
    client,
    provider,
    model_name,
    system_prompt,
    messages,
    tool_schemas,
    budget,
    allow_tools=True,
):
    """Calls the provider once, handling reactive provider errors.

    413 or a context-length error compacts history once and retries once. 429
    waits for the provider's retry hint. 5xx and transport errors use bounded
    backoff. The client is built with max_retries=0 so these decisions are made
    here, visibly, instead of inside the SDK.
    """
    model_key = f"{provider}:{model_name}"
    maybe_auto_compact_fn = _agent_attr("maybe_auto_compact", maybe_auto_compact)
    prepare_payload_fn = _agent_attr("_prepare_payload", _prepare_payload)
    compact_history_fn = _agent_attr("compact_history", compact_history)
    max_retries_setting = _agent_attr("LLM_MAX_RETRIES", LLM_MAX_RETRIES)

    # Automatic compaction is a request-path decision: it must see the system
    # prompt, the tool schemas and the whole history before it can know whether
    # the next request is expensive.
    measured_tokens = None
    if config.AUTO_COMPACT and (budget.context_window or config.AUTO_COMPACT_THRESHOLD > 1):
        compaction = maybe_auto_compact_fn(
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

    payload, approx, fits, use_tools = prepare_payload_fn(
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
        output_limit = budget.max_output_tokens if budget.max_output_tokens is not None else "provider default"
        raise BudgetExceeded(
            f"the complete request needs ~{approx} input tokens but the budget is "
            f"{budget.max_input_tokens} (context "
            f"{budget.context_window or 'unknown'}, max output "
            f"{output_limit}); auto-compaction could not reduce it "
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
                messages[:] = compact_history_fn(
                    system_prompt, messages, tool_schemas, budget, model_id=model_name,
                    provider=provider, allow_tools=use_tools, target_tokens=1, keep_tokens=0,
                ).messages
                payload, approx, fits, use_tools = prepare_payload_fn(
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
                maximum = max_retries_setting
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
