"""Provider request preparation, retries and usage diagnostics.

The agent loop calls :func:`request_completion` for one model request. This
module owns the outbound payload, no-tools fallback flattening, reactive retry
behavior for context overflow, 429 and transient failures, and usage recording.
"""

from __future__ import annotations

import copy
import math
import random
import re
import time
from email.utils import parsedate_to_datetime
from types import SimpleNamespace

from openai import APIConnectionError

from src import config, context_view, providers, tokenization, usage
from src.budget import build_payload, compact_history, maybe_auto_compact
from src.config import LLM_MAX_RETRIES
from src.events import (
    Status,
    TextDelta,
    ThinkingDelta,
    ThinkingDone,
    TurnCancelled,
    UsageUpdated,
)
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
    """Returns (response, headers); headers provide usage diagnostics when available.

    For streaming requests the SDK's raw response wrapper still exposes the
    HTTP headers and ``parse()`` returns the chunk iterator, so one helper covers
    both streaming and non-streaming calls.
    """
    completions = client.chat.completions
    raw_client = getattr(completions, "with_raw_response", None)
    if raw_client is None:
        return completions.create(**kwargs), None
    raw = raw_client.create(**kwargs)
    return raw.parse(), getattr(raw, "headers", None)


def _field(obj, name, default=None):
    """Reads ``name`` from a mapping or an SDK object."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _emit(on_event, event) -> None:
    if on_event is not None:
        on_event(event)


def _status(on_event, message: str, turn_id: str = "") -> None:
    if on_event is not None:
        on_event(Status(message=message, turn_id=turn_id))
    else:
        print(message)


def _wait_seconds(seconds: float, cancel_event) -> None:
    """Waits for a retry backoff, waking immediately on cancellation."""
    if cancel_event is None:
        time.sleep(seconds)
        return
    if cancel_event.wait(seconds):
        raise TurnCancelled("turn cancelled during retry wait")


def _looks_like_stream(response) -> bool:
    """True for an SDK chunk stream, false for a plain response/mock object."""
    if response is None or hasattr(response, "choices"):
        return False
    return hasattr(response, "__iter__") and not isinstance(
        response, (str, bytes, bytearray, dict)
    )


def _close_stream(stream) -> None:
    close = getattr(stream, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


_THINKING_FIELDS = ("reasoning_content", "reasoning", "thought")


def _thinking_piece(value) -> str:
    """Reads reasoning text defensively from a string, dict or list."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        parts = []
        for key in ("text", "content", "reasoning", "reasoning_content", "thought"):
            if key in value:
                part = _thinking_piece(value[key])
                if part:
                    parts.append(part)
        return "".join(parts)
    if isinstance(value, (list, tuple)):
        return "".join(_thinking_piece(item) for item in value)
    return ""


def _extra_content_thinking(value) -> str:
    """Reads thought text nested in provider extra_content, never signatures."""
    if isinstance(value, dict):
        parts: list[str] = []
        for key, item in value.items():
            if key in ("thought_signature", "thoughtSignature"):
                continue
            if key in _THINKING_FIELDS:
                part = _thinking_piece(item)
                if part:
                    parts.append(part)
            elif isinstance(item, (dict, list, tuple)):
                parts.append(_extra_content_thinking(item))
        return "".join(parts)
    if isinstance(value, (list, tuple)):
        return "".join(_extra_content_thinking(item) for item in value)
    return ""


def _clean_extra_content(value):
    """Removes thinking text from stored metadata while keeping signatures."""
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            if key in _THINKING_FIELDS:
                continue
            cleaned[key] = _clean_extra_content(item)
        return cleaned
    if isinstance(value, list):
        return [_clean_extra_content(item) for item in value]
    return value


def _extract_thinking(obj) -> str:
    if obj is None:
        return ""
    for field_name in _THINKING_FIELDS:
        value = _field(obj, field_name)
        if value is None:
            continue
        piece = _thinking_piece(value)
        if piece:
            return piece
    extra = _field(obj, "extra_content")
    if extra is not None:
        return _extra_content_thinking(extra)
    return ""


def _thinking_events_enabled() -> bool:
    return bool(getattr(config, "SHOW_THINKING", True))


def _text_piece(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            else:
                part = _field(item, "text")
                if isinstance(part, str):
                    parts.append(part)
        return "".join(parts)
    return ""


def _consume_stream(
    stream,
    *,
    on_event=None,
    cancel_event=None,
    turn_id: str = "",
    iteration: int = 1,
):
    """Assembles one streamed completion into a non-stream-shaped response."""
    content_parts: list[str] = []
    thinking_parts: list[str] = []
    thinking_enabled = _thinking_events_enabled()
    tool_records: dict[int, dict] = {}
    finish_reason = None
    usage_obj = None
    try:
        if cancel_event is not None and cancel_event.is_set():
            raise TurnCancelled("turn cancelled before streaming started")
        for chunk in stream:
            if cancel_event is not None and cancel_event.is_set():
                raise TurnCancelled("turn cancelled while streaming")
            chunk_usage = _field(chunk, "usage")
            if chunk_usage is not None:
                usage_obj = chunk_usage
            choices = _field(chunk, "choices") or []
            if not choices:
                continue
            choice = choices[0]
            delta = _field(choice, "delta")
            if delta is None:
                delta = _field(choice, "message")
            reasoning = _extract_thinking(delta)
            if reasoning:
                thinking_parts.append(reasoning)
                if thinking_enabled:
                    _emit(
                        on_event,
                        ThinkingDelta(
                            iteration=iteration,
                            text=reasoning,
                            turn_id=turn_id,
                        ),
                    )
            text = _text_piece(_field(delta, "content"))
            if text:
                content_parts.append(text)
                _emit(
                    on_event,
                    TextDelta(iteration=iteration, text=text, turn_id=turn_id),
                )
            delta_calls = _field(delta, "tool_calls") or []
            for position, call in enumerate(delta_calls):
                index = _field(call, "index", position)
                if not isinstance(index, int):
                    index = position
                record = tool_records.setdefault(
                    index,
                    {
                        "id": "",
                        "type": "function",
                        "name": "",
                        "arguments": "",
                        "extra_content": None,
                    },
                )
                call_id = _field(call, "id")
                if call_id:
                    record["id"] = str(call_id)
                call_type = _field(call, "type")
                if call_type:
                    record["type"] = str(call_type)
                function = _field(call, "function")
                if function is not None:
                    name = _field(function, "name")
                    if name:
                        name = str(name)
                        if not record["name"]:
                            record["name"] = name
                        elif not record["name"].endswith(name):
                            record["name"] += name
                    arguments = _field(function, "arguments")
                    if arguments is not None:
                        record["arguments"] += (
                            arguments if isinstance(arguments, str) else str(arguments)
                        )
                if reasoning == "":
                    call_extra = _field(call, "extra_content")
                    if call_extra is not None:
                        call_thinking = _extra_content_thinking(call_extra)
                        if call_thinking:
                            reasoning = call_thinking
                            thinking_parts.append(call_thinking)
                            if thinking_enabled:
                                _emit(
                                    on_event,
                                    ThinkingDelta(
                                        iteration=iteration,
                                        text=call_thinking,
                                        turn_id=turn_id,
                                    ),
                                )
                extra = _field(call, "extra_content")
                if extra is not None:
                    record["extra_content"] = _clean_extra_content(
                        copy.deepcopy(extra)
                    )
            choice_finish = _field(choice, "finish_reason")
            if choice_finish is not None:
                finish_reason = choice_finish
    except BaseException:
        _close_stream(stream)
        raise
    else:
        _close_stream(stream)

    thinking_text = "".join(thinking_parts)
    if thinking_text and thinking_enabled:
        _emit(
            on_event,
            ThinkingDone(iteration=iteration, text=thinking_text, turn_id=turn_id),
        )

    tool_calls = []
    for index in sorted(tool_records):
        record = tool_records[index]
        call = SimpleNamespace(
            id=record["id"],
            type=record["type"],
            function=SimpleNamespace(
                name=record["name"], arguments=record["arguments"]
            ),
        )
        if record["extra_content"] is not None:
            call.extra_content = record["extra_content"]
        tool_calls.append(call)

    message = SimpleNamespace(
        role="assistant",
        content="".join(content_parts),
        tool_calls=tool_calls or None,
    )
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage_obj)


def _emit_nonstream_thinking(
    response,
    *,
    on_event=None,
    turn_id: str = "",
    iteration: int = 1,
) -> None:
    choices = _field(response, "choices") or []
    if not choices:
        return
    message = _field(choices[0], "message")
    thinking = _extract_thinking(message)
    if not thinking:
        for call in _field(message, "tool_calls") or []:
            extra = _field(call, "extra_content")
            if extra is not None:
                thinking = _extra_content_thinking(extra)
                if thinking:
                    break
    if thinking and _thinking_events_enabled():
        _emit(
            on_event,
            ThinkingDelta(iteration=iteration, text=thinking, turn_id=turn_id),
        )
        _emit(
            on_event,
            ThinkingDone(iteration=iteration, text=thinking, turn_id=turn_id),
        )


_THINKING_OPT_INS = {
    "openrouter": {"extra_body": {"reasoning": {"enabled": True}}},
    # Live Gemini OpenAI-compatible endpoint requires this double-nested shape:
    # extra_body={"extra_body": {"google": {"thinking_config": ...}}}.
    "gemini": {
        "extra_body": {
            "extra_body": {
                "google": {"thinking_config": {"include_thoughts": True}}
            }
        }
    },
}


def _thinking_opt_in(provider: str) -> dict:
    if str(getattr(config, "THINKING_REQUEST", "off")).strip().lower() not in (
        "auto", "on", "enabled", "yes", "true", "1"
    ):
        return {}
    return copy.deepcopy(_THINKING_OPT_INS.get(providers.normalize(provider), {}))


def _parameter_rejected(error_text: str, markers: tuple[str, ...]) -> bool:
    """True when a 400 looks like rejection of an optional request field."""
    if any(marker in error_text for marker in markers):
        return True
    excluded = (
        "tool_call",
        "tool choice",
        "tool_use_failed",
        "thought_signature",
        "context_length",
        "maximum context",
        "context length",
        "maximum number of tokens",
        "input token count",
    )
    if any(marker in error_text for marker in excluded):
        return False
    generic = (
        "unknown",
        "unrecognized",
        "unsupported",
        "not supported",
        "not allowed",
        "not permitted",
        "unexpected",
        "extra field",
        "extra fields",
        "invalid",
        "bad request",
        "http 400",
    )
    return any(marker in error_text for marker in generic) or not error_text.strip()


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
        content = message.get("content", "")
        if isinstance(content, list):
            # Plain-text fallback cannot carry image parts; keep readable text.
            from src import attachments as attachments_module

            content = attachments_module.message_text(message)
        flattened.append({"role": clean_role, "content": content})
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
    *,
    on_event=None,
    cancel_event=None,
    turn_id: str = "",
    iteration: int = 1,
):
    """Calls the provider once, handling reactive provider errors.

    413 or a context-length error compacts history once and retries once. 429
    waits for the provider's retry hint. 5xx and transport errors use bounded
    backoff. The client is built with max_retries=0 so these decisions are made
    here, visibly, instead of inside the SDK. With streaming enabled the chunk
    stream is assembled into one response-shaped object so the agent loop is
    identical for streamed and non-streamed providers.
    """
    model_key = f"{provider}:{model_name}"
    maybe_auto_compact_fn = _agent_attr("maybe_auto_compact", maybe_auto_compact)
    prepare_payload_fn = _agent_attr("_prepare_payload", _prepare_payload)
    compact_history_fn = _agent_attr("compact_history", compact_history)
    max_retries_setting = _agent_attr("LLM_MAX_RETRIES", LLM_MAX_RETRIES)

    if cancel_event is not None and cancel_event.is_set():
        raise TurnCancelled("turn cancelled before the request")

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
            _status(
                on_event,
                "[Session] Auto-compacted: "
                f"~{compaction.before_tokens} -> ~{compaction.after_tokens} tokens, "
                f"saved ~{compaction.reduction} ({compaction.percent_reduction:.0f}%), "
                f"target {compaction.target_tokens:.0f} "
                f"{'reached' if compaction.reached_target else 'not reached'}. "
                f"Reason: {compaction.reason}.",
                turn_id,
            )
        elif (
            compaction.eligible
            and compaction.before_tokens > compaction.threshold_tokens
        ):
            # Eligible and over threshold, yet nothing was worth changing: say why,
            # including the protected floor, instead of silently retrying every turn.
            _status(
                on_event,
                f"[Session] Auto-compaction left the request at ~{compaction.after_tokens} "
                f"tokens (floor ~{compaction.floor_tokens}): {compaction.reason}.",
                turn_id,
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

    stream_enabled = bool(getattr(config, "LLM_STREAM", True))
    use_stream_options = stream_enabled
    stream_options_retried = False
    thinking_opt_in = _thinking_opt_in(provider)
    use_thinking_opt_in = bool(thinking_opt_in)
    thinking_opt_in_retried = False
    transient_retries = rate_retries = 0
    shrunk = False
    fallback_retried = False
    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise TurnCancelled("turn cancelled before the request")
        kwargs = {"model": model_name, "messages": payload}
        if budget.max_output_tokens is not None:
            kwargs["max_tokens"] = budget.max_output_tokens
        if use_tools:
            kwargs["tools"] = tool_schemas
            kwargs["tool_choice"] = "auto"
        if stream_enabled:
            kwargs["stream"] = True
            if use_stream_options:
                kwargs["stream_options"] = {"include_usage": True}
        if use_thinking_opt_in:
            for key, value in thinking_opt_in.items():
                kwargs[key] = copy.deepcopy(value)
        # When tools are omitted, tool_choice is omitted too: some strict
        # OpenAI-compatible backends reject tool_choice="none" beside an old
        # tool transcript or with a model that still emits tool syntax.

        try:
            context_view.capture(kwargs)
            response, headers = _create_completion(client, **kwargs)
            if stream_enabled and _looks_like_stream(response):
                response = _consume_stream(
                    response,
                    on_event=on_event,
                    cancel_event=cancel_event,
                    turn_id=turn_id,
                    iteration=iteration,
                )
            else:
                _emit_nonstream_thinking(
                    response,
                    on_event=on_event,
                    turn_id=turn_id,
                    iteration=iteration,
                )
        except Exception as exc:
            if isinstance(exc, TurnCancelled):
                raise
            status = getattr(exc, "status_code", None)
            headers = getattr(getattr(exc, "response", None), "headers", None) or {}
            error_detail = providers.redact_error(exc)
            error_text = error_detail.lower()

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
                _status(
                    on_event,
                    f"[Agent] HTTP {status} context overflow; retry 1/1 now with ~{approx} input tokens.",
                    turn_id,
                )
                continue

            if (
                status == 400
                and use_stream_options
                and not stream_options_retried
                and any(
                    marker in error_text
                    for marker in ("stream_options", "stream options", "include_usage")
                )
            ):
                stream_options_retried = True
                use_stream_options = False
                _status(
                    on_event,
                    "[Agent] HTTP 400; retry 1/1 now without stream_options.",
                    turn_id,
                )
                continue

            if (
                status == 400
                and use_thinking_opt_in
                and not thinking_opt_in_retried
            ):
                thinking_opt_in_retried = True
                use_thinking_opt_in = False
                reason = error_detail.replace("\n", " ").strip()
                if len(reason) > 180:
                    reason = reason[:177] + "…"
                _status(
                    on_event,
                    f"Provider rejected thinking parameter (HTTP 400: {reason}); retrying without it.",
                    turn_id,
                )
                continue

            if status == 400 and _is_tool_use_failure(error_text):
                if use_tools and not fallback_retried:
                    fallback_retried = True
                    use_tools = False
                    payload = _flatten_payload(payload)
                    _status(
                        on_event,
                        "[Agent] HTTP 400; retry 1/1 now "
                        "as a plain-text request without tools.",
                        turn_id,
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
                _status(
                    on_event,
                    f"[Agent] HTTP 429; retry {rate_retries}/{maximum} in {wait:.2f}s.",
                    turn_id,
                )
                _wait_seconds(wait, cancel_event)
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
                _status(
                    on_event,
                    f"[Agent] {label}; retry {transient_retries}/{maximum} in {wait:.2f}s.",
                    turn_id,
                )
                _wait_seconds(wait, cancel_event)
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
            _emit(
                on_event,
                UsageUpdated(
                    input_tokens=token_usage.input,
                    output_tokens=token_usage.output,
                    cached_tokens=token_usage.cached,
                    total_tokens=token_usage.effective_total,
                    estimated_input=approx,
                    turn_id=turn_id,
                ),
            )
            return response
