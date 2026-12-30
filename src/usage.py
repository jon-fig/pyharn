"""Per-provider/model daily usage accounting.

Two kinds of token data are stored separately:

* **reported** - what the provider returned in ``response.usage``;
* **estimated** - the local estimate, used only when the provider returned no
  usable total.

Reported usage is preferred and estimates never double-count a response.
Counters live in ``<state>/usage.json`` keyed by UTC date and
``provider:model``. They are local accounting, not a billing or rate-limit
system; rate limits stay reactive through provider HTTP 429 responses.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

from src import config, providers
from src.usage_report import TokenUsage


@dataclass(frozen=True)
class UsageTotals:
    """Today's counters, separating exact reported values from estimates."""

    reported_requests: int = 0
    estimated_requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    estimated_tokens: int = 0

    @property
    def requests(self) -> int:
        return self.reported_requests + self.estimated_requests

    @property
    def tokens(self) -> int:
        return self.total_tokens + self.estimated_tokens


def _today() -> str:
    """UTC date, matching providers that reset counters at midnight UTC."""
    return time.strftime("%Y-%m-%d", time.gmtime())


def _key(model_id: str, provider: str | None = None) -> str:
    name = providers.normalize(provider or config.LLM_PROVIDER)
    return f"{name}:{model_id}"


def _read() -> dict:
    """Counters for today only; anything else is treated as empty."""
    try:
        data = json.loads(config.USAGE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("date") != _today():
        return {}
    entries = data.get("models")
    return entries if isinstance(entries, dict) else {}


def _write(entries: dict) -> None:
    try:
        config.USAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
        temporary = config.USAGE_FILE.with_suffix(".tmp")
        temporary.write_text(
            json.dumps({"date": _today(), "models": entries}, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, config.USAGE_FILE)
    except OSError:
        # Accounting is best-effort: a read-only state directory must not break a turn.
        pass


def _int(entry: dict, key: str, default: int = 0) -> int:
    try:
        return int(entry.get(key, default))
    except (TypeError, ValueError):
        return default


def _totals_from_entry(entry: dict) -> UsageTotals:
    """Reads both the current schema and the older ``requests``/``tokens`` one."""
    input_tokens = _int(entry, "input_tokens")
    output_tokens = _int(entry, "output_tokens")
    total_tokens = _int(entry, "total_tokens", -1)
    if total_tokens < 0:
        # Versions before reported/estimated separation stored one total.
        total_tokens = _int(entry, "tokens", input_tokens + output_tokens)

    reported_requests = _int(entry, "reported_requests", _int(entry, "requests"))
    return UsageTotals(
        reported_requests=reported_requests,
        estimated_requests=_int(entry, "estimated_requests"),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        cached_tokens=_int(entry, "cached_tokens"),
        reasoning_tokens=_int(entry, "reasoning_tokens"),
        estimated_tokens=_int(entry, "estimated_tokens"),
    )


def totals(model_id: str, provider: str | None = None) -> UsageTotals:
    """Today's usage for one provider/model pair."""
    entry = _read().get(_key(model_id, provider)) or {}
    return _totals_from_entry(entry if isinstance(entry, dict) else {})


def record(
    model_id: str,
    token_usage: TokenUsage | None = None,
    provider: str | None = None,
    estimated_tokens: int = 0,
) -> None:
    """Adds one request to today's counters.

    Reported values are accumulated as reported. A request without a usable
    reported total contributes its local estimate instead, in a separate field,
    so the two are never confused or double-counted.
    """
    token_usage = token_usage or TokenUsage()
    entries = _read()
    key = _key(model_id, provider)
    entry = entries.get(key) or {}
    if not isinstance(entry, dict):
        entry = {}
    summary = _totals_from_entry(entry)

    input_tokens = summary.input_tokens + (token_usage.input or 0)
    output_tokens = summary.output_tokens + (token_usage.output or 0)
    cached_tokens = summary.cached_tokens + (token_usage.cached or 0)
    reasoning_tokens = summary.reasoning_tokens + (token_usage.reasoning or 0)

    reported_total = token_usage.effective_total
    if reported_total is not None:
        reported_requests = summary.reported_requests + 1
        estimated_requests = summary.estimated_requests
        total_tokens = summary.total_tokens + reported_total
        estimated = summary.estimated_tokens
    else:
        reported_requests = summary.reported_requests
        estimated_requests = summary.estimated_requests + 1
        total_tokens = summary.total_tokens
        estimated = summary.estimated_tokens + max(int(estimated_tokens or 0), 0)

    entry.update(
        {
            "reported_requests": reported_requests,
            "estimated_requests": estimated_requests,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "cached_tokens": cached_tokens,
            "reasoning_tokens": reasoning_tokens,
            "estimated_tokens": estimated,
        }
    )
    # Mirror the summary for older readers. New readers prefer the fields above.
    entry["requests"] = reported_requests + estimated_requests
    entry["tokens"] = total_tokens + estimated
    entries[key] = entry
    _write(entries)


def describe(model_id: str, provider: str | None = None) -> str:
    """One line for /model: today's requests and tokens."""
    summary = totals(model_id, provider)
    return (
        f"today: {summary.requests:,} requests "
        f"({summary.reported_requests:,} reported, "
        f"{summary.estimated_requests:,} estimated), "
        f"{summary.tokens:,} tokens "
        f"({summary.total_tokens:,} reported + "
        f"{summary.estimated_tokens:,} estimated)"
    )
