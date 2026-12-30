"""Per-provider model selection and request context budget.

Model limits come from the cached models.dev catalog in ``src/model_catalog.py``
and explicit environment overrides. Rate limits are not bundled: providers are
handled reactively through their HTTP 429/Retry-After responses.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

from src import config, model_catalog, providers


@dataclass(frozen=True)
class RequestBudget:
    """Context ceiling and explicit generation override for one request."""

    model_id: str
    provider: str
    context_window: int | None
    max_input_tokens: int | None
    max_output_tokens: int | None
    source: str = "default"

    def describe(self) -> str:
        context = f"{self.context_window:,} ctx" if self.context_window else "context unknown"
        output = f"output <= {self.max_output_tokens:,}" if self.max_output_tokens else "provider default output"
        return f"{context} | {output}"


# Runtime overrides for this process only; the persisted copy is models.json.
_override: dict[str, str] = {}


def _provider(provider: str | None) -> str:
    return providers.normalize(provider or config.LLM_PROVIDER)


def _read_state() -> dict[str, str]:
    try:
        data = json.loads(config.MODEL_STATE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(key): str(value) for key, value in data.items() if value}


def _write_state(state: dict[str, str]) -> None:
    config.MODEL_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = config.MODEL_STATE_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, config.MODEL_STATE_FILE)


def resolve(name: str, provider: str | None = None) -> str:
    """Validates and returns a model id; model aliases are no longer bundled."""
    cleaned = (name or "").strip()
    if not cleaned:
        raise ValueError("no model name given")
    return cleaned


def active(provider: str | None = None) -> str:
    """The model this provider would use right now."""
    key = _provider(provider)
    if _override.get(key):
        return _override[key]

    saved = _read_state().get(key)
    if saved:
        return saved
    return providers.resolve(key).default_model


def set_active(name: str, provider: str | None = None) -> str:
    """Persists the choice per provider, so switching does not clobber the other."""
    key = _provider(provider)
    model_id = resolve(name, key)
    state = _read_state()
    state[key] = model_id
    _write_state(state)
    _override[key] = model_id
    return model_id


def _env_int(*names: str) -> int | None:
    """First non-blank, integer-valued environment variable in ``names``."""
    for name in names:
        raw = os.getenv(name)
        if raw is None or not raw.strip():
            continue
        try:
            return int(float(raw))
        except ValueError:
            continue
    return None


def _model_tag(model_id: str) -> str:
    """``minimaxai/minimax-m3.1-flash`` -> ``MINIMAXAI_MINIMAX_M3_1_FLASH``."""
    return re.sub(r"[^A-Z0-9]+", "_", model_id.upper()).strip("_")


def request_budget(model_id: str, provider: str | None = None) -> RequestBudget:
    """Builds the context budget, honoring explicit env overrides over catalog data."""
    key = _provider(provider)
    local = providers.is_local(key)
    prefix = providers.env_prefix(key)
    tag = _model_tag(model_id)
    metadata = model_catalog.model_metadata(model_id, key)

    max_output = _env_int(
        f"MODEL_{tag}_MAX_OUTPUT_TOKENS",
        f"{prefix}_MAX_OUTPUT_TOKENS",
    )
    if max_output is None:
        max_output = config.MAX_OUTPUT_TOKENS
    if max_output is not None and max_output < 1:
        raise ValueError("max output tokens must be positive")

    context = _env_int(
        f"MODEL_{tag}_CONTEXT_WINDOW",
        f"{prefix}_CONTEXT_WINDOW",
        "MODEL_CONTEXT_WINDOW",
    )
    if context is None and metadata is not None:
        context = metadata.context
    if context is not None:
        context = max(context, 1)

    overridden = any(
        _env_int(name) is not None
        for name in (
            f"MODEL_{tag}_MAX_OUTPUT_TOKENS",
            f"MODEL_{tag}_CONTEXT_WINDOW",
            f"{prefix}_MAX_OUTPUT_TOKENS",
            f"{prefix}_CONTEXT_WINDOW",
            "MODEL_CONTEXT_WINDOW",
        )
    ) or config.MAX_OUTPUT_TOKENS is not None
    if overridden:
        source = "environment"
    elif metadata is not None and metadata.context is not None:
        source = "catalog"
    elif local:
        source = "local"
    else:
        source = "default"

    return RequestBudget(
        model_id=model_id,
        provider=key,
        context_window=context,
        max_input_tokens=context,
        max_output_tokens=max_output,
        source=source,
    )


def resolved_output_limit(
    model_id: str, provider: str | None = None, *, metadata: model_catalog.ModelMetadata | None = None
) -> int | None:
    """Output limit for display: explicit override wins over catalog metadata."""
    budget = request_budget(model_id, provider)
    if budget.max_output_tokens is not None:
        return budget.max_output_tokens
    if metadata is None:
        metadata = model_catalog.model_metadata(model_id, provider)
    return metadata.output if metadata is not None else None


def describe_active(provider: str | None = None) -> str:
    key = _provider(provider)
    model_id = active(key)
    try:
        endpoint = providers.resolve(key)
        where = f"{endpoint.label} ({endpoint.base_url})"
    except ValueError:
        where = key

    budget = request_budget(model_id, key)
    source = f" [{budget.source}]" if budget.source != "catalog" else ""
    return (
        f"[Model] Active -> {model_id} on {where}\n"
        f"        {budget.describe()}{source}"
    )
