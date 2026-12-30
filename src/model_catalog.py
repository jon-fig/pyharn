"""Cached, offline-safe model metadata from models.dev.

The catalog is shared across workspaces at
``${XDG_DATA_HOME:-~/.local/share}/pyharn/models-dev-cache.json`` (or the
``PYHARN_MODELS_DEV_CACHE`` / ``MODELS_DEV_CACHE_FILE`` override). A fresh cache
is read directly; a missing or older-than-24h cache is refreshed with a short
HTTP timeout. Network failures fall back to stale data when available, otherwise
models are reported as unknown so startup never crashes or blocks on the network.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src import config

CACHE_TTL_SECONDS = 24 * 60 * 60
# Avoid retrying a failed automatic fetch on every model lookup in one process.
FAILURE_RETRY_SECONDS = 60.0

# pyharn provider name (and common aliases) -> models.dev provider key.
PROVIDER_ALIASES: dict[str, str] = {
    "gemini": "google",
    "google": "google",
    "groq": "groq",
    "openai": "openai",
    "nvidia": "nvidia",
    "nvidia-nim": "nvidia",
    "openrouter": "openrouter",
    "together": "togetherai",
    "togetherai": "togetherai",
    "deepseek": "deepseek",
    "mistral": "mistral",
    "cerebras": "cerebras",
    "fireworks": "fireworks-ai",
    "fireworks-ai": "fireworks-ai",
    "perplexity": "perplexity",
}


@dataclass(frozen=True)
class Catalog:
    """The loaded catalog payload and where it came from."""

    data: dict[str, Any]
    status: str  # "fresh" | "stale" | "missing"
    age_seconds: float | None
    path: Path
    warning: str | None = None

    @property
    def provider_count(self) -> int:
        return len(self.data)


@dataclass(frozen=True)
class ModelMetadata:
    """Defensively parsed metadata for one catalog entry."""

    id: str
    provider: str
    name: str | None = None
    context: int | None = None
    input_limit: int | None = None
    output: int | None = None
    reasoning: bool | None = None
    tool_call: bool | None = None
    attachment: bool | None = None
    structured_output: bool | None = None
    temperature: bool | None = None
    open_weights: bool | None = None
    modalities_input: tuple[str, ...] = ()
    modalities_output: tuple[str, ...] = ()
    cost_input: float | None = None
    cost_output: float | None = None
    cost_cache_read: float | None = None
    cost_cache_write: float | None = None

    @property
    def context_window(self) -> int | None:
        return self.context

    @property
    def max_output(self) -> int | None:
        return self.output


_MEMORY: dict[str, tuple[float, int, dict[str, Any]]] = {}
_WARNED: set[tuple[str, str]] = set()
_LAST_ERROR: dict[tuple[str, str], tuple[float, str]] = {}


def provider_key(provider: str | None) -> str | None:
    """Maps a pyharn provider name to its models.dev key, or None if unmapped."""
    cleaned = (provider or "").strip().lower().replace(" ", "-")
    return PROVIDER_ALIASES.get(cleaned)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if number > 0 else None


def _non_negative_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _bool_or_none(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _strings(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(item for item in value if isinstance(item, str))


def _read_cache(path: Path) -> tuple[dict[str, Any] | None, float | None]:
    try:
        stat = path.stat()
    except OSError:
        return None, None
    cached = _MEMORY.get(str(path))
    if cached and cached[0] == stat.st_mtime and cached[1] == stat.st_size:
        return cached[2], stat.st_mtime
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None, None
    if not isinstance(data, dict) or not data:
        return None, None
    _MEMORY[str(path)] = (stat.st_mtime, stat.st_size, data)
    return data, stat.st_mtime


def _write_cache(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, separators=(",", ":"))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    _MEMORY.pop(str(path), None)


def _fetch_catalog(url: str, timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "pyharn/0.1",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.load(response)
    if not isinstance(data, dict) or not data:
        raise ValueError("catalog response is not a non-empty JSON object")
    return data


def load_catalog(force_refresh: bool = False, *, now: float | None = None) -> Catalog:
    """Loads the cached catalog, refreshing only when missing or older than TTL."""
    path = Path(config.MODELS_DEV_CACHE_FILE)
    current = time.time() if now is None else float(now)
    cached, modified = _read_cache(path)
    age = max(current - modified, 0.0) if modified is not None else None
    fresh = cached is not None and age is not None and age < CACHE_TTL_SECONDS
    if not force_refresh and fresh:
        return Catalog(cached, "fresh", age, path)

    url = config.MODELS_DEV_URL
    failure_key = (str(path), url)
    recent_failure = _LAST_ERROR.get(failure_key)
    if (
        not force_refresh
        and recent_failure is not None
        and current - recent_failure[0] < FAILURE_RETRY_SECONDS
    ):
        detail = recent_failure[1]
    else:
        try:
            data = _fetch_catalog(url, config.MODELS_DEV_TIMEOUT)
        except Exception as exc:  # network, JSON and malformed-response errors
            detail = str(exc) or type(exc).__name__
            _LAST_ERROR[failure_key] = (current, detail)
        else:
            _LAST_ERROR.pop(failure_key, None)
            warning = None
            try:
                _write_cache(path, data)
            except OSError as exc:
                warning = f"models.dev cache write failed: {exc}"
            return Catalog(data, "fresh", 0.0, path, warning)

    if cached is not None:
        warning = (
            f"models.dev refresh failed ({detail}); using stale cache"
            if force_refresh
            else None
        )
        return Catalog(cached, "stale", age, path, warning)
    warning = (
        f"models.dev catalog unavailable ({detail}); model metadata is unknown"
    )
    return Catalog({}, "missing", None, path, warning)


def _emit(catalog: Catalog, *, force: bool = False) -> None:
    if not catalog.warning:
        return
    key = (str(catalog.path), catalog.warning)
    if force or key not in _WARNED:
        print(f"[Models] {catalog.warning}")
        _WARNED.add(key)


def refresh_catalog(*, now: float | None = None) -> Catalog:
    """Forces a refresh and emits a warning when the refresh fails."""
    catalog = load_catalog(force_refresh=True, now=now)
    _emit(catalog, force=True)
    return catalog


def _lookup_entry(data: dict[str, Any], key: str, model_id: str) -> dict[str, Any] | None:
    provider = _as_dict(data.get(key))
    models = provider.get("models")
    if not isinstance(models, dict):
        return None
    entry = models.get(model_id)
    if isinstance(entry, dict):
        return entry
    return None


def _parse_model(provider: str, model_id: str, entry: dict[str, Any]) -> ModelMetadata:
    limit = _as_dict(entry.get("limit"))
    modalities = _as_dict(entry.get("modalities"))
    cost = _as_dict(entry.get("cost"))
    name = entry.get("name") if isinstance(entry.get("name"), str) else None
    return ModelMetadata(
        id=model_id,
        provider=provider,
        name=name,
        context=_positive_int(limit.get("context")),
        input_limit=_positive_int(limit.get("input")),
        output=_positive_int(limit.get("output")),
        reasoning=_bool_or_none(entry.get("reasoning")),
        tool_call=_bool_or_none(entry.get("tool_call")),
        attachment=_bool_or_none(entry.get("attachment")),
        structured_output=_bool_or_none(entry.get("structured_output")),
        temperature=_bool_or_none(entry.get("temperature")),
        open_weights=_bool_or_none(entry.get("open_weights")),
        modalities_input=_strings(modalities.get("input")),
        modalities_output=_strings(modalities.get("output")),
        cost_input=_non_negative_float(cost.get("input")),
        cost_output=_non_negative_float(cost.get("output")),
        cost_cache_read=_non_negative_float(cost.get("cache_read")),
        cost_cache_write=_non_negative_float(cost.get("cache_write")),
    )


def metadata_from_catalog(
    catalog: Catalog, model_id: str | None, provider: str | None = None
) -> ModelMetadata | None:
    """Resolves metadata from an already-loaded catalog without another fetch."""
    key = provider_key(provider)
    if key is None or not model_id:
        return None
    entry = _lookup_entry(catalog.data, key, model_id)
    if entry is None:
        return None
    return _parse_model(key, model_id, entry)


def model_metadata(
    model_id: str | None,
    provider: str | None = None,
    *,
    catalog: Catalog | None = None,
) -> ModelMetadata | None:
    """Returns metadata for one model, or None when unknown/unavailable."""
    if catalog is None:
        key = provider_key(provider)
        if key is None or not model_id:
            return None
        catalog = load_catalog()
        if catalog.warning:
            _emit(catalog)
    return metadata_from_catalog(catalog, model_id, provider)


# Readable aliases for callers that prefer these names.
lookup = model_metadata
get_model = model_metadata
catalog_status = load_catalog


emit_warning = _emit


def clear_cache() -> None:
    """Drops in-process cache/warning/failure state (used by tests)."""
    _MEMORY.clear()
    _WARNED.clear()
    _LAST_ERROR.clear()
