"""Local image attachments for multimodal user prompts.

The TUI sends attachment descriptors, while the backend validates the bytes
itself. Magic bytes decide the real image type; file extensions are not trusted.
Text-only prompts stay plain strings so every existing caller and provider path
is unchanged.
"""

from __future__ import annotations

import base64
import binascii
import copy
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src import config, model_catalog
from src.events import Status

MAX_ATTACHMENTS = 4
MAX_IMAGE_BYTES = 10 * 1024 * 1024

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"
_GIF_MAGICS = (b"GIF87a", b"GIF89a")
_DATA_URL_RE = re.compile(r"data:image/([A-Za-z0-9.+-]+);base64,([A-Za-z0-9+/=]+)")


@dataclass(frozen=True)
class Attachment:
    path: Path
    mime_type: str
    name: str
    size: int
    data: bytes

    def data_url(self) -> str:
        encoded = base64.b64encode(self.data).decode("ascii")
        return f"data:{self.mime_type};base64,{encoded}"


# Metadata for data URLs already inserted into the active in-memory history.
# Session save uses this to keep readable names without touching live messages.
_IMAGE_META: dict[str, tuple[str, str, int]] = {}


def sniff_image_mime(data: bytes) -> str | None:
    """Returns the image MIME type from magic bytes, or None."""
    if data.startswith(_PNG_MAGIC):
        return "image/png"
    if data.startswith(_JPEG_MAGIC):
        return "image/jpeg"
    if data.startswith(_GIF_MAGICS):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _workspace_path(raw: Any) -> Path:
    path = Path(str(raw)).expanduser()
    if not path.is_absolute():
        path = Path(config.WORKSPACE_DIR) / path
    return path


def load_attachment(
    raw: Any,
    *,
    mime_type: str | None = None,
    name: str | None = None,
) -> Attachment:
    """Validates one image file by existence, size and magic bytes."""
    if isinstance(raw, dict):
        mime_type = raw.get("mime_type") if mime_type is None else mime_type
        name = raw.get("name") if name is None else name
        raw = raw.get("path")
    if not isinstance(raw, (str, Path)) or not str(raw).strip():
        raise ValueError("Attachment path must be a non-empty string.")
    path = _workspace_path(raw)
    try:
        stat = path.stat()
    except OSError as exc:
        raise ValueError(f"Attachment file not found: {path}") from exc
    if not path.is_file():
        raise ValueError(f"Attachment is not a regular file: {path}")
    if stat.st_size > MAX_IMAGE_BYTES:
        raise ValueError(
            f"Attachment '{path.name}' is {stat.st_size} bytes; "
            f"the maximum is {MAX_IMAGE_BYTES} bytes (10 MiB)."
        )
    if stat.st_size <= 0:
        raise ValueError(f"Attachment '{path.name}' is empty.")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Could not read attachment '{path.name}': {exc}") from exc
    detected = sniff_image_mime(data)
    if detected is None:
        raise ValueError(
            f"Attachment '{path.name}' is not a supported PNG, JPEG, WebP or GIF image."
        )
    display_name = str(name).strip() if isinstance(name, str) and name.strip() else path.name
    # The actual bytes decide the MIME type; a mismatched claimed type is ignored.
    del mime_type
    return Attachment(
        path=path,
        mime_type=detected,
        name=display_name,
        size=len(data),
        data=data,
    )


def validate_attachments(items: Any) -> list[Attachment]:
    """Validates an inbound attachment list and enforces count/size caps."""
    if items in (None, ""):
        return []
    if not isinstance(items, list):
        raise ValueError("attachments must be a list.")
    if len(items) > MAX_ATTACHMENTS:
        raise ValueError(
            f"Too many attachments: {len(items)}; the maximum is {MAX_ATTACHMENTS} images per message."
        )
    return [load_attachment(item) for item in items]


def _remember(data_url: str, name: str, mime_type: str, size: int) -> None:
    if len(_IMAGE_META) >= 256:
        _IMAGE_META.pop(next(iter(_IMAGE_META)))
    _IMAGE_META[data_url] = (name, mime_type, size)


def _text_only_warning(model_id: str | None, provider: str | None) -> str | None:
    if not model_id:
        return None
    metadata = model_catalog.model_metadata(model_id, provider)
    if metadata is None:
        return None
    inputs = tuple(str(item).lower() for item in metadata.modalities_input)
    has_image = any("image" in item or "vision" in item for item in inputs)
    if has_image:
        return None
    if metadata.attachment is False or (inputs and not has_image):
        return (
            f"[Attachments] Model {model_id} is listed as text-only; "
            "image input may be rejected by the provider."
        )
    return None


def build_user_content(
    prompt: str,
    attachments: list[Attachment] | None,
    *,
    provider: str | None = None,
    model_id: str | None = None,
    on_event=None,
    turn_id: str = "",
):
    """Builds multimodal content parts, or returns a plain string with no images."""
    if not attachments:
        return prompt
    warning = _text_only_warning(model_id, provider)
    if warning:
        if on_event is not None:
            on_event(Status(message=warning, turn_id=turn_id))
        else:
            print(warning)
    parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for attachment in attachments:
        url = attachment.data_url()
        _remember(url, attachment.name, attachment.mime_type, attachment.size)
        parts.append({"type": "image_url", "image_url": {"url": url}})
    return parts


def _placeholder(name: str, mime_type: str, size: int) -> str:
    return f"[attached image: {name} ({mime_type}, {size} bytes)]"


def _data_url_placeholder(url: str) -> str:
    meta = _IMAGE_META.get(url)
    if meta is not None:
        return _placeholder(*meta)
    match = _DATA_URL_RE.fullmatch(url)
    if not match:
        return "[attached image]"
    subtype, encoded = match.groups()
    mime_type = f"image/{subtype}"
    try:
        size = len(base64.b64decode(encoded, validate=False))
    except (binascii.Error, ValueError):
        size = 0
    digest = hashlib.sha256(url.encode("utf-8", "ignore")).hexdigest()[:8]
    return _placeholder(f"image-{digest}.img", mime_type, size)


def _replace_inline_data_urls(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        return _data_url_placeholder(match.group(0))

    return _DATA_URL_RE.sub(replace, text)


def sanitize_for_session(messages: list) -> list:
    """Returns a deep copy with inline image blobs replaced by readable text."""
    sanitized = copy.deepcopy(messages)

    def clean(value: Any) -> Any:
        if isinstance(value, str):
            return _replace_inline_data_urls(value) if "data:image/" in value else value
        if isinstance(value, list):
            result = []
            for item in value:
                if (
                    isinstance(item, dict)
                    and item.get("type") == "image_url"
                    and isinstance(item.get("image_url"), dict)
                ):
                    url = item["image_url"].get("url")
                    if isinstance(url, str) and url.startswith("data:image/"):
                        result.append({"type": "text", "text": _data_url_placeholder(url)})
                        continue
                result.append(clean(item))
            return result
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        return value

    return clean(sanitized)


def message_text(message: Any, *, include_images: bool = True) -> str:
    """Returns the plain text of a message whose content may be multimodal."""
    if not isinstance(message, dict):
        return str(message or "")
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text" and isinstance(part.get("text"), str):
                    parts.append(part["text"])
                elif part.get("type") == "image_url" and include_images:
                    url = part.get("image_url", {}).get("url", "")
                    parts.append(_data_url_placeholder(url))
            elif isinstance(part, str):
                parts.append(part)
        return " ".join(parts)
    return str(content or "")


__all__ = [
    "Attachment",
    "MAX_ATTACHMENTS",
    "MAX_IMAGE_BYTES",
    "build_user_content",
    "load_attachment",
    "message_text",
    "sanitize_for_session",
    "sniff_image_mime",
    "validate_attachments",
]
