"""The parts of a message's content."""

from collections.abc import Mapping
from typing import Any

# The names of each kind of media. ``input_image`` is from OpenAI's Responses API.
_MEDIA = {
    "image": ("image", "image_url", "input_image"),
    "video": ("video", "video_url", "input_video"),
    "audio": ("audio", "audio_url", "input_audio"),
}


def media_kind(part: Mapping[str, Any]) -> str | None:
    """``"image"``, ``"video"``, ``"audio"``, or ``None`` if it isn't media."""
    if (type_ := part.get("type")) is not None:
        return next((kind for kind, names in _MEDIA.items() if type_ in names), None)
    # Without a type, the key needs a value: Arrow adds ``image_url: None`` to
    # every part when it gives the parts of a dataset the same keys.
    return next((k for k, names in _MEDIA.items() if any(map(part.get, names))), None)


def is_image_part(part: Mapping[str, Any]) -> bool:
    return media_kind(part) == "image"


def text_of(content: Any) -> str:
    """The text of a message, without its images.

    The content is as ``TokenRenderer`` gives it to its subclasses: a list has only
    text parts and media. Tool results can also be a mapping or a number.
    """
    if isinstance(content, list):
        return "".join(part["text"] for part in content if part.get("type") == "text")
    return str(content)
