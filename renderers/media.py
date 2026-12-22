"""Which parts of a message's content are images or videos."""

from typing import Any

# ``input_image`` is the name in OpenAI's Responses API.
IMAGE_TYPES = ("image", "image_url", "input_image")


def is_image_part(item: Any) -> bool:
    return _is_media_part(item, IMAGE_TYPES, ("image", "image_url"))


def is_video_part(item: Any) -> bool:
    return _is_media_part(item, ("video", "video_url"), ("video", "video_url"))


def _is_media_part(item: Any, types: tuple[str, ...], keys: tuple[str, ...]) -> bool:
    if not isinstance(item, dict):
        return False
    if item.get("type") is not None:
        return item["type"] in types
    # Without a type, the key needs a value: Arrow adds ``image_url: None`` to
    # every part when it gives the parts of a dataset the same keys.
    return any(item.get(key) for key in keys)
