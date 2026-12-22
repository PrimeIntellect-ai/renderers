"""Images are decoded the way vLLM decodes them, whatever their source."""

from __future__ import annotations

import base64
import io

import pytest

pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

from renderers.qwen3_vl import _load_pil_image, _store_image  # noqa: E402

_ORIENTATION = 0x0112


def _sources(image, fmt, tmp_path, **save):
    data = io.BytesIO()
    image.save(data, format=fmt, **save)
    data = data.getvalue()
    path = tmp_path / f"image.{fmt.lower()}"
    path.write_bytes(data)
    uri = f"data:image/{fmt.lower()};base64,{base64.b64encode(data).decode()}"
    return [
        {"image": data},
        {"image": str(path)},
        {"image_url": {"url": uri}},
        {"image": Image.open(io.BytesIO(data))},
    ]


def test_exif_rotation_is_applied(tmp_path):
    exif = Image.Exif()
    exif[_ORIENTATION] = 6
    for part in _sources(Image.new("RGB", (40, 20)), "JPEG", tmp_path, exif=exif):
        assert _load_pil_image(part).size == (20, 40)


@pytest.mark.parametrize("mode", ["RGBA", "LA"])
def test_transparent_pixels_become_white(mode, tmp_path):
    for part in _sources(Image.new(mode, (4, 4)), "PNG", tmp_path):
        image = _load_pil_image(part)
        assert image.mode == "RGB"
        assert image.getpixel((0, 0)) == (255, 255, 255)


def test_image_cache_limit():
    cache: dict = {}
    _store_image(cache, "a", 1, 0)
    assert cache == {}
    for key in "abc":
        _store_image(cache, key, 1, 2)
    assert list(cache) == ["b", "c"]
