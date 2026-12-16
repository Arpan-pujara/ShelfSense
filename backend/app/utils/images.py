"""Upload validation and image helpers."""

from __future__ import annotations

import io
import uuid
from pathlib import Path

from fastapi import HTTPException, UploadFile, status
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}
MAX_PIXELS = 40_000_000  # guard against decompression bombs
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


async def read_image(upload: UploadFile, max_bytes: int) -> tuple[Image.Image, bytes]:
    data = await upload.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"Image exceeds {max_bytes // 2**20} MB")
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Empty file")
    return decode_image(data), data


def decode_image(data: bytes) -> Image.Image:
    try:
        probe = Image.open(io.BytesIO(data))
        fmt = probe.format
        probe.verify()
        im = Image.open(io.BytesIO(data))
        im.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Unsupported or corrupt image") from exc
    if fmt not in ALLOWED_FORMATS:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, f"Format {fmt} not allowed")
    return ImageOps.exif_transpose(im).convert("RGB")


def crop_box(im: Image.Image, x1: float, y1: float, x2: float, y2: float, pad: float = 0.04) -> Image.Image:
    w, h = im.size
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    box = (max(0, int(x1 - pw)), max(0, int(y1 - ph)), min(w, int(x2 + pw)), min(h, int(y2 + ph)))
    if box[2] <= box[0] or box[3] <= box[1]:
        box = (0, 0, w, h)
    return im.crop(box)


def save_image(im: Image.Image, media_dir: Path, subdir: str, stem: str | None = None) -> str:
    folder = media_dir / subdir
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{stem or uuid.uuid4().hex}.jpg"
    im.save(folder / name, "JPEG", quality=90)
    return f"{subdir}/{name}"
