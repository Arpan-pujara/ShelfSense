"""Test fixtures. Tests run with stub models and SQLite + in-memory vectors by default.

Set SHELFSENSE_TEST_PG_URL (e.g. in CI) to also run the pgvector integration tests.
"""

from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="shelfsense-test-"))
os.environ.update(
    SHELFSENSE_ENV="test",
    SHELFSENSE_MODEL_BACKEND="stub",
    SHELFSENSE_VECTOR_STORE="memory",
    SHELFSENSE_DATABASE_URL=f"sqlite:///{_TMP / 'test.db'}",
    SHELFSENSE_MEDIA_DIR=str(_TMP / "media"),
    SHELFSENSE_LOG_JSON="false",
    SHELFSENSE_LOG_LEVEL="WARNING",
)

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.db.models import Base
from app.db.session import get_engine
from app.main import create_app


def product_image(color: tuple[int, int, int], pattern: int = 0, size: int = 160, seed: int = 0) -> Image.Image:
    """Synthetic 'packaging': solid colour, a label band and a pattern; small noise per seed."""
    im = Image.new("RGB", (size, int(size * 1.4)), color)
    d = ImageDraw.Draw(im)
    w, h = im.size
    d.rectangle([w * 0.1, h * 0.35, w * 0.9, h * 0.6], fill=(255 - color[0], 255 - color[1], 255 - color[2]))
    for i in range(pattern + 1):
        d.ellipse([w * 0.2 + i * 12, h * 0.7, w * 0.35 + i * 12, h * 0.82], fill=(20, 20, 20))
    arr = np.asarray(im, np.int16) + np.random.default_rng(seed).integers(-6, 7, (h, w, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def shelf_image(colors: list[tuple[int, int, int] | None], rows: int = 2) -> Image.Image:
    """A shelf of facings; ``None`` entries are empty (gap) slots."""
    fw, fh = 120, 168
    im = Image.new("RGB", (fw * len(colors), fh * rows), (235, 235, 230))
    for r in range(rows):
        for c, col in enumerate(colors):
            if col is not None:
                im.paste(product_image(col, pattern=c % 3, size=fw, seed=r * 31 + c).resize((fw, fh)), (c * fw, r * fh))
    return im


def to_bytes(im: Image.Image, fmt: str = "JPEG") -> bytes:
    buf = io.BytesIO()
    im.save(buf, fmt, quality=95)
    return buf.getvalue()


CATALOG = {
    "SKU-RED": ((200, 30, 30), "Red Cola 330ml", "FizzCo", "beverages"),
    "SKU-BLU": ((30, 60, 200), "Blue Water 1L", "AquaPure", "beverages"),
    "SKU-GRN": ((30, 160, 60), "Green Tea 500ml", "LeafCo", "beverages"),
    "SKU-YEL": ((230, 200, 30), "Lemon Chips 90g", "CrunchIt", "snacks"),
}


@pytest.fixture()
def client() -> TestClient:
    engine = get_engine()
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    app = create_app()
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def seeded(client: TestClient) -> TestClient:
    for sku, (color, name, brand, cat) in CATALOG.items():
        r = client.post(
            "/api/v1/products",
            data={"sku": sku, "name": name, "brand": brand, "category": cat},
            files={"image": (f"{sku}.jpg", to_bytes(product_image(color)), "image/jpeg")},
        )
        assert r.status_code == 201, r.text
    return client
