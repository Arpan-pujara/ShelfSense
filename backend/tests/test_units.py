from __future__ import annotations

import numpy as np
from PIL import Image

from app.ml.detector import GridHeuristicDetector
from app.ml.embedder import StubEmbedder
from app.utils.images import crop_box
from app.vectorstore import _dedupe
from tests.conftest import product_image


def test_stub_embedder_normalised_and_deterministic() -> None:
    e = StubEmbedder(64)
    a = e.embed_images([product_image((200, 0, 0))])
    b = StubEmbedder(64).embed_images([product_image((200, 0, 0))])
    assert a.shape == (1, 64)
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(a, b)


def test_stub_embedder_similarity_ordering() -> None:
    e = StubEmbedder(256)
    red, red2, blue = e.embed_images(
        [product_image((200, 30, 30)), product_image((205, 35, 30), seed=3), product_image((30, 30, 200))]
    )
    assert red @ red2 > red @ blue


def test_dedupe_keeps_best_view_per_product() -> None:
    hits = _dedupe([(1, 0.5), (2, 0.9), (1, 0.95), (3, 0.1)], k=2)
    assert [(h.product_id, h.score) for h in hits] == [(1, 0.95), (2, 0.9)]


def test_crop_box_clamps() -> None:
    im = Image.new("RGB", (100, 50))
    assert crop_box(im, -10, -10, 200, 200).size == (100, 50)


def test_grid_detector_flags_blank_cells() -> None:
    im = Image.new("RGB", (600, 200), (240, 240, 240))
    im.paste(product_image((200, 30, 30), size=100).resize((100, 200)), (0, 0))
    boxes = GridHeuristicDetector(rows=1).detect(im)
    labels = [b.label for b in sorted(boxes, key=lambda b: b.x1)]
    assert labels[0] == "product" and labels[-1] == "gap"
