"""Smoke tests for the real model wrappers (torch / timm / transformers / ultralytics).

Skipped when those packages are not installed; CI runs them in the `real-models` job with CPU
torch. Downloads small public checkpoints (CLIP ViT-B/32, RT-DETR-L) on first run.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import product_image, shelf_image

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.real_models


def test_vit_classifier_checkpoint_roundtrip(tmp_path: Path) -> None:
    timm = pytest.importorskip("timm")
    from app.ml.classifier import ViTSkuClassifier

    labels = ["SKU-A", "SKU-B", "SKU-C"]
    model = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=len(labels))
    torch.save(model.state_dict(), tmp_path / "model.pt")
    (tmp_path / "labels.json").write_text(json.dumps(labels))
    (tmp_path / "config.json").write_text(
        json.dumps(
            {"arch": "vit_tiny_patch16_224", "img_size": 224, "mean": [0.5] * 3, "std": [0.5] * 3, "version": "t"}
        )
    )
    clf = ViTSkuClassifier(tmp_path, device="cpu")
    preds = clf.predict([product_image((200, 0, 0)), product_image((0, 0, 200))], k=2)
    assert len(preds) == 2 and preds[0].sku in labels and len(preds[0].topk) == 2
    assert abs(sum(p for _, p in clf.predict([product_image((1, 2, 3))], k=3)[0].topk) - 1.0) < 1e-4


def test_hf_clip_embedder() -> None:
    pytest.importorskip("transformers")
    from app.ml.embedder import HFEmbedder

    emb = HFEmbedder("openai/clip-vit-base-patch32", device="cpu")
    assert emb.dim == 512
    imgs = emb.embed_images([product_image((200, 30, 30)), product_image((30, 30, 200))])
    txt = emb.embed_texts(["a red box", "a blue box"])
    assert imgs.shape == (2, 512) and txt.shape == (2, 512)
    np.testing.assert_allclose(np.linalg.norm(imgs, axis=1), 1.0, atol=1e-4)


def test_rtdetr_detector_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ultralytics = pytest.importorskip("ultralytics")
    from app.ml.detector import RTDETRDetector

    monkeypatch.chdir(tmp_path)
    ultralytics.RTDETR("rtdetr-l.pt")  # downloads COCO weights into cwd
    det = RTDETRDetector(tmp_path / "rtdetr-l.pt", conf=0.01, imgsz=640, device="cpu")
    boxes = det.detect(shelf_image([(200, 30, 30), None, (30, 60, 200)]))
    assert isinstance(boxes, list)
    assert all(b.x2 >= b.x1 and b.y2 >= b.y1 for b in boxes)
