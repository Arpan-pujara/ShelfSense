"""Fine-grained SKU classifier (ViT fine-tuned with ``ml/shelfsense_ml/train_classifier.py``).

Checkpoint directory layout (written by the training script)::

    classifier/
      model.pt        # state_dict
      config.json     # {"arch": "vit_base_patch16_224", "img_size": 224, "mean": [...], "std": [...], "version": "..."}
      labels.json     # ["SKU-0001", "SKU-0002", ...]  (index -> SKU)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from app.ml.embedder import resolve_device

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SkuPrediction:
    sku: str
    confidence: float
    topk: list[tuple[str, float]]


class ViTSkuClassifier:
    def __init__(self, ckpt_dir: Path, device: str = "auto", batch_size: int = 64) -> None:
        import timm
        import torch

        cfg = json.loads((ckpt_dir / "config.json").read_text())
        self.labels: list[str] = json.loads((ckpt_dir / "labels.json").read_text())
        self.device = resolve_device(device)
        self.img_size = int(cfg.get("img_size", 224))
        self.mean = np.array(cfg.get("mean", [0.5, 0.5, 0.5]), np.float32)
        self.std = np.array(cfg.get("std", [0.5, 0.5, 0.5]), np.float32)
        self.version = f"{cfg['arch']}@{cfg.get('version', 'unknown')}"
        self.model = timm.create_model(cfg["arch"], pretrained=False, num_classes=len(self.labels))
        state = torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.batch_size = batch_size
        log.info("loaded classifier", extra={"ctx_version": self.version, "ctx_classes": len(self.labels)})

    def _preprocess(self, im: Image.Image) -> np.ndarray:
        im = im.convert("RGB").resize((self.img_size, self.img_size), Image.BICUBIC)
        arr = (np.asarray(im, np.float32) / 255.0 - self.mean) / self.std
        return arr.transpose(2, 0, 1)

    def predict(self, crops: list[Image.Image], k: int = 5) -> list[SkuPrediction]:
        import torch

        preds: list[SkuPrediction] = []
        for i in range(0, len(crops), self.batch_size):
            x = torch.from_numpy(np.stack([self._preprocess(c) for c in crops[i : i + self.batch_size]]))
            with torch.inference_mode():
                probs = self.model(x.to(self.device)).softmax(-1).float().cpu().numpy()
            for p in probs:
                top = np.argsort(-p)[:k]
                topk = [(self.labels[j], float(p[j])) for j in top]
                preds.append(SkuPrediction(sku=topk[0][0], confidence=topk[0][1], topk=topk))
        return preds
