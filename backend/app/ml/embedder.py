"""Image/text embedders for visual product search.

``HFEmbedder`` wraps any CLIP or SigLIP checkpoint from Hugging Face. ``StubEmbedder`` is a
deterministic, dependency-free stand-in (colour histogram + thumbnail, random projection) so
the service and its tests run without torch. Both return L2-normalised float32 vectors.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Protocol

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str
    dim: int

    def embed_images(self, images: list[Image.Image]) -> np.ndarray: ...

    def embed_texts(self, texts: list[str]) -> np.ndarray: ...


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.clip(norm, 1e-12, None)).astype(np.float32)


def resolve_device(pref: str) -> str:
    import torch

    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class HFEmbedder:
    """CLIP / SigLIP dual encoder from Hugging Face ``transformers``."""

    def __init__(self, model_id: str, device: str = "auto", batch_size: int = 32) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self.device = resolve_device(device)
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(model_id, torch_dtype=self.dtype).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.is_siglip = "siglip" in self.model.config.model_type
        self.batch_size = batch_size
        self.name = model_id
        cfg = self.model.config
        self.dim = int(getattr(cfg, "projection_dim", None) or cfg.vision_config.hidden_size)
        log.info("loaded embedder", extra={"ctx_model": model_id, "ctx_device": self.device, "ctx_dim": self.dim})

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        import torch

        out: list[np.ndarray] = []
        for i in range(0, len(images), self.batch_size):
            batch = [im.convert("RGB") for im in images[i : i + self.batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
            with torch.inference_mode():
                feats = self.model.get_image_features(**inputs)
            out.append(feats.float().cpu().numpy())
        return l2_normalize(np.concatenate(out)) if out else np.zeros((0, self.dim), np.float32)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        import torch

        padding = "max_length" if self.is_siglip else True
        inputs = self.processor(text=texts, padding=padding, truncation=True, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            feats = self.model.get_text_features(**inputs)
        return l2_normalize(feats.float().cpu().numpy())


class StubEmbedder:
    """Deterministic CPU embedder: visually similar images map to nearby vectors."""

    THUMB = 8
    BINS = 16

    def __init__(self, dim: int = 768, seed: int = 7) -> None:
        self.dim = dim
        self.name = f"stub-colorhist-{dim}"
        n_feat = self.THUMB * self.THUMB * 3 + self.BINS * 3
        rng = np.random.default_rng(seed)
        self._proj = rng.standard_normal((n_feat, dim)).astype(np.float32) / np.sqrt(n_feat)

    def _features(self, im: Image.Image) -> np.ndarray:
        rgb = im.convert("RGB")
        thumb = np.asarray(rgb.resize((self.THUMB, self.THUMB), Image.BILINEAR), np.float32).ravel() / 255.0
        arr = np.asarray(rgb.resize((64, 64)), np.uint8)
        hist = np.concatenate([np.histogram(arr[..., c], bins=self.BINS, range=(0, 256))[0] for c in range(3)]).astype(
            np.float32
        )
        hist /= max(hist.sum(), 1.0)
        feat = np.concatenate([thumb - thumb.mean(), (hist - hist.mean()) * 8.0])
        return feat

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), np.float32)
        feats = np.stack([self._features(im) for im in images])
        return l2_normalize(feats @ self._proj)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for text in texts:
            v = np.zeros(self.dim, np.float32)
            for tok in text.lower().split():
                seed = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest()[:4], "little")
                v += np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)
            vecs.append(v)
        return l2_normalize(np.stack(vecs)) if vecs else np.zeros((0, self.dim), np.float32)
