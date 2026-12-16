"""Image-to-product and text-to-product search with optional classifier re-ranking."""

from __future__ import annotations

import time
from dataclasses import dataclass

from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Product
from app.ml.registry import ModelRegistry
from app.vectorstore import Filters, VectorStore

RERANK_WEIGHT = 0.3


@dataclass
class RankedProduct:
    product: Product
    score: float
    similarity: float
    classifier_prob: float | None = None


class SearchService:
    def __init__(self, registry: ModelRegistry, store: VectorStore, rerank: bool = True) -> None:
        self.registry = registry
        self.store = store
        self.rerank = rerank

    def by_image(
        self, db: Session, image: Image.Image, k: int, filters: Filters | None = None
    ) -> tuple[list[RankedProduct], float]:
        t0 = time.perf_counter()
        qvec = self.registry.embedder.embed_images([image])[0]
        ranked = self._lookup(db, qvec, k, filters)
        clf = self.registry.classifier
        if self.rerank and clf is not None and ranked:
            probs = dict(clf.predict([image], k=len(clf.labels))[0].topk)
            for r in ranked:
                p = probs.get(r.product.sku)
                if p is not None:
                    r.classifier_prob = p
                    r.score = (1 - RERANK_WEIGHT) * r.similarity + RERANK_WEIGHT * p
            ranked.sort(key=lambda r: -r.score)
        return ranked, (time.perf_counter() - t0) * 1000

    def by_text(
        self, db: Session, text: str, k: int, filters: Filters | None = None
    ) -> tuple[list[RankedProduct], float]:
        t0 = time.perf_counter()
        qvec = self.registry.embedder.embed_texts([text])[0]
        return self._lookup(db, qvec, k, filters), (time.perf_counter() - t0) * 1000

    def _lookup(self, db: Session, qvec, k: int, filters: Filters | None) -> list[RankedProduct]:
        hits = self.store.search(db, self.registry.embedder.name, qvec, k, filters)
        if not hits:
            return []
        products = {p.id: p for p in db.scalars(select(Product).where(Product.id.in_([h.product_id for h in hits])))}
        return [RankedProduct(products[h.product_id], h.score, h.score) for h in hits if h.product_id in products]
