"""Shelf analysis: detect products and gaps, assign SKUs, compute out-of-stock metrics."""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

from fastapi import HTTPException, status
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.db.models import Detection, Product, ShelfScan
from app.ml.detector import Box
from app.ml.registry import ModelRegistry
from app.utils.images import crop_box, save_image
from app.vectorstore import VectorStore

UNKNOWN = "unknown"


class ShelfService:
    def __init__(
        self,
        registry: ModelRegistry,
        store: VectorStore,
        media_dir: Path,
        min_classifier_conf: float = 0.35,
        min_knn_similarity: float = 0.25,
    ) -> None:
        self.registry = registry
        self.store = store
        self.media_dir = media_dir
        self.min_classifier_conf = min_classifier_conf
        self.min_knn_similarity = min_knn_similarity

    def analyze(self, db: Session, image: Image.Image, store_id: str | None, aisle: str | None) -> ShelfScan:
        t0 = time.perf_counter()
        boxes = self.registry.detector.detect(image)
        products = [b for b in boxes if b.label == "product"]
        gaps = [b for b in boxes if b.label == "gap"]
        skus = self._assign_skus(db, image, products)

        product_area = sum(b.area for b in products)
        gap_area = sum(b.area for b in gaps)
        oos_ratio = gap_area / (gap_area + product_area) if (gap_area + product_area) > 0 else 0.0
        facings = Counter(s for s, _ in skus if s != UNKNOWN)
        summary = {
            "n_products": len(products),
            "n_gaps": len(gaps),
            "oos_ratio": round(oos_ratio, 4),
            "unknown_products": sum(1 for s, _ in skus if s == UNKNOWN),
            "facings": dict(facings.most_common()),
        }
        latency_ms = (time.perf_counter() - t0) * 1000

        scan = ShelfScan(
            store_id=store_id,
            aisle=aisle,
            image_path=save_image(image, self.media_dir, "scans"),
            width=image.width,
            height=image.height,
            n_products=len(products),
            n_gaps=len(gaps),
            oos_ratio=summary["oos_ratio"],
            latency_ms=round(latency_ms, 2),
            model_version=self._model_version(),
            summary=summary,
        )
        for b, (sku, conf) in zip(products, skus, strict=True):
            scan.detections.append(self._det(b, sku if sku != UNKNOWN else None, conf))
        for b in gaps:
            scan.detections.append(self._det(b, None, None))
        db.add(scan)
        db.commit()
        db.refresh(scan)
        return scan

    def _assign_skus(self, db: Session, image: Image.Image, boxes: list[Box]) -> list[tuple[str, float | None]]:
        """Classifier first; fall back to catalog kNN for low-confidence or unseen products (open set)."""
        if not boxes:
            return []
        crops = [crop_box(image, b.x1, b.y1, b.x2, b.y2) for b in boxes]
        result: list[tuple[str, float | None]] = [(UNKNOWN, None)] * len(boxes)
        pending = list(range(len(boxes)))

        clf = self.registry.classifier
        if clf is not None:
            preds = clf.predict(crops, k=1)
            pending = []
            for i, p in enumerate(preds):
                if p.confidence >= self.min_classifier_conf:
                    result[i] = (p.sku, round(p.confidence, 4))
                else:
                    pending.append(i)

        if pending:
            vecs = self.registry.embedder.embed_images([crops[i] for i in pending])
            model = self.registry.embedder.name
            hit_ids: dict[int, tuple[int, float]] = {}
            for i, v in zip(pending, vecs, strict=True):
                hits = self.store.search(db, model, v, 1)
                if hits and hits[0].score >= self.min_knn_similarity:
                    hit_ids[i] = (hits[0].product_id, hits[0].score)
            if hit_ids:
                ids = {pid for pid, _ in hit_ids.values()}
                sku_by_id = dict(db.execute(select(Product.id, Product.sku).where(Product.id.in_(ids))).all())
                for i, (pid, score) in hit_ids.items():
                    if pid in sku_by_id:
                        result[i] = (sku_by_id[pid], round(score, 4))
        return result

    def _model_version(self) -> str:
        v = self.registry.versions
        return f"det={v['detector']};clf={v['classifier']};emb={v['embedder']}"

    @staticmethod
    def _det(b: Box, sku: str | None, conf: float | None) -> Detection:
        return Detection(label=b.label, score=b.score, x1=b.x1, y1=b.y1, x2=b.x2, y2=b.y2, sku=sku, sku_confidence=conf)

    @staticmethod
    def get(db: Session, scan_id: int) -> ShelfScan:
        scan = db.scalar(select(ShelfScan).options(selectinload(ShelfScan.detections)).where(ShelfScan.id == scan_id))
        if scan is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Scan not found")
        return scan

    @staticmethod
    def list(db: Session, store_id: str | None, limit: int, offset: int) -> list[ShelfScan]:
        stmt = select(ShelfScan).order_by(ShelfScan.created_at.desc(), ShelfScan.id.desc())
        if store_id:
            stmt = stmt.where(ShelfScan.store_id == store_id)
        return list(db.scalars(stmt.limit(limit).offset(offset)).all())
