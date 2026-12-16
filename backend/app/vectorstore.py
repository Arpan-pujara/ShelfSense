"""Vector store backends: pgvector (production) and in-memory (tests / local dev without Postgres)."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.db.models import Product, ProductEmbedding


@dataclass(frozen=True)
class Hit:
    product_id: int
    score: float  # cosine similarity in [-1, 1]


@dataclass(frozen=True)
class Filters:
    category: str | None = None
    brand: str | None = None

    @property
    def empty(self) -> bool:
        return self.category is None and self.brand is None


class VectorStore(Protocol):
    def upsert(self, db: Session, product_id: int, model_name: str, view: str, vec: np.ndarray) -> None: ...

    def search(
        self, db: Session, model_name: str, query: np.ndarray, k: int, filters: Filters | None = None
    ) -> list[Hit]: ...

    def delete_product(self, db: Session, product_id: int) -> None: ...


def _dedupe(rows: list[tuple[int, float]], k: int) -> list[Hit]:
    best: dict[int, float] = {}
    for pid, score in rows:
        if pid not in best or score > best[pid]:
            best[pid] = score
    return [Hit(pid, s) for pid, s in sorted(best.items(), key=lambda kv: -kv[1])[:k]]


class PgVectorStore:
    """Cosine search over ``product_embeddings`` using the HNSW index (see Alembic migration)."""

    OVERFETCH = 4  # products can have several views; fetch extra rows, then dedupe

    def upsert(self, db: Session, product_id: int, model_name: str, view: str, vec: np.ndarray) -> None:
        stmt = pg_insert(ProductEmbedding).values(
            product_id=product_id, model_name=model_name, view=view, embedding=vec.astype(np.float32).tolist()
        )
        stmt = stmt.on_conflict_do_update(constraint="uq_embedding_view", set_={"embedding": stmt.excluded.embedding})
        db.execute(stmt)

    def search(
        self, db: Session, model_name: str, query: np.ndarray, k: int, filters: Filters | None = None
    ) -> list[Hit]:
        dist = ProductEmbedding.embedding.cosine_distance(query.astype(np.float32).tolist())
        stmt = (
            select(ProductEmbedding.product_id, (1 - dist).label("score"))
            .where(ProductEmbedding.model_name == model_name)
            .order_by(dist)
            .limit(k * self.OVERFETCH)
        )
        if filters and not filters.empty:
            stmt = stmt.join(Product, Product.id == ProductEmbedding.product_id)
            if filters.category:
                stmt = stmt.where(Product.category == filters.category)
            if filters.brand:
                stmt = stmt.where(Product.brand == filters.brand)
        rows = [(int(pid), float(score)) for pid, score in db.execute(stmt).all()]
        return _dedupe(rows, k)

    def delete_product(self, db: Session, product_id: int) -> None:
        db.execute(delete(ProductEmbedding).where(ProductEmbedding.product_id == product_id))


class MemoryVectorStore:
    """Exact brute-force cosine search held in process memory."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: dict[str, dict[tuple[int, str], np.ndarray]] = {}

    def upsert(self, db: Session, product_id: int, model_name: str, view: str, vec: np.ndarray) -> None:
        with self._lock:
            self._data.setdefault(model_name, {})[(product_id, view)] = vec.astype(np.float32)

    def search(
        self, db: Session, model_name: str, query: np.ndarray, k: int, filters: Filters | None = None
    ) -> list[Hit]:
        with self._lock:
            items = list(self._data.get(model_name, {}).items())
        if filters and not filters.empty:
            stmt = select(Product.id)
            if filters.category:
                stmt = stmt.where(Product.category == filters.category)
            if filters.brand:
                stmt = stmt.where(Product.brand == filters.brand)
            allowed = set(db.scalars(stmt).all())
            items = [it for it in items if it[0][0] in allowed]
        if not items:
            return []
        mat = np.stack([v for _, v in items])
        scores = mat @ query.astype(np.float32)
        return _dedupe([(items[i][0][0], float(scores[i])) for i in range(len(items))], k)

    def delete_product(self, db: Session, product_id: int) -> None:
        with self._lock:
            for store in self._data.values():
                for key in [key for key in store if key[0] == product_id]:
                    del store[key]
