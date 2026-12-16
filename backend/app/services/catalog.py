"""Product catalog: create products and index their image embeddings."""

from __future__ import annotations

from pathlib import Path

from fastapi import HTTPException, status
from PIL import Image
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import Product
from app.ml.registry import ModelRegistry
from app.utils.images import save_image
from app.vectorstore import VectorStore


class CatalogService:
    def __init__(self, registry: ModelRegistry, store: VectorStore, media_dir: Path) -> None:
        self.registry = registry
        self.store = store
        self.media_dir = media_dir

    def create(
        self, db: Session, *, sku: str, name: str, brand: str | None, category: str | None, image: Image.Image
    ) -> Product:
        product = Product(sku=sku, name=name, brand=brand, category=category)
        db.add(product)
        try:
            db.flush()
        except IntegrityError as exc:
            db.rollback()
            raise HTTPException(status.HTTP_409_CONFLICT, f"SKU {sku!r} already exists") from exc
        product.image_path = save_image(image, self.media_dir, "products", stem=f"{product.id}_front")
        self._index(db, product.id, "front", image)
        db.commit()
        db.refresh(product)
        return product

    def add_view(self, db: Session, product_id: int, view: str, image: Image.Image) -> Product:
        product = self.get(db, product_id)
        save_image(image, self.media_dir, "products", stem=f"{product.id}_{view}")
        self._index(db, product.id, view, image)
        db.commit()
        return product

    def _index(self, db: Session, product_id: int, view: str, image: Image.Image) -> None:
        vec = self.registry.embedder.embed_images([image])[0]
        self.store.upsert(db, product_id, self.registry.embedder.name, view, vec)

    def get(self, db: Session, product_id: int) -> Product:
        product = db.get(Product, product_id)
        if product is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Product not found")
        return product

    def list(
        self, db: Session, *, q: str | None, category: str | None, limit: int, offset: int
    ) -> tuple[list[Product], int]:
        stmt = select(Product)
        if q:
            like = f"%{q.lower()}%"
            stmt = stmt.where(func.lower(Product.name).like(like) | func.lower(Product.sku).like(like))
        if category:
            stmt = stmt.where(Product.category == category)
        total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
        items = db.scalars(stmt.order_by(Product.id).limit(limit).offset(offset)).all()
        return list(items), int(total)

    def delete(self, db: Session, product_id: int) -> None:
        product = self.get(db, product_id)
        self.store.delete_product(db, product_id)
        db.delete(product)
        db.commit()
