"""ORM models."""

from __future__ import annotations

from datetime import UTC, datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.core.config import get_settings


def _now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


EMBED_DIM = get_settings().embedding_dim


class Product(Base):
    __tablename__ = "products"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    sku: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(255))
    brand: Mapped[str | None] = mapped_column(String(128), index=True)
    category: Mapped[str | None] = mapped_column(String(128), index=True)
    image_path: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    embeddings: Mapped[list[ProductEmbedding]] = relationship(back_populates="product", cascade="all, delete-orphan")


class ProductEmbedding(Base):
    """One row per (product image, embedding model). Searched with an HNSW cosine index."""

    __tablename__ = "product_embeddings"
    __table_args__ = (UniqueConstraint("product_id", "model_name", "view", name="uq_embedding_view"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"), index=True)
    model_name: Mapped[str] = mapped_column(String(128), index=True)
    view: Mapped[str] = mapped_column(String(32), default="front")
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBED_DIM).with_variant(JSON(), "sqlite"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    product: Mapped[Product] = relationship(back_populates="embeddings")


class ShelfScan(Base):
    __tablename__ = "shelf_scans"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    store_id: Mapped[str | None] = mapped_column(String(64), index=True)
    aisle: Mapped[str | None] = mapped_column(String(64))
    image_path: Mapped[str | None] = mapped_column(Text)
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    n_products: Mapped[int] = mapped_column(Integer, default=0)
    n_gaps: Mapped[int] = mapped_column(Integer, default=0)
    oos_ratio: Mapped[float] = mapped_column(Float, default=0.0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    model_version: Mapped[str] = mapped_column(String(128))
    summary: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)

    detections: Mapped[list[Detection]] = relationship(back_populates="scan", cascade="all, delete-orphan")


class Detection(Base):
    __tablename__ = "detections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    scan_id: Mapped[int] = mapped_column(ForeignKey("shelf_scans.id", ondelete="CASCADE"), index=True)
    label: Mapped[str] = mapped_column(String(32))  # "product" | "gap"
    score: Mapped[float] = mapped_column(Float)
    x1: Mapped[float] = mapped_column(Float)
    y1: Mapped[float] = mapped_column(Float)
    x2: Mapped[float] = mapped_column(Float)
    y2: Mapped[float] = mapped_column(Float)
    sku: Mapped[str | None] = mapped_column(String(64))
    sku_confidence: Mapped[float | None] = mapped_column(Float)

    scan: Mapped[ShelfScan] = relationship(back_populates="detections")


class EvalRun(Base):
    """Offline evaluation results registered by the ML pipeline, shown in the dashboard."""

    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    task: Mapped[str] = mapped_column(String(32), index=True)  # detection | classification | retrieval
    model_name: Mapped[str] = mapped_column(String(128))
    model_version: Mapped[str] = mapped_column(String(128))
    dataset: Mapped[str] = mapped_column(String(128))
    split: Mapped[str] = mapped_column(String(64))
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    per_class: Mapped[dict] = mapped_column(JSON, default=dict)
    curves: Mapped[dict] = mapped_column(JSON, default=dict)
    notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)
