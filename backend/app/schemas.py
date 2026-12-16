"""Request/response models."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class ProductOut(ORM):
    id: int
    sku: str
    name: str
    brand: str | None = None
    category: str | None = None
    image_url: str | None = None
    created_at: datetime


class ProductList(BaseModel):
    items: list[ProductOut]
    total: int


class SearchHit(BaseModel):
    product: ProductOut
    score: float = Field(description="Final ranking score")
    similarity: float = Field(description="Cosine similarity of embeddings")
    classifier_prob: float | None = None


class SearchResponse(BaseModel):
    query_type: Literal["image", "text"]
    model: str
    latency_ms: float
    results: list[SearchHit]


class DetectionOut(ORM):
    label: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float
    sku: str | None = None
    sku_confidence: float | None = None


class ShelfSummary(BaseModel):
    n_products: int
    n_gaps: int
    oos_ratio: float = Field(description="Gap area / (gap + product area) on the shelf")
    unknown_products: int
    facings: dict[str, int]


class ShelfScanOut(ORM):
    id: int
    store_id: str | None
    aisle: str | None
    image_url: str | None
    width: int
    height: int
    latency_ms: float
    model_version: str
    summary: ShelfSummary
    created_at: datetime
    detections: list[DetectionOut] = []


class ShelfScanBrief(ORM):
    id: int
    store_id: str | None
    aisle: str | None
    n_products: int
    n_gaps: int
    oos_ratio: float
    latency_ms: float
    created_at: datetime


class EvalRunIn(BaseModel):
    task: Literal["detection", "classification", "retrieval"]
    model_name: str
    model_version: str
    dataset: str
    split: str
    metrics: dict[str, float]
    per_class: dict[str, dict[str, float]] = {}
    curves: dict[str, Any] = {}
    notes: str | None = None


class EvalRunOut(EvalRunIn, ORM):
    id: int
    created_at: datetime


class HealthOut(BaseModel):
    status: Literal["ok", "degraded", "error"]
    version: str
    models: dict[str, str | None]
    stub_models: bool
    warnings: list[str] = []
    database: bool
