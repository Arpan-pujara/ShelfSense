"""Shared FastAPI dependencies and ORM -> schema converters."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Request

from app.core.config import Settings
from app.db.models import Product, ShelfScan
from app.ml.registry import ModelRegistry
from app.schemas import DetectionOut, ProductOut, ShelfScanOut, ShelfSummary
from app.services.catalog import CatalogService
from app.services.search import SearchService
from app.services.shelf import ShelfService
from app.vectorstore import VectorStore


@dataclass
class Services:
    settings: Settings
    registry: ModelRegistry
    store: VectorStore
    catalog: CatalogService
    search: SearchService
    shelf: ShelfService


def get_services(request: Request) -> Services:
    return request.app.state.services


def media_url(path: str | None) -> str | None:
    return f"/media/{path}" if path else None


def product_out(p: Product) -> ProductOut:
    return ProductOut(
        id=p.id,
        sku=p.sku,
        name=p.name,
        brand=p.brand,
        category=p.category,
        image_url=media_url(p.image_path),
        created_at=p.created_at,
    )


def scan_out(scan: ShelfScan, with_detections: bool = True) -> ShelfScanOut:
    return ShelfScanOut(
        id=scan.id,
        store_id=scan.store_id,
        aisle=scan.aisle,
        image_url=media_url(scan.image_path),
        width=scan.width,
        height=scan.height,
        latency_ms=scan.latency_ms,
        model_version=scan.model_version,
        summary=ShelfSummary(**scan.summary),
        created_at=scan.created_at,
        detections=[DetectionOut.model_validate(d) for d in scan.detections] if with_detections else [],
    )
