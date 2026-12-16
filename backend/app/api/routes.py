"""HTTP routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app import __version__
from app.api.deps import Services, get_services, product_out, scan_out
from app.core.security import require_api_key
from app.db.models import EvalRun
from app.db.session import get_db
from app.schemas import (
    EvalRunIn,
    EvalRunOut,
    HealthOut,
    ProductList,
    ProductOut,
    SearchHit,
    SearchResponse,
    ShelfScanBrief,
    ShelfScanOut,
)
from app.utils.images import read_image
from app.vectorstore import Filters

router = APIRouter()
write = [Depends(require_api_key)]


# --- health -------------------------------------------------------------------------------------
@router.get("/healthz", tags=["health"])
def liveness() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz", response_model=HealthOut, tags=["health"])
def readiness(svc: Services = Depends(get_services), db: Session = Depends(get_db)) -> HealthOut:
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:  # noqa: BLE001
        db_ok = False
    reg = svc.registry
    state = "error" if not db_ok else ("degraded" if reg.is_stub and svc.settings.env == "prod" else "ok")
    out = HealthOut(
        status=state,
        version=__version__,
        models=reg.versions,
        stub_models=reg.is_stub,
        warnings=reg.warnings,
        database=db_ok,
    )
    if state == "error":
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, out.model_dump())
    return out


# --- products -----------------------------------------------------------------------------------
@router.post("/products", response_model=ProductOut, status_code=201, dependencies=write, tags=["products"])
async def create_product(
    sku: str = Form(..., min_length=1, max_length=64),
    name: str = Form(..., min_length=1, max_length=255),
    brand: str | None = Form(None),
    category: str | None = Form(None),
    image: UploadFile = File(...),
    svc: Services = Depends(get_services),
    db: Session = Depends(get_db),
) -> ProductOut:
    im, _ = await read_image(image, svc.settings.max_upload_bytes)
    return product_out(svc.catalog.create(db, sku=sku, name=name, brand=brand, category=category, image=im))


@router.post("/products/{product_id}/views", response_model=ProductOut, dependencies=write, tags=["products"])
async def add_product_view(
    product_id: int,
    view: str = Form(..., pattern=r"^[a-z0-9_-]{1,32}$"),
    image: UploadFile = File(...),
    svc: Services = Depends(get_services),
    db: Session = Depends(get_db),
) -> ProductOut:
    im, _ = await read_image(image, svc.settings.max_upload_bytes)
    return product_out(svc.catalog.add_view(db, product_id, view, im))


@router.get("/products", response_model=ProductList, tags=["products"])
def list_products(
    q: str | None = None,
    category: str | None = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    svc: Services = Depends(get_services),
    db: Session = Depends(get_db),
) -> ProductList:
    items, total = svc.catalog.list(db, q=q, category=category, limit=limit, offset=offset)
    return ProductList(items=[product_out(p) for p in items], total=total)


@router.get("/products/{product_id}", response_model=ProductOut, tags=["products"])
def get_product(product_id: int, svc: Services = Depends(get_services), db: Session = Depends(get_db)) -> ProductOut:
    return product_out(svc.catalog.get(db, product_id))


@router.delete("/products/{product_id}", status_code=204, dependencies=write, tags=["products"])
def delete_product(product_id: int, svc: Services = Depends(get_services), db: Session = Depends(get_db)) -> None:
    svc.catalog.delete(db, product_id)


# --- search -------------------------------------------------------------------------------------
def _k(svc: Services, k: int | None) -> int:
    return min(k or svc.settings.search_default_k, svc.settings.search_max_k)


@router.post("/search/image", response_model=SearchResponse, tags=["search"])
async def search_image(
    image: UploadFile = File(...),
    k: int | None = Form(None, ge=1),
    category: str | None = Form(None),
    brand: str | None = Form(None),
    svc: Services = Depends(get_services),
    db: Session = Depends(get_db),
) -> SearchResponse:
    im, _ = await read_image(image, svc.settings.max_upload_bytes)
    ranked, ms = svc.search.by_image(db, im, _k(svc, k), Filters(category, brand))
    return SearchResponse(
        query_type="image",
        model=svc.registry.embedder.name,
        latency_ms=round(ms, 2),
        results=[
            SearchHit(
                product=product_out(r.product),
                score=round(r.score, 5),
                similarity=round(r.similarity, 5),
                classifier_prob=r.classifier_prob,
            )
            for r in ranked
        ],
    )


@router.get("/search/text", response_model=SearchResponse, tags=["search"])
def search_text(
    q: str = Query(..., min_length=1, max_length=200),
    k: int | None = Query(None, ge=1),
    category: str | None = None,
    brand: str | None = None,
    svc: Services = Depends(get_services),
    db: Session = Depends(get_db),
) -> SearchResponse:
    ranked, ms = svc.search.by_text(db, q, _k(svc, k), Filters(category, brand))
    return SearchResponse(
        query_type="text",
        model=svc.registry.embedder.name,
        latency_ms=round(ms, 2),
        results=[
            SearchHit(product=product_out(r.product), score=round(r.score, 5), similarity=round(r.similarity, 5))
            for r in ranked
        ],
    )


# --- shelf --------------------------------------------------------------------------------------
@router.post("/shelf/analyze", response_model=ShelfScanOut, status_code=201, dependencies=write, tags=["shelf"])
async def analyze_shelf(
    image: UploadFile = File(...),
    store_id: str | None = Form(None, max_length=64),
    aisle: str | None = Form(None, max_length=64),
    svc: Services = Depends(get_services),
    db: Session = Depends(get_db),
) -> ShelfScanOut:
    im, _ = await read_image(image, svc.settings.max_upload_bytes)
    return scan_out(svc.shelf.analyze(db, im, store_id, aisle))


@router.get("/shelf/scans", response_model=list[ShelfScanBrief], tags=["shelf"])
def list_scans(
    store_id: str | None = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    svc: Services = Depends(get_services),
    db: Session = Depends(get_db),
) -> list[ShelfScanBrief]:
    return [ShelfScanBrief.model_validate(s) for s in svc.shelf.list(db, store_id, limit, offset)]


@router.get("/shelf/scans/{scan_id}", response_model=ShelfScanOut, tags=["shelf"])
def get_scan(scan_id: int, svc: Services = Depends(get_services), db: Session = Depends(get_db)) -> ShelfScanOut:
    return scan_out(svc.shelf.get(db, scan_id))


# --- evaluation runs ----------------------------------------------------------------------------
@router.post("/evals", response_model=EvalRunOut, status_code=201, dependencies=write, tags=["evals"])
def create_eval(body: EvalRunIn, db: Session = Depends(get_db)) -> EvalRunOut:
    run = EvalRun(**body.model_dump())
    db.add(run)
    db.commit()
    db.refresh(run)
    return EvalRunOut.model_validate(run)


@router.get("/evals", response_model=list[EvalRunOut], tags=["evals"])
def list_evals(
    task: str | None = None, limit: int = Query(100, ge=1, le=500), db: Session = Depends(get_db)
) -> list[EvalRunOut]:
    stmt = select(EvalRun).order_by(EvalRun.created_at.desc(), EvalRun.id.desc()).limit(limit)
    if task:
        stmt = stmt.where(EvalRun.task == task)
    return [EvalRunOut.model_validate(r) for r in db.scalars(stmt).all()]


@router.get("/evals/{run_id}", response_model=EvalRunOut, tags=["evals"])
def get_eval(run_id: int, db: Session = Depends(get_db)) -> EvalRunOut:
    run = db.get(EvalRun, run_id)
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Eval run not found")
    return EvalRunOut.model_validate(run)
