"""Integration tests against real Postgres + pgvector. Skipped unless SHELFSENSE_TEST_PG_URL is set."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from app.db.models import Product
from app.vectorstore import Filters, PgVectorStore

PG_URL = os.environ.get("SHELFSENSE_TEST_PG_URL")
pytestmark = pytest.mark.skipif(not PG_URL, reason="SHELFSENSE_TEST_PG_URL not set")
BACKEND = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def engine():
    env = {**os.environ, "SHELFSENSE_DATABASE_URL": PG_URL}
    subprocess.run([sys.executable, "-m", "alembic", "downgrade", "base"], cwd=BACKEND, env=env, check=False)
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=BACKEND, env=env, check=True)
    eng = create_engine(PG_URL)
    yield eng
    eng.dispose()


def _unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v)).astype(np.float32)


def test_hnsw_index_exists(engine) -> None:
    with engine.connect() as c:
        idx = c.execute(text("SELECT indexdef FROM pg_indexes WHERE indexname='ix_product_embeddings_hnsw'")).scalar()
    assert idx and "hnsw" in idx and "vector_cosine_ops" in idx


def test_pgvector_upsert_search_filter_delete(engine) -> None:
    store = PgVectorStore()
    dim = 768
    rng = np.random.default_rng(0)
    base = [_unit(rng.standard_normal(dim)) for _ in range(5)]
    with Session(engine) as db:
        db.execute(text("TRUNCATE products RESTART IDENTITY CASCADE"))
        prods = [Product(sku=f"P{i}", name=f"p{i}", category="a" if i < 3 else "b") for i in range(5)]
        db.add_all(prods)
        db.flush()
        for p, v in zip(prods, base, strict=True):
            store.upsert(db, p.id, "m", "front", v)
            store.upsert(db, p.id, "m", "side", _unit(v + 0.3 * _unit(rng.standard_normal(dim))))
        store.upsert(db, prods[0].id, "m", "front", base[0])  # idempotent upsert
        db.commit()

        q = _unit(base[3] + 0.05 * _unit(rng.standard_normal(dim)))
        hits = store.search(db, "m", q, k=3)
        assert hits[0].product_id == prods[3].id and hits[0].score > 0.9
        assert len({h.product_id for h in hits}) == 3  # deduped across views

        hits = store.search(db, "m", q, k=5, filters=Filters(category="a"))
        assert {h.product_id for h in hits} <= {p.id for p in prods[:3]}

        store.delete_product(db, prods[3].id)
        db.commit()
        assert prods[3].id not in {h.product_id for h in store.search(db, "m", q, k=5)}
