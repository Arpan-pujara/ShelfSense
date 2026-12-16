"""Initial schema: catalog, pgvector embeddings (HNSW), shelf scans, eval runs.

Revision ID: 0001
Revises:
Create Date: 2026-12-16
"""

import sqlalchemy as sa
from pgvector.sqlalchemy import Vector

from alembic import op
from app.core.config import get_settings

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

DIM = get_settings().embedding_dim
TS = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "products",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("sku", sa.String(64), nullable=False),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("brand", sa.String(128)),
        sa.Column("category", sa.String(128)),
        sa.Column("image_path", sa.Text),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_products_sku", "products", ["sku"], unique=True)
    op.create_index("ix_products_brand", "products", ["brand"])
    op.create_index("ix_products_category", "products", ["category"])

    op.create_table(
        "product_embeddings",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("product_id", sa.Integer, sa.ForeignKey("products.id", ondelete="CASCADE"), nullable=False),
        sa.Column("model_name", sa.String(128), nullable=False),
        sa.Column("view", sa.String(32), nullable=False, server_default="front"),
        sa.Column("embedding", Vector(DIM), nullable=False),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("product_id", "model_name", "view", name="uq_embedding_view"),
    )
    op.create_index("ix_product_embeddings_product_id", "product_embeddings", ["product_id"])
    op.create_index("ix_product_embeddings_model_name", "product_embeddings", ["model_name"])
    op.execute(
        "CREATE INDEX ix_product_embeddings_hnsw ON product_embeddings "
        "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 128)"
    )

    op.create_table(
        "shelf_scans",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("store_id", sa.String(64)),
        sa.Column("aisle", sa.String(64)),
        sa.Column("image_path", sa.Text),
        sa.Column("width", sa.Integer, nullable=False),
        sa.Column("height", sa.Integer, nullable=False),
        sa.Column("n_products", sa.Integer, nullable=False, server_default="0"),
        sa.Column("n_gaps", sa.Integer, nullable=False, server_default="0"),
        sa.Column("oos_ratio", sa.Float, nullable=False, server_default="0"),
        sa.Column("latency_ms", sa.Float, nullable=False, server_default="0"),
        sa.Column("model_version", sa.String(128), nullable=False),
        sa.Column("summary", sa.JSON, nullable=False),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_shelf_scans_store_id", "shelf_scans", ["store_id"])
    op.create_index("ix_shelf_scans_created_at", "shelf_scans", ["created_at"])

    op.create_table(
        "detections",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("scan_id", sa.Integer, sa.ForeignKey("shelf_scans.id", ondelete="CASCADE"), nullable=False),
        sa.Column("label", sa.String(32), nullable=False),
        sa.Column("score", sa.Float, nullable=False),
        sa.Column("x1", sa.Float, nullable=False),
        sa.Column("y1", sa.Float, nullable=False),
        sa.Column("x2", sa.Float, nullable=False),
        sa.Column("y2", sa.Float, nullable=False),
        sa.Column("sku", sa.String(64)),
        sa.Column("sku_confidence", sa.Float),
    )
    op.create_index("ix_detections_scan_id", "detections", ["scan_id"])

    op.create_table(
        "eval_runs",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("task", sa.String(32), nullable=False),
        sa.Column("model_name", sa.String(128), nullable=False),
        sa.Column("model_version", sa.String(128), nullable=False),
        sa.Column("dataset", sa.String(128), nullable=False),
        sa.Column("split", sa.String(64), nullable=False),
        sa.Column("metrics", sa.JSON, nullable=False),
        sa.Column("per_class", sa.JSON, nullable=False),
        sa.Column("curves", sa.JSON, nullable=False),
        sa.Column("notes", sa.Text),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_eval_runs_task", "eval_runs", ["task"])
    op.create_index("ix_eval_runs_created_at", "eval_runs", ["created_at"])


def downgrade() -> None:
    for table in ("eval_runs", "detections", "shelf_scans", "product_embeddings", "products"):
        op.drop_table(table)
