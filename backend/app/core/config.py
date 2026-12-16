"""Application settings, loaded from environment variables (prefix ``SHELFSENSE_``)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SHELFSENSE_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- service -------------------------------------------------------------
    env: Literal["dev", "test", "staging", "prod"] = "dev"
    app_name: str = "ShelfSense"
    api_prefix: str = "/api/v1"
    log_level: str = "INFO"
    log_json: bool = True
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])
    api_key: str | None = None  # when set, write endpoints require X-API-Key
    max_upload_mb: int = 10
    media_dir: Path = Path("./media")

    # --- database / vector store ----------------------------------------------
    database_url: str = "postgresql+psycopg://shelfsense:shelfsense@localhost:5432/shelfsense"
    vector_store: Literal["pgvector", "memory"] = "pgvector"
    db_pool_size: int = 10
    hnsw_ef_search: int = 64

    # --- models ---------------------------------------------------------------
    # "hf" loads real models (CLIP/SigLIP, ViT, RT-DETR); "stub" uses light deterministic
    # stand-ins so the API runs in CI and on machines without torch.
    model_backend: Literal["hf", "stub"] = "hf"
    allow_stub_fallback: bool = True  # fall back to stubs if real models fail to load
    device: str = "auto"  # auto | cpu | cuda | mps

    embedding_model: str = "google/siglip-base-patch16-224"
    embedding_dim: int = 768

    classifier_dir: Path | None = Path("./models/classifier")  # timm checkpoint + labels.json
    classifier_min_confidence: float = 0.35

    detector_weights: Path | None = Path("./models/detector/best.pt")  # ultralytics RT-DETR
    detector_conf: float = 0.25
    detector_iou: float = 0.6
    detector_imgsz: int = 1024

    # --- search ---------------------------------------------------------------
    search_default_k: int = 10
    search_max_k: int = 100
    rerank_with_classifier: bool = True

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_csv(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip().startswith("["):
            return [s.strip() for s in v.split(",") if s.strip()]
        return v

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
