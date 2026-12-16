"""Builds and holds the model objects used by the services."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from app.core.config import Settings
from app.ml.classifier import ViTSkuClassifier
from app.ml.detector import Detector, GridHeuristicDetector, RTDETRDetector
from app.ml.embedder import Embedder, HFEmbedder, StubEmbedder

log = logging.getLogger(__name__)


@dataclass
class ModelRegistry:
    embedder: Embedder
    detector: Detector
    classifier: ViTSkuClassifier | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def versions(self) -> dict[str, str | None]:
        return {
            "embedder": self.embedder.name,
            "detector": self.detector.version,
            "classifier": self.classifier.version if self.classifier else None,
        }

    @property
    def is_stub(self) -> bool:
        return self.embedder.name.startswith("stub") or self.detector.version.startswith("stub")


def _fail(settings: Settings, what: str, exc: Exception, warnings: list[str]) -> None:
    msg = f"{what} unavailable: {type(exc).__name__}: {exc}"
    if not settings.allow_stub_fallback:
        raise RuntimeError(msg) from exc
    log.warning(msg + " -- falling back to stub")
    warnings.append(msg)


def build_registry(settings: Settings) -> ModelRegistry:
    warnings: list[str] = []
    if settings.model_backend == "stub":
        return ModelRegistry(StubEmbedder(settings.embedding_dim), GridHeuristicDetector(), None, warnings)

    embedder: Embedder
    try:
        embedder = HFEmbedder(settings.embedding_model, settings.device)
        if embedder.dim != settings.embedding_dim:
            raise ValueError(
                f"model dim {embedder.dim} != SHELFSENSE_EMBEDDING_DIM {settings.embedding_dim}; "
                "update the setting and re-run migrations"
            )
    except Exception as exc:  # noqa: BLE001
        _fail(settings, "embedder", exc, warnings)
        embedder = StubEmbedder(settings.embedding_dim)

    detector: Detector
    try:
        if not settings.detector_weights or not settings.detector_weights.exists():
            raise FileNotFoundError(str(settings.detector_weights))
        detector = RTDETRDetector(
            settings.detector_weights,
            settings.detector_conf,
            settings.detector_iou,
            settings.detector_imgsz,
            settings.device,
        )
    except Exception as exc:  # noqa: BLE001
        _fail(settings, "detector", exc, warnings)
        detector = GridHeuristicDetector()

    classifier: ViTSkuClassifier | None = None
    if settings.classifier_dir and (settings.classifier_dir / "model.pt").exists():
        try:
            classifier = ViTSkuClassifier(settings.classifier_dir, settings.device)
        except Exception as exc:  # noqa: BLE001
            _fail(settings, "classifier", exc, warnings)
    else:
        warnings.append("classifier checkpoint not found; SKU assignment uses embedding kNN only")

    return ModelRegistry(embedder, detector, classifier, warnings)
