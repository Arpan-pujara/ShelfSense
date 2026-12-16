"""Shelf detector: products and out-of-stock gaps.

``RTDETRDetector`` loads an Ultralytics RT-DETR checkpoint trained by
``ml/shelfsense_ml/train_detector.py`` with classes ``{0: product, 1: gap}``.
``GridHeuristicDetector`` is a classical-CV stand-in used in stub mode: it splits the shelf
into rows/facings and marks low-texture cells as gaps. It is only for demos and CI.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

LABELS = ("product", "gap")


@dataclass(frozen=True)
class Box:
    label: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


class Detector(Protocol):
    version: str

    def detect(self, image: Image.Image) -> list[Box]: ...


class RTDETRDetector:
    def __init__(
        self, weights: Path, conf: float = 0.25, iou: float = 0.6, imgsz: int = 1024, device: str = "auto"
    ) -> None:
        from ultralytics import RTDETR

        self.model = RTDETR(str(weights))
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        self.device = None if device == "auto" else device
        self.names: dict[int, str] = {int(k): v for k, v in self.model.names.items()}
        self.version = f"rtdetr:{weights.parent.name}/{weights.name}"
        log.info("loaded detector", extra={"ctx_version": self.version, "ctx_names": self.names})

    def detect(self, image: Image.Image) -> list[Box]:
        res = self.model.predict(
            image.convert("RGB"), conf=self.conf, iou=self.iou, imgsz=self.imgsz, device=self.device, verbose=False
        )[0]
        boxes = res.boxes
        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        conf = boxes.conf.cpu().numpy()
        return [
            Box(self.names.get(int(c), str(c)), float(s), *map(float, b))
            for b, c, s in zip(xyxy, cls, conf, strict=True)
        ]


class GridHeuristicDetector:
    """Deterministic demo detector. Not a substitute for a trained model."""

    version = "stub-grid-heuristic-v1"

    def __init__(self, rows: int | None = None, gap_std_threshold: float = 12.0, facing_aspect: float = 0.7) -> None:
        self.rows = rows
        self.gap_std_threshold = gap_std_threshold
        self.facing_aspect = facing_aspect  # facing width / shelf-row height

    def detect(self, image: Image.Image) -> list[Box]:
        gray = np.asarray(image.convert("L"), np.float32)
        out: list[Box] = []
        for y1, y2 in self._bands(gray):
            row_h = y2 - y1
            band = gray[int(y1) : int(y2)]
            col_std = band.std(axis=0)  # vertical texture per pixel column
            win = max(3, int(row_h * 0.05))
            col_std = np.convolve(col_std, np.ones(win) / win, mode="same")
            runs = self._runs(col_std < self.gap_std_threshold, min_w=int(row_h * 0.15))
            # an empty slot is at least ~half a facing wide; narrower blank strips are spacing between packs
            min_gap = row_h * self.facing_aspect * 0.6
            runs = self._absorb_narrow_gaps(runs, min_gap)
            for x1, x2, is_gap in runs:
                n = max(1, round((x2 - x1) / (row_h * self.facing_aspect)))
                step = (x2 - x1) / n
                for i in range(n):
                    a, b = x1 + i * step, x1 + (i + 1) * step
                    std = float(band[:, int(a) : int(b)].std())
                    ratio = std / (4 * self.gap_std_threshold)
                    score = float(np.clip(1.0 - ratio, 0.05, 0.99) if is_gap else np.clip(ratio, 0.3, 0.95))
                    out.append(Box("gap" if is_gap else "product", round(score, 4), a, y1, b, y2))
        return out

    def _bands(self, gray: np.ndarray) -> list[tuple[float, float]]:
        """Shelf rows: split on full-width uniform strips (shelf edges); else fall back to a fixed count."""
        h, w = gray.shape
        if self.rows is None:
            row_std = np.convolve(gray.std(axis=1), np.ones(3) / 3, mode="same")
            runs = [
                r
                for r in self._runs(row_std < self.gap_std_threshold / 2, min_w=max(2, int(h * 0.01)))
                if not r[2] and r[1] - r[0] >= h * 0.08
            ]
            # a single band spanning the image means no shelf edges were found: use the fallback
            if runs and not (len(runs) == 1 and runs[0][1] - runs[0][0] > 0.9 * h):
                return [(a, b) for a, b, _ in runs]
        rows = self.rows or max(1, min(6, round(h / max(w / 4, 1))))
        return [(r * h / rows, (r + 1) * h / rows) for r in range(rows)]

    @staticmethod
    def _absorb_narrow_gaps(runs: list[tuple[float, float, bool]], min_gap: float) -> list[tuple[float, float, bool]]:
        out: list[list] = []
        for a, b, g in runs:
            g = g and (b - a) >= min_gap
            if out and out[-1][2] == g:
                out[-1][1] = b
            else:
                out.append([a, b, g])
        return [(a, b, g) for a, b, g in out]

    @staticmethod
    def _runs(mask: np.ndarray, min_w: int) -> list[tuple[float, float, bool]]:
        """Contiguous runs of equal mask value; runs narrower than ``min_w`` take a neighbour's label."""
        runs: list[list] = []
        start = 0
        for i in range(1, len(mask) + 1):
            if i == len(mask) or mask[i] != mask[start]:
                runs.append([start, i, bool(mask[start])])
                start = i
        for j, run in enumerate(runs):
            if run[1] - run[0] < min_w and len(runs) > 1:
                run[2] = runs[j - 1][2] if j > 0 else runs[j + 1][2]
        merged: list[list] = []
        for run in runs:
            if merged and merged[-1][2] == run[2]:
                merged[-1][1] = run[1]
            else:
                merged.append(run)
        return [(float(a), float(b), g) for a, b, g in merged]
