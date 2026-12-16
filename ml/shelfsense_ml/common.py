"""Shared helpers: config loading, YOLO label IO, and registering eval runs with the API."""

from __future__ import annotations

import json
import logging
import os
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import yaml

log = logging.getLogger("shelfsense_ml")
DETECTION_CLASSES = ("product", "gap")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    """Load YAML and apply ``a.b.c=value`` overrides (values parsed as YAML)."""
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    for item in overrides or []:
        key, _, raw = item.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(raw)
    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def git_version() -> str:
    try:
        cmd = ["git", "rev-parse", "--short", "HEAD"]
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return "nogit"


def label_path_for(image_path: Path) -> Path:
    """YOLO convention: .../images/x.jpg -> .../labels/x.txt"""
    parts = list(image_path.parts)
    if "images" in parts:
        parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_yolo_labels(path: Path, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Return xyxy pixel boxes and int labels from a YOLO txt file (missing file = no objects)."""
    if not path.exists():
        return np.zeros((0, 4)), np.zeros(0, int)
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        return np.zeros((0, 4)), np.zeros(0, int)
    arr = np.array(rows, dtype=np.float64)
    cls, cx, cy, w, h = arr.T
    boxes = np.stack([(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height], 1)
    return boxes, cls.astype(int)


def write_yolo_labels(path: Path, boxes: np.ndarray, labels: np.ndarray, width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for (x1, y1, x2, y2), c in zip(boxes, labels, strict=True):
        x1, x2 = np.clip([x1, x2], 0, width)
        y1, y2 = np.clip([y1, y2], 0, height)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        lines.append(
            f"{int(c)} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
            f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"
        )
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def register_eval(payload: dict[str, Any], api_url: str | None, api_key: str | None = None) -> None:
    """POST an eval run to the ShelfSense API so it shows up in the dashboard."""
    if not api_url:
        return
    import httpx

    headers = {"X-API-Key": api_key} if api_key else {}
    r = httpx.post(f"{api_url.rstrip('/')}/api/v1/evals", json=payload, headers=headers, timeout=30)
    r.raise_for_status()
    log.info("registered eval run id=%s", r.json()["id"])


def write_report(payload: dict[str, Any], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=float))
    log.info("wrote report %s", out)
