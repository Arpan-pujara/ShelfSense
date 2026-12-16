"""Evaluate a detector on the held-out store split: mAP@50 and recall (per class + overall).

python -m shelfsense_ml.evaluate_detector --weights ../models/detector/best.pt \
    --data data/shelves/data.yaml --split test --api-url http://localhost:8000

Predictions are produced with low confidence (0.001) so the PR curve is complete; recall and
precision are reported at the operating threshold ``--conf`` (the value the API serves with).
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from shelfsense_ml.common import (
    DETECTION_CLASSES,
    label_path_for,
    log,
    read_yolo_labels,
    register_eval,
    setup_logging,
    write_report,
)
from shelfsense_ml.metrics import DetectionReport, ImageDetections, evaluate_detections

Predictor = Callable[[Image.Image], tuple[np.ndarray, np.ndarray, np.ndarray]]  # boxes, labels, scores


def split_images(data_yaml: Path, split: str) -> list[Path]:
    data = yaml.safe_load(data_yaml.read_text())
    root = Path(data.get("path", data_yaml.parent))
    entry = root / data[split]
    if entry.is_file():
        return [Path(p) if Path(p).is_absolute() else root / p for p in entry.read_text().split() if p]
    return sorted(p for p in entry.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})


def collect(images: Iterable[Path], predict: Predictor) -> list[ImageDetections]:
    out = []
    for path in images:
        im = Image.open(path).convert("RGB")
        gt_boxes, gt_labels = read_yolo_labels(label_path_for(path), *im.size)
        boxes, labels, scores = predict(im)
        out.append(ImageDetections(gt_boxes, gt_labels, boxes, labels, scores))
    return out


def ultralytics_predictor(weights: Path, imgsz: int, iou_nms: float) -> Predictor:
    from ultralytics import RTDETR

    model = RTDETR(str(weights))

    def predict(im: Image.Image):
        r = model.predict(im, conf=0.001, iou=iou_nms, imgsz=imgsz, verbose=False)[0].boxes
        return r.xyxy.cpu().numpy(), r.cls.cpu().numpy().astype(int), r.conf.cpu().numpy()

    return predict


def api_predictor(api_url: str) -> Predictor:
    """Evaluate whatever detector the running service is serving (end-to-end check)."""
    import io

    import httpx

    client = httpx.Client(timeout=120, headers={"X-API-Key": os.environ.get("SHELFSENSE_API_KEY", "")})
    names = list(DETECTION_CLASSES)

    def predict(im: Image.Image):
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=95)
        r = (
            client.post(
                f"{api_url.rstrip('/')}/api/v1/shelf/analyze",
                data={"store_id": "eval"},
                files={"image": ("eval.jpg", buf.getvalue(), "image/jpeg")},
            )
            .raise_for_status()
            .json()
        )
        d = r["detections"]
        boxes = np.array([[x["x1"], x["y1"], x["x2"], x["y2"]] for x in d]).reshape(-1, 4)
        return boxes, np.array([names.index(x["label"]) for x in d], int), np.array([x["score"] for x in d])

    return predict


def build_payload(
    report: DetectionReport, model_version: str, dataset: str, split: str, conf: float, model_name: str = "rtdetr"
) -> dict:
    return {
        "task": "detection",
        "model_name": model_name,
        "model_version": model_version,
        "dataset": dataset,
        "split": f"{split} (held-out stores)",
        "metrics": {**report.as_metrics(), "n_images": report.n_images, "conf_threshold": conf},
        "per_class": report.per_class,
        "curves": {"pr": report.pr_curves},
        "notes": "mAP@50: all-point interpolated AP at IoU 0.5; recall/precision at the serving threshold.",
    }


def evaluate(
    weights: Path | None,
    data_yaml: Path,
    split: str = "test",
    conf: float = 0.25,
    iou_nms: float = 0.6,
    imgsz: int = 1024,
    out: Path = Path("reports/detector_heldout.json"),
    api_url: str | None = None,
    model_version: str | None = None,
    via_api: bool = False,
    dataset: str | None = None,
) -> DetectionReport:
    images = split_images(data_yaml, split)
    if via_api:
        if not api_url:
            raise ValueError("--via-api requires --api-url")
        predictor, source = api_predictor(api_url), f"api:{api_url}"
    else:
        if weights is None:
            raise ValueError("--weights is required unless --via-api is set")
        predictor, source = ultralytics_predictor(weights, imgsz, iou_nms), str(weights)
    log.info("evaluating %s on %d %s images", source, len(images), split)
    dets = collect(images, predictor)
    report = evaluate_detections(dets, DETECTION_CLASSES, iou_threshold=0.5, conf_threshold=conf)
    log.info("mAP@50=%.4f recall=%.4f precision=%.4f", report.map50, report.recall, report.precision)
    payload = build_payload(
        report,
        model_version or (weights.stem if weights else source),
        dataset or data_yaml.parent.name,
        split,
        conf,
        model_name="served-detector" if via_api else "rtdetr",
    )
    write_report(payload, out)
    register_eval(payload, api_url, os.environ.get("SHELFSENSE_API_KEY"))
    return report


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--via-api", action="store_true", help="evaluate the detector served by --api-url")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou-nms", type=float, default=0.6)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--out", type=Path, default=Path("reports/detector_heldout.json"))
    ap.add_argument("--api-url", default=os.environ.get("SHELFSENSE_API_URL"))
    ap.add_argument("--model-version")
    ap.add_argument("--dataset", help="dataset name shown in reports (default: data dir name)")
    a = ap.parse_args()
    evaluate(
        a.weights, a.data, a.split, a.conf, a.iou_nms, a.imgsz, a.out, a.api_url, a.model_version, a.via_api, a.dataset
    )


if __name__ == "__main__":
    main()
