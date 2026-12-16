"""Train an RT-DETR shelf detector (classes: product, gap) with Ultralytics.

python -m shelfsense_ml.train_detector --config configs/detector.yaml [train.epochs=50 ...]

After training, the best checkpoint is evaluated on the held-out store split with
``evaluate_detector`` (our own mAP@50 / recall implementation) and the report is optionally
registered with the API so it appears in the dashboard.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from shelfsense_ml.common import git_version, load_config, log, seed_everything, setup_logging
from shelfsense_ml.evaluate_detector import evaluate


def train(cfg: dict) -> Path:
    from ultralytics import RTDETR

    seed_everything(cfg.get("seed", 0))
    data_yaml = Path(cfg["data"]).resolve()
    t = cfg["train"]
    model = RTDETR(cfg.get("model", "rtdetr-l.pt"))
    results = model.train(
        data=str(data_yaml),
        epochs=t.get("epochs", 80),
        imgsz=t.get("imgsz", 1024),
        batch=t.get("batch", 8),
        lr0=t.get("lr0", 1e-4),
        lrf=t.get("lrf", 0.01),
        weight_decay=t.get("weight_decay", 1e-4),
        warmup_epochs=t.get("warmup_epochs", 3),
        cos_lr=True,
        patience=t.get("patience", 15),
        workers=t.get("workers", 8),
        device=t.get("device"),
        amp=t.get("amp", True),
        seed=cfg.get("seed", 0),
        deterministic=False,
        project=cfg.get("project", "runs/detector"),
        name=cfg.get("name", "rtdetr"),
        exist_ok=True,
        # shelf images: no vertical flips; mild colour/scale jitter; mosaic helps small/dense items
        fliplr=t.get("fliplr", 0.5),
        flipud=0.0,
        degrees=t.get("degrees", 2.0),
        scale=t.get("scale", 0.3),
        hsv_h=0.01,
        hsv_s=0.4,
        hsv_v=0.3,
        mosaic=t.get("mosaic", 0.5),
    )
    best = Path(results.save_dir) / "weights" / "best.pt"
    out_dir = Path(cfg.get("export_dir", "../models/detector"))
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, out_dir / "best.pt")
    log.info("best checkpoint copied to %s", out_dir / "best.pt")
    return out_dir / "best.pt"


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*", help="key.path=value")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    weights = train(cfg)
    ev = cfg.get("eval", {})
    evaluate(
        weights=weights,
        data_yaml=Path(cfg["data"]),
        split=ev.get("split", "test"),
        conf=ev.get("conf", 0.25),
        iou_nms=ev.get("iou_nms", 0.6),
        imgsz=cfg["train"].get("imgsz", 1024),
        out=Path(ev.get("report", "reports/detector_heldout.json")),
        api_url=ev.get("api_url"),
        model_version=f"{cfg.get('name', 'rtdetr')}@{git_version()}",
    )


if __name__ == "__main__":
    main()
