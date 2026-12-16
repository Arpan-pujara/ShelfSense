"""Detection data preparation.

Sub-commands
------------
sku110k   Convert SKU-110K annotation CSVs (product boxes) to YOLO labels.
coco      Convert a COCO export (e.g. from CVAT / Label Studio) with ``product`` and ``gap``
          categories to YOLO labels.
split     Split images by *store* so the test set is a set of stores never seen in training,
          then write ``train.txt``/``val.txt``/``test.txt`` and an Ultralytics ``data.yaml``.

Examples
--------
python -m shelfsense_ml.prepare_detection coco --coco annotations.json --images data/shelves/images
python -m shelfsense_ml.prepare_detection split --manifest data/shelves/manifest.csv \
       --root data/shelves --heldout-stores store-17 store-23 --val-frac 0.1
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from shelfsense_ml.common import DETECTION_CLASSES, label_path_for, log, setup_logging, write_yolo_labels

SKU110K_COLUMNS = ["image_name", "x1", "y1", "x2", "y2", "class", "image_width", "image_height"]


def convert_sku110k(csv_path: Path, images_dir: Path) -> int:
    per_image: dict[str, list[list[float]]] = defaultdict(list)
    sizes: dict[str, tuple[int, int]] = {}
    with csv_path.open() as f:
        for row in csv.reader(f):
            if not row or row[0] == "image_name":
                continue
            rec = dict(zip(SKU110K_COLUMNS, row, strict=False))
            per_image[rec["image_name"]].append([float(rec[k]) for k in ("x1", "y1", "x2", "y2")])
            sizes[rec["image_name"]] = (int(rec["image_width"]), int(rec["image_height"]))
    for name, boxes in per_image.items():
        w, h = sizes[name]
        arr = np.array(boxes)
        write_yolo_labels(label_path_for(images_dir / name), arr, np.zeros(len(arr), int), w, h)
    log.info("sku110k: wrote labels for %d images", len(per_image))
    return len(per_image)


def convert_coco(coco_path: Path, images_dir: Path) -> int:
    coco = json.loads(coco_path.read_text())
    cat_map = {}
    for cat in coco["categories"]:
        name = cat["name"].lower()
        if name not in DETECTION_CLASSES:
            raise ValueError(f"unexpected category {name!r}; expected one of {DETECTION_CLASSES}")
        cat_map[cat["id"]] = DETECTION_CLASSES.index(name)
    anns: dict[int, list[dict]] = defaultdict(list)
    for a in coco["annotations"]:
        anns[a["image_id"]].append(a)
    for img in coco["images"]:
        boxes = np.array(
            [
                [a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                for a in anns[img["id"]]
            ]
        ).reshape(-1, 4)
        labels = np.array([cat_map[a["category_id"]] for a in anns[img["id"]]], int)
        write_yolo_labels(label_path_for(images_dir / img["file_name"]), boxes, labels, img["width"], img["height"])
    log.info("coco: wrote labels for %d images", len(coco["images"]))
    return len(coco["images"])


def split_by_store(
    manifest: Path,
    root: Path,
    heldout_stores: list[str] | None,
    heldout_frac: float,
    val_frac: float,
    seed: int = 0,
) -> dict[str, list[str]]:
    """manifest.csv columns: ``image`` (path relative to root/images), ``store_id``."""
    by_store: dict[str, list[str]] = defaultdict(list)
    with manifest.open() as f:
        for row in csv.DictReader(f):
            by_store[row["store_id"]].append(str((root / "images" / row["image"]).resolve()))
    stores = sorted(by_store)
    rng = random.Random(seed)
    if heldout_stores:
        missing = set(heldout_stores) - set(stores)
        if missing:
            raise ValueError(f"held-out stores not in manifest: {sorted(missing)}")
        test_stores = set(heldout_stores)
    else:
        shuffled = stores[:]
        rng.shuffle(shuffled)
        test_stores = set(shuffled[: max(1, round(len(stores) * heldout_frac))])
    train_pool = [img for s in stores if s not in test_stores for img in by_store[s]]
    rng.shuffle(train_pool)
    n_val = max(1, round(len(train_pool) * val_frac)) if train_pool else 0
    splits = {
        "train": sorted(train_pool[n_val:]),
        "val": sorted(train_pool[:n_val]),
        "test": sorted(img for s in sorted(test_stores) for img in by_store[s]),
    }
    for name, items in splits.items():
        (root / f"{name}.txt").write_text("\n".join(items) + "\n")
    data_yaml = {
        "path": str(root.resolve()),
        "train": "train.txt",
        "val": "val.txt",
        "test": "test.txt",
        "names": dict(enumerate(DETECTION_CLASSES)),
    }
    (root / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    (root / "split.json").write_text(
        json.dumps(
            {"test_stores": sorted(test_stores), "seed": seed, **{k: len(v) for k, v in splits.items()}}, indent=2
        )
    )
    log.info(
        "split: test stores=%s train=%d val=%d test=%d",
        sorted(test_stores),
        len(splits["train"]),
        len(splits["val"]),
        len(splits["test"]),
    )
    return splits


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("sku110k")
    a.add_argument("--csv", type=Path, required=True)
    a.add_argument("--images", type=Path, required=True)
    b = sub.add_parser("coco")
    b.add_argument("--coco", type=Path, required=True)
    b.add_argument("--images", type=Path, required=True)
    c = sub.add_parser("split")
    c.add_argument("--manifest", type=Path, required=True)
    c.add_argument("--root", type=Path, required=True)
    c.add_argument("--heldout-stores", nargs="*")
    c.add_argument("--heldout-frac", type=float, default=0.2)
    c.add_argument("--val-frac", type=float, default=0.1)
    c.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "sku110k":
        convert_sku110k(args.csv, args.images)
    elif args.cmd == "coco":
        convert_coco(args.coco, args.images)
    else:
        split_by_store(args.manifest, args.root, args.heldout_stores, args.heldout_frac, args.val_frac, args.seed)


if __name__ == "__main__":
    main()
