"""Cut SKU-labelled product boxes out of shelf images to build the classifier dataset.

python -m shelfsense_ml.extract_crops --boxes data/sku_boxes.csv --images data/shelves/images \
    --out data/crops --min-size 24

``boxes.csv`` columns: ``image,x1,y1,x2,y2,sku,store_id`` (pixel xyxy). Writes
``out/<sku>/<image-stem>_<i>.jpg`` plus ``out/crops.csv`` (``path,sku,store_id``).
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from PIL import Image

from shelfsense_ml.common import log, setup_logging


def extract(boxes_csv: Path, images_dir: Path, out: Path, min_size: int = 24, pad: float = 0.03) -> int:
    by_image: dict[str, list[dict]] = defaultdict(list)
    with boxes_csv.open() as f:
        for row in csv.DictReader(f):
            by_image[row["image"]].append(row)
    out.mkdir(parents=True, exist_ok=True)
    written: list[tuple[str, str, str]] = []
    for name, rows in by_image.items():
        im = Image.open(images_dir / name).convert("RGB")
        W, H = im.size
        for i, r in enumerate(rows):
            x1, y1, x2, y2 = (float(r[k]) for k in ("x1", "y1", "x2", "y2"))
            if min(x2 - x1, y2 - y1) < min_size:
                continue
            pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
            crop = im.crop((max(0, x1 - pw), max(0, y1 - ph), min(W, x2 + pw), min(H, y2 + ph)))
            sku_dir = out / r["sku"].replace("/", "_")
            sku_dir.mkdir(exist_ok=True)
            path = sku_dir / f"{Path(name).stem}_{i}.jpg"
            crop.save(path, quality=92)
            written.append((str(path.relative_to(out)), r["sku"], r["store_id"]))
    with (out / "crops.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "sku", "store_id"])
        w.writerows(written)
    log.info("wrote %d crops for %d SKUs", len(written), len({s for _, s, _ in written}))
    return len(written)


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-size", type=int, default=24)
    a = ap.parse_args()
    extract(a.boxes, a.images, a.out, a.min_size)


if __name__ == "__main__":
    main()
