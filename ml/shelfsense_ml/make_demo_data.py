"""Generate a small *synthetic* dataset to exercise the whole pipeline without real data.

python -m shelfsense_ml.make_demo_data --out data/demo

Creates:
  catalog/catalog.csv + images      -> build_index
  retrieval/queries.csv + images    -> evaluate_retrieval
  shelves/images, labels, manifest  -> prepare_detection split -> evaluate_detector / train_detector
  crops/crops.csv                   -> train_classifier

Numbers produced on this data only show that the plumbing works; they say nothing about
real-world accuracy.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from shelfsense_ml.common import log, setup_logging, write_yolo_labels

BRANDS = ["FIZZO", "AQUAVA", "LEAFLY", "CRUNCHLY", "SUNMILL", "KIRO", "MOOVA", "ZESTA"]
LINES = {
    "beverages": ["Cola 330ml", "Lemon 500ml", "Green Tea 1L", "Mango 250ml"],
    "snacks": ["Salted 90g", "Masala 52g", "Cheese 150g", "Peri Peri 80g"],
    "dairy": ["Milk 1L", "Lassi 200ml", "Curd 400g", "Buttermilk 500ml"],
    "breakfast": ["Oats 500g", "Muesli 750g", "Corn Flakes 475g", "Honey 250g"],
}
SHAPES_BY_CATEGORY = {
    "beverages": ["bottle", "can"],
    "snacks": ["bag", "box"],
    "dairy": ["carton", "bottle"],
    "breakfast": ["box", "bag"],
}
CATEGORIES = ["beverages", "snacks", "dairy", "breakfast"]


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _shade(c, f: float):
    return tuple(int(np.clip(v * f, 0, 255)) for v in c)


SHAPES = ("box", "bottle", "can", "bag", "carton")


def packshot(
    rng: random.Random,
    color,
    accent,
    pattern: int,
    w: int = 160,
    h: int = 224,
    bg=(244, 244, 242),
    brand: str = "",
    line: str = "",
    shape: str | None = None,
    rgba: bool = False,
) -> Image.Image:
    """Invented packaging: one of a few container shapes with a label, brand text and shading."""
    shape = shape or SHAPES[pattern % len(SHAPES)]
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    dark, light = _shade(color, 0.6), _shade(color, 1.25)
    if shape == "box":
        d.rounded_rectangle([w * 0.08, h * 0.05, w * 0.92, h * 0.98], radius=6, fill=color)
        d.rectangle([w * 0.08, h * 0.05, w * 0.92, h * 0.16], fill=dark)
        label = (w * 0.14, h * 0.34, w * 0.86, h * 0.66)
    elif shape == "bottle":
        d.rounded_rectangle([w * 0.4, h * 0.02, w * 0.6, h * 0.1], radius=3, fill=accent)
        d.polygon([(w * 0.42, h * 0.1), (w * 0.58, h * 0.1), (w * 0.84, h * 0.32), (w * 0.16, h * 0.32)], fill=light)
        d.rounded_rectangle([w * 0.16, h * 0.3, w * 0.84, h * 0.98], radius=14, fill=color)
        label = (w * 0.16, h * 0.46, w * 0.84, h * 0.76)
    elif shape == "can":
        d.rounded_rectangle([w * 0.14, h * 0.14, w * 0.86, h * 0.98], radius=10, fill=color)
        d.ellipse([w * 0.14, h * 0.1, w * 0.86, h * 0.2], fill=(200, 200, 205))
        label = (w * 0.14, h * 0.38, w * 0.86, h * 0.72)
    elif shape == "bag":
        top = [(w * (0.08 + 0.084 * i), h * (0.06 if i % 2 else 0.1)) for i in range(11)]
        d.polygon([*top, (w * 0.95, h * 0.97), (w * 0.05, h * 0.97)], fill=color)
        d.rectangle([w * 0.07, h * 0.12, w * 0.93, h * 0.18], fill=dark)
        label = (w * 0.12, h * 0.32, w * 0.88, h * 0.68)
    else:  # carton
        d.polygon([(w * 0.12, h * 0.2), (w * 0.5, h * 0.04), (w * 0.88, h * 0.2)], fill=light)
        d.rectangle([w * 0.12, h * 0.2, w * 0.88, h * 0.98], fill=color)
        label = (w * 0.12, h * 0.38, w * 0.88, h * 0.7)
    d.rounded_rectangle(label, radius=5, fill=accent)
    ink = (20, 20, 20) if sum(accent) > 380 else (250, 250, 250)
    lx0, ly0, lx1, ly1 = label
    f1, f2 = _font(max(9, int(w * 0.12))), _font(max(7, int(w * 0.075)))
    d.text(((lx0 + lx1) / 2, ly0 + (ly1 - ly0) * 0.36), brand, font=f1, fill=ink, anchor="mm")
    d.text(((lx0 + lx1) / 2, ly0 + (ly1 - ly0) * 0.72), line, font=f2, fill=ink, anchor="mm")
    for i in range(pattern % 3 + 1):  # small icons distinguish variants of a brand
        cx = w * (0.3 + 0.2 * i)
        d.ellipse([cx - w * 0.06, h * 0.8, cx + w * 0.06, h * 0.8 + w * 0.12], fill=_shade(accent, 0.8))

    # cylindrical shading for a less flat look
    arr = np.asarray(layer, np.float32)
    x = (np.arange(w) - w / 2) / (w / 2)
    shade = 1.08 - 0.28 * x**2 if shape in ("bottle", "can") else 1.04 - 0.1 * x**2
    arr[..., :3] *= shade[None, :, None]
    layer = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
    if rgba:
        return layer
    out = Image.new("RGB", (w, h), bg)
    out.paste(layer, (0, 0), layer)
    return out


def jitter(im: Image.Image, rng: random.Random, strength: float = 1.0, rotate: bool = True) -> Image.Image:
    if rotate:
        im = im.rotate(rng.uniform(-4, 4) * strength, fillcolor=im.getpixel((0, 0)), resample=Image.BICUBIC)
    arr = np.asarray(im, np.float32)
    arr = arr * rng.uniform(0.85, 1.15) + rng.uniform(-15, 15) * strength
    arr += np.random.default_rng(rng.randint(0, 10**6)).normal(0, 6 * strength, arr.shape)
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return out.filter(ImageFilter.GaussianBlur(rng.uniform(0, 0.8) * strength))


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/demo"))
    ap.add_argument("--skus", type=int, default=24)
    ap.add_argument("--stores", type=int, default=5)
    ap.add_argument("--shelves-per-store", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = a.out

    # catalogue -------------------------------------------------------------------------------------
    skus = []
    (out / "catalog/images").mkdir(parents=True, exist_ok=True)
    for i in range(a.skus):
        color = tuple(rng.randint(20, 235) for _ in range(3))
        accent = tuple(rng.randint(20, 235) for _ in range(3))
        cat = CATEGORIES[i % len(CATEGORIES)]
        brand, line = rng.choice(BRANDS), rng.choice(LINES[cat])
        look = {"brand": brand, "line": line, "shape": rng.choice(SHAPES_BY_CATEGORY[cat])}
        sku = {
            "sku": f"SKU-{i:04d}",
            "name": f"{brand.title()} {line}",
            "brand": brand.title(),
            "category": cat,
            "color": color,
            "accent": accent,
            "pattern": i,
            "look": look,
        }
        packshot(rng, color, accent, i, **look).save(out / f"catalog/images/{sku['sku']}.jpg", quality=92)
        skus.append(sku)
    with (out / "catalog/catalog.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sku", "name", "brand", "category", "image"])
        for s in skus:
            w.writerow([s["sku"], s["name"], s["brand"], s["category"], f"images/{s['sku']}.jpg"])

    # retrieval queries ("in-store photos") ---------------------------------------------------------
    (out / "retrieval/images").mkdir(parents=True, exist_ok=True)
    with (out / "retrieval/queries.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "sku"])
        for s in skus:
            for q in range(2):
                bg = tuple(rng.randint(150, 235) for _ in range(3))
                im = jitter(packshot(rng, s["color"], s["accent"], s["pattern"], bg=bg, **s["look"]), rng)
                name = f"images/{s['sku']}_q{q}.jpg"
                im.save(out / "retrieval" / name, quality=88)
                w.writerow([name, s["sku"]])

    # shelves with YOLO labels (product=0, gap=1) and SKU boxes -------------------------------------
    shelves = out / "shelves"
    (shelves / "images").mkdir(parents=True, exist_ok=True)
    fw, fh, rows, cols = 100, 140, 4, 14
    manifest, sku_boxes = [], []
    for st in range(a.stores):
        store = f"store-{st:02d}"
        bg = tuple(rng.randint(215, 240) for _ in range(3))
        for n in range(a.shelves_per_store):
            W, H = cols * fw, rows * (fh + 14)
            im = Image.new("RGB", (W, H), bg)
            d = ImageDraw.Draw(im)
            boxes, labels = [], []
            for r in range(rows):
                y = r * (fh + 14)
                d.rectangle([0, y + fh, W, y + fh + 14], fill=(92, 70, 52))  # wooden shelf edge
                d.line([0, y + fh, W, y + fh], fill=(140, 110, 84), width=2)
                c = 0
                while c < cols:
                    if rng.random() < 0.15:  # gap of 1-2 facings
                        span = min(rng.choice([1, 1, 2]), cols - c)
                        boxes.append([c * fw, y, (c + span) * fw, y + fh])
                        labels.append(1)
                        c += span
                        continue
                    s = rng.choice(skus)
                    for _ in range(min(rng.choice([1, 2, 3]), cols - c)):
                        look = s["look"]
                        layer = packshot(rng, s["color"], s["accent"], s["pattern"], rgba=True, **look)
                        p = jitter(layer.convert("RGB"), rng, 0.6, rotate=False)
                        p = p.resize((fw - 4, fh - 4))
                        im.paste(p, (c * fw + 2, y + 2), layer.split()[-1].resize((fw - 4, fh - 4)))
                        boxes.append([c * fw + 2, y + 2, (c + 1) * fw - 2, y + fh - 2])
                        labels.append(0)
                        sku_boxes.append([f"{store}_{n}.jpg", *boxes[-1], s["sku"], store])
                        c += 1
            name = f"{store}_{n}.jpg"
            im.save(shelves / "images" / name, quality=90)
            write_yolo_labels(shelves / "labels" / f"{store}_{n}.txt", np.array(boxes, float), np.array(labels), W, H)
            manifest.append([name, store])
    with (shelves / "manifest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "store_id"])
        w.writerows(manifest)
    with (shelves / "sku_boxes.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "x1", "y1", "x2", "y2", "sku", "store_id"])
        w.writerows(sku_boxes)
    log.info("demo data written to %s (%d SKUs, %d shelves)", out, len(skus), len(manifest))


if __name__ == "__main__":
    main()
