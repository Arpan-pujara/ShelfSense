"""Load a product catalogue into the API (which embeds and indexes each image in pgvector).

python -m shelfsense_ml.build_index --catalog data/catalog/catalog.csv --api-url http://localhost:8000

``catalog.csv`` columns: ``sku,name,brand,category,image`` and optional ``view``. Multiple rows
per SKU add extra views (side, back, ...) to the same product. Idempotent: existing SKUs are skipped
unless they appear with a new view.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import httpx

from shelfsense_ml.common import log, setup_logging


def build(catalog: Path, api_url: str, api_key: str | None = None) -> dict[str, int]:
    headers = {"X-API-Key": api_key} if api_key else {}
    base = f"{api_url.rstrip('/')}/api/v1"
    stats = {"created": 0, "views": 0, "skipped": 0, "failed": 0}
    existing: dict[str, int] = {}
    with httpx.Client(timeout=120, headers=headers) as client:
        offset = 0
        while True:
            page = client.get(f"{base}/products", params={"limit": 500, "offset": offset}).raise_for_status().json()
            existing.update({p["sku"]: p["id"] for p in page["items"]})
            offset += len(page["items"])
            if not page["items"] or offset >= page["total"]:
                break

        with catalog.open() as f:
            for row in csv.DictReader(f):
                img = Path(row["image"])
                img = img if img.is_absolute() else catalog.parent / img
                view = (row.get("view") or "front").strip()
                try:
                    with img.open("rb") as fh:
                        files = {"image": (img.name, fh.read(), "image/jpeg")}
                    if row["sku"] in existing:
                        if view == "front":
                            stats["skipped"] += 1
                            continue
                        client.post(
                            f"{base}/products/{existing[row['sku']]}/views", data={"view": view}, files=files
                        ).raise_for_status()
                        stats["views"] += 1
                    else:
                        data = {k: row[k] for k in ("sku", "name", "brand", "category") if row.get(k)}
                        r = client.post(f"{base}/products", data=data, files=files).raise_for_status()
                        existing[row["sku"]] = r.json()["id"]
                        stats["created"] += 1
                except (httpx.HTTPError, OSError) as exc:
                    stats["failed"] += 1
                    log.error("failed %s (%s): %s", row["sku"], img, exc)
    log.info("index build: %s", stats)
    return stats


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", type=Path, required=True)
    ap.add_argument("--api-url", default=os.environ.get("SHELFSENSE_API_URL", "http://localhost:8000"))
    a = ap.parse_args()
    build(a.catalog, a.api_url, os.environ.get("SHELFSENSE_API_KEY"))


if __name__ == "__main__":
    main()
