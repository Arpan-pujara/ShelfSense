"""Capture portfolio screenshots of the running dashboard.

    pip install playwright && playwright install chromium
    python scripts/screenshots.py --url http://localhost:8080 --shelf ml/data/demo/shelves/images/store-02_3.jpg \
        --query ml/data/demo/retrieval/images/SKU-0007_q0.jpg --out docs/screenshots

Writes 2x-resolution PNGs: full pages plus a tight crop of the shelf detection view.
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from playwright.async_api import async_playwright


async def main(a: argparse.Namespace) -> None:
    a.out.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            **({"executable_path": a.chrome} if a.chrome else {})
        )
        page = await browser.new_page(
            viewport={"width": 1440, "height": 900}, device_scale_factor=2
        )
        url = a.url.rstrip("/")

        async def shot(name: str, full: bool = True) -> None:
            await page.wait_for_timeout(900)
            await page.screenshot(path=a.out / f"{name}.png", full_page=full)
            print("saved", a.out / f"{name}.png")

        # Shelf analysis: upload a shelf photo and run the pipeline
        await page.goto(f"{url}/")
        await page.set_input_files("input[type=file]", str(a.shelf))
        await page.fill("input[placeholder='Store ID']", a.store)
        await page.fill("input[placeholder='Aisle']", a.aisle)
        await page.click("button.primary")
        await page.wait_for_selector(".overlay svg")
        await page.hover(".box.product >> nth=5")
        await shot("01-shelf-analysis")
        card = page.locator(".card", has=page.locator(".overlay"))
        await card.screenshot(path=a.out / "01b-shelf-detections-crop.png")
        print("saved", a.out / "01b-shelf-detections-crop.png")
        await page.locator(".stats").first.screenshot(path=a.out / "01c-shelf-kpis.png")

        # Product search by image
        await page.goto(f"{url}/search")
        await page.set_input_files("input[type=file]", str(a.query))
        await page.wait_for_selector(".results figure")
        await shot("02-product-search")

        # Evaluation (detection tab is default)
        await page.goto(f"{url}/evaluation")
        await page.wait_for_selector(".stat")
        await shot("03-evaluation-detection")
        await page.click("text=Retrieval")
        await page.wait_for_selector(".stat")
        await shot("04-evaluation-retrieval")

        # Scan history with a scan opened
        await page.goto(f"{url}/scans")
        await page.click("table.clickable tbody tr >> nth=0")
        await page.wait_for_selector(".overlay svg")
        await shot("05-scan-history")

        # Catalog
        await page.goto(f"{url}/catalog")
        await page.wait_for_selector(".results figure")
        await shot("06-catalog", full=False)

        # Interactive API docs
        api = a.api_url.rstrip("/") if a.api_url else url
        try:  # Swagger UI loads its assets from a CDN
            await page.goto(f"{api}/api/v1/docs")
            await page.wait_for_selector(".opblock", timeout=15000)
            await shot("07-api-docs", full=False)
        except Exception as exc:  # noqa: BLE001
            print("skipped API docs:", type(exc).__name__)
        await browser.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--api-url", help="defaults to --url (nginx proxies /api)")
    ap.add_argument("--shelf", type=Path, required=True)
    ap.add_argument("--query", type=Path, required=True)
    ap.add_argument("--store", default="store-02")
    ap.add_argument("--aisle", default="A2 Snacks")
    ap.add_argument("--out", type=Path, default=Path("docs/screenshots"))
    ap.add_argument("--chrome", help="path to a Chrome binary (optional)")
    asyncio.run(main(ap.parse_args()))
