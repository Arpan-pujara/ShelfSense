from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import CATALOG, product_image, shelf_image, to_bytes

API = "/api/v1"


def test_health(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    r = client.get(f"{API}/readyz")
    assert r.status_code == 200
    body = r.json()
    assert body["database"] is True and body["stub_models"] is True
    assert "X-Request-ID" in r.headers


def test_metrics_exposed(client: TestClient) -> None:
    client.get(f"{API}/products")
    r = client.get("/metrics")
    assert r.status_code == 200 and "shelfsense_requests_total" in r.text


def test_product_crud(seeded: TestClient) -> None:
    r = seeded.get(f"{API}/products")
    assert r.json()["total"] == len(CATALOG)
    r = seeded.get(f"{API}/products", params={"category": "snacks"})
    assert [p["sku"] for p in r.json()["items"]] == ["SKU-YEL"]
    pid = r.json()["items"][0]["id"]
    assert seeded.get(f"{API}/products/{pid}").json()["name"] == "Lemon Chips 90g"
    img = seeded.get(r.json()["items"][0]["image_url"])
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    assert seeded.delete(f"{API}/products/{pid}").status_code == 204
    assert seeded.get(f"{API}/products/{pid}").status_code == 404


def test_duplicate_sku_conflict(seeded: TestClient) -> None:
    r = seeded.post(
        f"{API}/products",
        data={"sku": "SKU-RED", "name": "dup"},
        files={"image": ("x.jpg", to_bytes(product_image((1, 2, 3))), "image/jpeg")},
    )
    assert r.status_code == 409


def test_rejects_non_images(client: TestClient) -> None:
    r = client.post(f"{API}/search/image", files={"image": ("x.txt", b"not an image", "text/plain")})
    assert r.status_code == 415


def test_image_search_finds_matching_product(seeded: TestClient) -> None:
    for sku, (color, *_rest) in CATALOG.items():
        query = product_image(color, seed=99).rotate(3, fillcolor=color)
        r = seeded.post(
            f"{API}/search/image", files={"image": ("q.jpg", to_bytes(query), "image/jpeg")}, data={"k": "3"}
        )
        assert r.status_code == 200, r.text
        results = r.json()["results"]
        assert len(results) == 3
        assert results[0]["product"]["sku"] == sku
        assert results[0]["similarity"] >= results[1]["similarity"]


def test_image_search_filters(seeded: TestClient) -> None:
    query = to_bytes(product_image(CATALOG["SKU-RED"][0], seed=5))
    r = seeded.post(f"{API}/search/image", files={"image": ("q.jpg", query, "image/jpeg")}, data={"category": "snacks"})
    assert [h["product"]["sku"] for h in r.json()["results"]] == ["SKU-YEL"]


def test_text_search_runs(seeded: TestClient) -> None:
    r = seeded.get(f"{API}/search/text", params={"q": "cola", "k": 2})
    assert r.status_code == 200 and r.json()["query_type"] == "text" and len(r.json()["results"]) == 2


def test_shelf_analysis_detects_gaps_and_skus(seeded: TestClient) -> None:
    colors = [CATALOG["SKU-RED"][0], None, CATALOG["SKU-BLU"][0], CATALOG["SKU-GRN"][0], None, CATALOG["SKU-RED"][0]]
    r = seeded.post(
        f"{API}/shelf/analyze",
        files={"image": ("shelf.jpg", to_bytes(shelf_image(colors)), "image/jpeg")},
        data={"store_id": "store-42", "aisle": "A3"},
    )
    assert r.status_code == 201, r.text
    scan = r.json()
    s = scan["summary"]
    assert s["n_gaps"] >= 2 and s["n_products"] >= 4
    assert 0.2 < s["oos_ratio"] < 0.5
    assert s["facings"].get("SKU-RED", 0) >= 2
    assert {d["label"] for d in scan["detections"]} == {"product", "gap"}

    listed = seeded.get(f"{API}/shelf/scans", params={"store_id": "store-42"}).json()
    assert listed[0]["id"] == scan["id"]
    full = seeded.get(f"{API}/shelf/scans/{scan['id']}").json()
    assert len(full["detections"]) == len(scan["detections"])


def test_eval_runs_roundtrip(client: TestClient) -> None:
    body = {
        "task": "detection",
        "model_name": "rtdetr-l",
        "model_version": "v3",
        "dataset": "shelves",
        "split": "heldout-store",
        "metrics": {"map50": 0.91, "recall": 0.88},
        "per_class": {"gap": {"ap50": 0.84}},
        "curves": {"pr": {"gap": [[0.0, 1.0], [1.0, 0.0]]}},
    }
    r = client.post(f"{API}/evals", json=body)
    assert r.status_code == 201
    runs = client.get(f"{API}/evals", params={"task": "detection"}).json()
    assert runs[0]["metrics"]["map50"] == 0.91
    assert client.get(f"{API}/evals/{runs[0]['id']}").status_code == 200


def test_api_key_enforced(monkeypatch, client: TestClient) -> None:
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "api_key", "s3cret")
    body = {"task": "detection", "model_name": "m", "model_version": "v", "dataset": "d", "split": "s", "metrics": {}}
    assert client.post(f"{API}/evals", json=body).status_code == 401
    assert client.post(f"{API}/evals", json=body, headers={"X-API-Key": "s3cret"}).status_code == 201
    assert client.get(f"{API}/evals").status_code == 200  # reads stay open
