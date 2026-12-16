"""Evaluate image-to-product search end to end through the API: recall@k and MRR.

python -m shelfsense_ml.evaluate_retrieval --queries data/retrieval/queries.csv --api-url http://localhost:8000

``queries.csv`` columns: ``image,sku`` (in-store photos whose true SKU is known).
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import httpx
import numpy as np

from shelfsense_ml.common import log, register_eval, setup_logging, write_report
from shelfsense_ml.metrics import retrieval_metrics


def evaluate(
    queries: Path,
    api_url: str,
    k: int = 10,
    out: Path = Path("reports/retrieval.json"),
    register: bool = True,
    dataset: str | None = None,
) -> dict:
    base = f"{api_url.rstrip('/')}/api/v1"
    ranked, truth, latencies = [], [], []
    model = "unknown"
    with httpx.Client(timeout=120) as client, queries.open() as f:
        for row in csv.DictReader(f):
            img = Path(row["image"])
            img = img if img.is_absolute() else queries.parent / img
            r = (
                client.post(
                    f"{base}/search/image",
                    data={"k": str(k)},
                    files={"image": (img.name, img.read_bytes(), "image/jpeg")},
                )
                .raise_for_status()
                .json()
            )
            ranked.append([h["product"]["sku"] for h in r["results"]])
            truth.append(row["sku"])
            latencies.append(r["latency_ms"])
            model = r["model"]
    metrics = retrieval_metrics(ranked, truth, ks=(1, 5, k))
    metrics.update(
        {
            "p50_latency_ms": float(np.percentile(latencies, 50)),
            "p95_latency_ms": float(np.percentile(latencies, 95)),
            "n_queries": len(truth),
        }
    )
    payload = {
        "task": "retrieval",
        "model_name": model,
        "model_version": model,
        "dataset": dataset or queries.parent.name,
        "split": queries.stem,
        "metrics": metrics,
    }
    log.info("retrieval %s", {k: round(v, 4) for k, v in metrics.items()})
    write_report(payload, out)
    if register:
        register_eval(payload, api_url, os.environ.get("SHELFSENSE_API_KEY"))
    return metrics


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--api-url", default=os.environ.get("SHELFSENSE_API_URL", "http://localhost:8000"))
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("reports/retrieval.json"))
    ap.add_argument("--no-register", action="store_true")
    ap.add_argument("--dataset", help="dataset name shown in reports (default: queries dir name)")
    a = ap.parse_args()
    evaluate(a.queries, a.api_url, a.k, a.out, not a.no_register, a.dataset)


if __name__ == "__main__":
    main()
