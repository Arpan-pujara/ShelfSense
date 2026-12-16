<h1 align="center">ShelfSense</h1>

<p align="center">
  <b>Visual product search and retail shelf recognition</b><br/>
  Find any product from a photo · detect out-of-stock gaps · recognise SKUs on the shelf
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-RT--DETR%20%7C%20ViT-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white">
  <img alt="PostgreSQL" src="https://img.shields.io/badge/Postgres-pgvector-4169E1?logo=postgresql&logoColor=white">
  <img alt="React" src="https://img.shields.io/badge/React-TypeScript-61DAFB?logo=react&logoColor=black">
  <img alt="Docker" src="https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white">
  <img alt="CI/CD" src="https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white">
</p>

<p align="center">
  <img src="docs/screenshots/01b-shelf-detections-crop.png" alt="Shelf analysis: detected products, out-of-stock gaps and SKU matches" width="900">
</p>

## Overview

Store teams and retail brands need to know what is on the shelf, what is missing, and which product a shopper is pointing a camera at. ShelfSense does this from ordinary photos:

- **Image-to-product search.** CLIP/SigLIP embeddings are stored in PostgreSQL with **pgvector** (HNSW index, cosine distance). A fine-tuned **ViT** classifier can re-rank the results for fine-grained SKUs.
- **Shelf recognition.** An **RT-DETR** detector finds every product facing and every empty slot. Each facing is assigned a SKU, and the service reports facings per SKU and an out-of-stock ratio.
- **Evaluation you can trust.** Detection is scored with **mAP@50 and recall on stores held out of training**, so the numbers reflect a new store rather than images that look like the training set.
- **Shipped as a service.** It runs as a FastAPI backend with a React evaluation dashboard, Docker images and a GitHub Actions CI/CD pipeline.

## Key design decisions

| Problem | Approach |
|---|---|
| A classifier can only recognise the SKUs it was trained on, but catalogues change weekly | **Open-set SKU assignment.** Facings the ViT is confident about keep its label. The rest fall back to nearest-neighbour search over the catalogue embeddings, so a new SKU only needs a packshot, not retraining. |
| Random train/test splits leak store layouts, lighting and fixtures into the test set | **Split by store.** Whole stores are held out for testing, and the classifier is validated on stores it never saw. |
| Framework validators make results hard to compare across tools | **Metrics implemented independently** in NumPy (all-point interpolated AP, greedy IoU matching) and unit-tested against hand-worked cases. Recall is reported at the serving confidence threshold, so it matches what the API returns. |
| Mirrored packaging text is a different-looking product | No horizontal flips when training the classifier. Class-balanced sampling handles long-tail catalogues. |
| Vector search has to stay fast as the catalogue grows | pgvector HNSW index, `ef_search` exposed as a setting, multiple views per product, and per-product de-duplication of results. |
| A model service fails in ways a web app does not | A model registry with readiness reporting, strict mode in production (fail fast if weights are missing), JSON logs with request IDs, and Prometheus metrics. |

## Screenshots

| Shelf analysis | Product search |
|---|---|
| ![Shelf analysis](docs/screenshots/01-shelf-analysis.png) | ![Product search](docs/screenshots/02-product-search.png) |
| **Evaluation: held-out stores** | **Scan history** |
| ![Evaluation](docs/screenshots/03-evaluation-detection.png) | ![Scan history](docs/screenshots/05-scan-history.png) |

## Architecture

```mermaid
flowchart LR
  UI[React dashboard] -->|/api via nginx| API

  subgraph API[FastAPI service]
    SEARCH[Search]
    SHELF[Shelf analysis]
    EVALS[Eval runs]
  end

  SEARCH --> EMB[CLIP / SigLIP embedder]
  SHELF --> DET[RT-DETR<br/>product · gap]
  DET --> CLF[ViT SKU classifier]
  CLF -. low confidence .-> EMB
  EMB <--> DB[(PostgreSQL + pgvector<br/>HNSW index)]
  API --> DB

  ML[Training & evaluation pipeline] -->|weights| API
  ML -->|catalogue + eval results| API
```

**Shelf analysis request flow**
1. The detector returns product and gap boxes.
2. Product crops go to the classifier in a batch.
3. Crops below the confidence threshold are embedded and matched against the catalogue in pgvector.
4. The service computes facings per SKU and the out-of-stock ratio (gap area as a share of shelf area), then stores the scan and its detections.

## Tech stack

| Layer | Tools |
|---|---|
| Models | PyTorch, Ultralytics RT-DETR, timm (ViT-B/16), Hugging Face Transformers (CLIP / SigLIP) |
| Serving | FastAPI, Gunicorn/Uvicorn, SQLAlchemy 2, Alembic, Pydantic Settings |
| Vector search | PostgreSQL 16 + pgvector (HNSW, cosine) |
| Frontend | React 18, TypeScript, Vite, Recharts, React Router |
| Ops | Docker (multi-stage, non-root, CPU and CUDA images), Docker Compose, nginx, GitHub Actions, GHCR, Prometheus metrics |
| Quality | pytest (unit, pgvector integration, real-model smoke tests), Vitest, Ruff, ESLint, TypeScript strict |

## Getting started

**Requirements:** Docker Desktop (6 GB of memory or more recommended).

```bash
git clone https://github.com/<your-username>/ShelfSense.git && cd ShelfSense
cp .env.example .env
docker compose up -d --build --wait            # API :8000 · dashboard :8080
docker compose --profile demo run --rm demo    # optional: load a synthetic demo catalogue
```

- Dashboard: http://localhost:8080
- Interactive API docs: http://localhost:8000/api/v1/docs

Trained weights are mounted from `./models`. Until they are added, the service starts with lightweight fallback models, so the full stack can be explored and tested anywhere. Production mode disables this fallback.

For an NVIDIA GPU run `make up-gpu`, and for a small CPU-only image without PyTorch use `INSTALL_ML=false docker compose up -d --build`.

## Training and evaluation

All commands run from `ml/` and are wrapped in the `Makefile`.

```bash
# 1. Detection data: COCO export (classes: product, gap) and/or SKU-110K, then a split by store
python -m shelfsense_ml.prepare_detection coco  --coco export.json --images data/shelves/images
python -m shelfsense_ml.prepare_detection split --manifest data/shelves/manifest.csv \
       --root data/shelves --heldout-stores store-17 store-23

# 2. Train RT-DETR, then evaluate on the held-out stores (results appear in the dashboard)
python -m shelfsense_ml.train_detector --config configs/detector.yaml eval.api_url=http://localhost:8000

# 3. Fine-tune the ViT SKU classifier on product crops
python -m shelfsense_ml.extract_crops --boxes data/sku_boxes.csv --images data/shelves/images --out data/crops
python -m shelfsense_ml.train_classifier --config configs/classifier.yaml

# 4. Index the catalogue and measure retrieval (recall@k, MRR, latency)
python -m shelfsense_ml.build_index --catalog data/catalog/catalog.csv
python -m shelfsense_ml.evaluate_retrieval --queries data/retrieval/queries.csv
```

**Evaluation protocol**

| Task | Metrics | Split |
|---|---|---|
| Detection (product, gap) | mAP@50, per-class AP, recall and precision at the serving threshold, PR curves | stores held out of training |
| SKU classification | top-1, top-5, macro-F1, per-class F1 | stores held out of training |
| Retrieval | recall@1/5/10, MRR, p50/p95 latency | in-store query photos against catalogue packshots |

<!--
## Results
Fill in from reports/*.json after training on real data.

| Task | Model | Metric | Held-out stores |
|---|---|---|---|
| Detection | RT-DETR-L @1024 | mAP@50 / recall | 0.xx / 0.xx |
| SKU classification | ViT-B/16 | top-1 / macro-F1 | 0.xx / 0.xx |
| Retrieval | SigLIP-B/16 + pgvector | recall@1 / p95 latency | 0.xx / xx ms |
-->

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/search/image` | Top-k catalogue products for a photo (category and brand filters) |
| `GET` | `/api/v1/search/text?q=` | Text-to-product search |
| `POST` | `/api/v1/shelf/analyze` | Detect products and gaps, assign SKUs, return the shelf summary |
| `GET` | `/api/v1/shelf/scans[/{id}]` | Scan history and detail |
| `POST/GET/DELETE` | `/api/v1/products[/{id}]` | Catalogue management; images are embedded and indexed on upload |
| `POST/GET` | `/api/v1/evals[/{id}]` | Register and browse evaluation runs |
| `GET` | `/api/v1/readyz`, `/healthz`, `/metrics` | Readiness (DB and models), liveness, Prometheus |

Write endpoints are protected by an API key when `SHELFSENSE_API_KEY` is set.

## Project structure

```
backend/                FastAPI service
  app/api/              routes and dependencies
  app/ml/               embedder, classifier, detector, model registry
  app/services/         catalogue, search, shelf analysis
  app/vectorstore.py    pgvector store
  alembic/              migrations (pgvector extension, HNSW index)
  tests/                unit, API, pgvector integration, real-model tests
ml/shelfsense_ml/       data prep, training, evaluation, metrics, indexing
frontend/               React dashboard and nginx config
scripts/                utilities (dashboard screenshots)
.github/workflows/      CI and CD pipelines
docker-compose*.yml     local, GPU and production setups
```

## Testing and CI/CD

```bash
make lint test        # Ruff, ESLint, tsc, pytest, Vitest
make test-pg          # API tests against a real Postgres + pgvector
```

**CI** runs on every pull request:
- linting and type checks
- API tests against a pgvector service container, plus an Alembic migration round trip
- tests for the training pipeline and the dashboard
- smoke tests for the real model wrappers on CPU PyTorch
- an end-to-end job that builds the Docker Compose stack, runs the demo pipeline through the API, and checks the dashboard through nginx

**CD** builds the CPU, CUDA and web images and pushes them to GitHub Container Registry with an SBOM and provenance. Version tags deploy to a protected `production` environment with a readiness check.

<details>
<summary><b>Configuration</b></summary>

Settings are environment variables with the `SHELFSENSE_` prefix (see `.env.example` and `backend/app/core/config.py`).

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | local Postgres | SQLAlchemy URL |
| `MODEL_BACKEND` | `hf` | `hf` for real models, `stub` for lightweight fallbacks |
| `ALLOW_STUB_FALLBACK` | `true` | set `false` in production to fail fast |
| `EMBEDDING_MODEL`, `EMBEDDING_DIM` | SigLIP-B/16, 768 | embedding model and vector size |
| `DETECTOR_WEIGHTS`, `DETECTOR_CONF`, `DETECTOR_IMGSZ` | `models/detector/best.pt`, 0.25, 1024 | detector |
| `CLASSIFIER_DIR`, `CLASSIFIER_MIN_CONFIDENCE` | `models/classifier`, 0.35 | classifier and kNN fallback threshold |
| `HNSW_EF_SEARCH` | 64 | vector search recall/latency trade-off |
| `API_KEY` | unset | protects write endpoints |
| `DEVICE` | `auto` | `cpu`, `cuda` or `mps` |

</details>

## Roadmap

- ONNX / TensorRT export for the detector and classifier
- Planogram compliance (expected vs. observed facings per shelf)
- Active learning loop: send low-confidence facings to an annotation queue
- Price-tag OCR to check shelf labels against the product in front of them
