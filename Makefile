.DEFAULT_GOAL := help
SHELL := /bin/bash
PY ?= python3
API_URL ?= http://localhost:8000

help:  ## Show targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-16s\033[0m %s\n",$$1,$$2}'

# ---------------------------------------------------------------- local dev
install:  ## Install API, ML (test deps) and dashboard dependencies
	cd backend && $(PY) -m pip install -r requirements-dev.txt
	cd ml && $(PY) -m pip install -r requirements-test.txt
	cd frontend && npm ci

install-ml:  ## Install real-model deps (torch etc.) for serving and training
	cd backend && $(PY) -m pip install -r requirements-ml.txt
	cd ml && $(PY) -m pip install -r requirements.txt

db:  ## Start only Postgres + pgvector
	docker compose up -d db

migrate:  ## Apply database migrations
	cd backend && alembic upgrade head

api:  ## Run the API with auto-reload
	cd backend && uvicorn app.main:app --reload --port 8000

web:  ## Run the dashboard dev server (proxies /api to :8000)
	cd frontend && npm run dev

# ---------------------------------------------------------------- quality
lint:  ## Lint and format-check everything
	cd backend && ruff check . && ruff format --check .
	cd ml && ruff check . && ruff format --check .
	cd frontend && npm run lint && npm run typecheck

fmt:  ## Auto-format Python
	cd backend && ruff check --fix . && ruff format .
	cd ml && ruff check --fix . && ruff format .

test:  ## Run all unit tests
	cd backend && pytest
	cd ml && pytest -q
	cd frontend && npm test

test-pg:  ## API tests including pgvector integration (needs `make db`)
	cd backend && SHELFSENSE_TEST_PG_URL=postgresql+psycopg://shelfsense:shelfsense@localhost:5432/shelfsense pytest

# ---------------------------------------------------------------- docker
up:  ## Build and start the full stack (http://localhost:8080)
	docker compose up -d --build --wait

up-gpu:  ## Full stack on an NVIDIA GPU
	TORCH_INDEX=https://download.pytorch.org/whl/cu124 docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build --wait

down:  ## Stop the stack
	docker compose down

demo:  ## Load synthetic demo data and eval runs into the running stack
	docker compose --profile demo run --rm demo

logs:  ## Tail API logs
	docker compose logs -f api

# ---------------------------------------------------------------- ML pipeline
index:  ## Index a catalogue CSV: make index CATALOG=path/to/catalog.csv
	cd ml && $(PY) -m shelfsense_ml.build_index --catalog $(CATALOG) --api-url $(API_URL)

train-detector:  ## Train RT-DETR and evaluate on held-out stores
	cd ml && $(PY) -m shelfsense_ml.train_detector --config configs/detector.yaml eval.api_url=$(API_URL)

train-classifier:  ## Fine-tune the ViT SKU classifier
	cd ml && $(PY) -m shelfsense_ml.train_classifier --config configs/classifier.yaml api_url=$(API_URL)

eval-detector:  ## Evaluate ../models/detector/best.pt on the held-out split
	cd ml && $(PY) -m shelfsense_ml.evaluate_detector --weights ../models/detector/best.pt \
	  --data data/shelves/data.yaml --api-url $(API_URL)

.PHONY: help install install-ml db migrate api web lint fmt test test-pg up up-gpu down demo logs index \
        train-detector train-classifier eval-detector
