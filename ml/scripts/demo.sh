#!/bin/sh
# End-to-end smoke run on synthetic data against a running API (SHELFSENSE_API_URL).
set -eu
API="${SHELFSENSE_API_URL:-http://localhost:8000}"
OUT=data/demo
echo "waiting for $API ..."
for i in $(seq 1 60); do
  python -c "import httpx,sys; sys.exit(0 if httpx.get('$API/healthz').status_code==200 else 1)" 2>/dev/null && break
  sleep 3
done
python -m shelfsense_ml.make_demo_data --out "$OUT"
python -m shelfsense_ml.build_index --catalog "$OUT/catalog/catalog.csv" --api-url "$API"
python -m shelfsense_ml.evaluate_retrieval --queries "$OUT/retrieval/queries.csv" --api-url "$API" --dataset synthetic-demo
python -m shelfsense_ml.prepare_detection split --manifest "$OUT/shelves/manifest.csv" --root "$OUT/shelves" \
  --heldout-stores store-04
python -m shelfsense_ml.evaluate_detector --via-api --api-url "$API" --data "$OUT/shelves/data.yaml" \
  --model-version served-model --dataset synthetic-demo
echo "demo complete: open the dashboard (http://localhost:8080)"
