PY=python

.PHONY: help install serve static test test-js benchmark benchmark-fairface parity-fixtures docker-build docker-up clean

help:
	@echo "make install            Install Python dependencies (with pytest)"
	@echo "make serve              Run the Flask server on :5000"
	@echo "make static             Build the static site into _site/ (what Vercel serves)"
	@echo "make test               Run the Python tests"
	@echo "make test-js            Run the JavaScript tests (needs Node.js)"
	@echo "make benchmark          EAR eye-state benchmark on CEW (data/CEW)"
	@echo "make benchmark-fairface EAR differences across groups on FairFace (data/FairFace)"
	@echo "make parity-fixtures    Rebuild the JS/Python parity test data"
	@echo "make docker-build       Build the Docker image"
	@echo "make docker-up          Run it with docker compose on :5000"
	@echo "make clean              Remove caches"

install:
	$(PY) -m pip install -r requirements-dev.txt

serve:
	$(PY) -m flask --app src.api.app run --host=0.0.0.0 --port=5000

static:
	sh scripts/build_static.sh

test:
	$(PY) -m pytest -q

test-js:
	node --test tests/js/*.test.js

benchmark:
	$(PY) scripts/benchmark_cew.py --data-dir data/CEW/dataset_B_FacialImages --output-dir results/cew

benchmark-fairface:
	$(PY) scripts/benchmark_fairface.py

parity-fixtures:
	$(PY) scripts/make_parity_fixtures.py

docker-build:
	docker build -t driver-alertness:latest .

docker-up:
	docker compose up --build

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	rm -rf _site

.DEFAULT_GOAL := help
