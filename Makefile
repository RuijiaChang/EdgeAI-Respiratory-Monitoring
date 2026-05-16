PYTHON=.venv/bin/python
PIP=.venv/bin/pip
BACKEND_ENV=PYTHONPATH=backend
COMPOSE=docker compose

.PHONY: setup prepare-data train evaluate benchmark backend frontend docker-build docker-prepare-data docker-train docker-evaluate docker-alert-policy docker-benchmark docker-smoke-test docker-frontend-build docker-all docker-up docker-down all

setup:
	python3 -m venv .venv
	$(PIP) install -r backend/requirements.txt

prepare-data:
	$(BACKEND_ENV) $(PYTHON) backend/scripts/prepare_data.py

train:
	$(BACKEND_ENV) $(PYTHON) backend/scripts/train_all_models.py

evaluate:
	$(BACKEND_ENV) $(PYTHON) backend/scripts/evaluate_all.py

benchmark:
	$(BACKEND_ENV) $(PYTHON) backend/scripts/run_latency_benchmark.py

backend:
	$(BACKEND_ENV) $(PYTHON) backend/scripts/run_backend.py

frontend:
	cd frontend && npm install && npm run dev

docker-up:
	$(COMPOSE) up --build

docker-down:
	$(COMPOSE) down

all: prepare-data train evaluate benchmark

docker-build:
	$(COMPOSE) build backend frontend evaluator

docker-prepare-data:
	$(COMPOSE) run --rm --no-deps evaluator python backend/scripts/prepare_data.py

docker-train:
	$(COMPOSE) run --rm --no-deps evaluator python backend/scripts/train_all_models.py

docker-evaluate:
	$(COMPOSE) run --rm --no-deps evaluator python backend/scripts/evaluate_all.py

docker-alert-policy:
	$(COMPOSE) run --rm --no-deps evaluator python backend/scripts/evaluate_alert_policy.py

docker-benchmark:
	$(COMPOSE) run --rm --no-deps evaluator python backend/scripts/run_latency_benchmark.py

docker-smoke-test:
	$(COMPOSE) run --rm --no-deps evaluator python backend/scripts/smoke_test.py

docker-frontend-build:
	$(COMPOSE) run --rm --no-deps frontend npm run build

docker-all: docker-build docker-prepare-data docker-train docker-evaluate docker-alert-policy docker-benchmark docker-smoke-test docker-frontend-build
