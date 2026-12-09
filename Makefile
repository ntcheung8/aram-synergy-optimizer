.PHONY: setup lint format test test-unit test-spark sync-ddragon benchmark-pairs train-model train-real serve-api load-test bundle-validate clean

setup:
	uv sync --python 3.12 --all-extras

lint:
	uv run ruff check src tests jobs app
	uv run ruff format --check src tests jobs app

format:
	uv run ruff format src tests jobs app

test-unit:
	uv run pytest -m unit

test-spark:
	uv run pytest -m spark --run-spark

test:
	uv run pytest --run-spark

sync-ddragon:
	uv run python jobs/run_ddragon_sync.py

benchmark-pairs:
	uv run python jobs/run_pair_benchmark.py --synthetic-matches 2000

train-model:
	uv run python jobs/run_train_model.py --output-dir data/artifacts

train-real:
	uv run python jobs/run_train_model.py \
		--gold-root data/delta/gold \
		--ddragon-path data/ddragon \
		--output-dir data/artifacts

PORT ?= 8000

serve-api:
	ARAM_MODEL_ARTIFACT_PATH=data/artifacts/model_artifact.json \
	ARAM_SYNERGY_GRAPH_PATH=data/artifacts/synergy_graph.json \
	uv run uvicorn app.main:create_app --factory --reload --port $(PORT)

load-test:
	uv run python -m jobs.run_load_test --artifact-path data/artifacts/model_artifact.json --requests 50

bundle-validate:
	databricks bundle validate -t dev

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache spark-warehouse metastore_db derby.log data/delta
