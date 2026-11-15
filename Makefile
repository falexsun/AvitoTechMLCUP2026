.PHONY: setup lint format test check-data train validate notebook

CONFIG ?= configs/catboost_baseline.yaml
SUB ?=

setup:
	uv sync --python 3.11
	uv run pre-commit install
	uv run nbstripout --install
	@test -f .env || (cp .env.example .env && echo "Создан .env — поправьте AUTHOR/DEVICE/пути")

lint:
	uv run ruff check src scripts tests

format:
	uv run ruff format src scripts tests
	uv run ruff check --fix src scripts tests

test:
	uv run pytest

check-data:
	uv run python scripts/check_data.py

train:
	uv run python scripts/train_catboost.py --config $(CONFIG)

validate:
	uv run python scripts/validate_submission.py $(SUB)

notebook:
	uv run jupyter lab
