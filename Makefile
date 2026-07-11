.PHONY: setup lint format test ci clean docker-build docker-run help

help:
	@echo "l1-gec developer commands"
	@echo "  make setup         Install dependencies and package in editable mode (pip-based)"
	@echo "  make setup-uv      Same, via 'uv sync' — installs deps + the dev group automatically"
	@echo "                     (pytest, pytest-cov, coverage, ruff, black, mypy), no --extra needed"
	@echo "  make lint          Run ruff (style/lint) and black --check (formatting)"
	@echo "  make format        Auto-fix lint issues and reformat with black"
	@echo "  make test          Run the pytest suite with coverage"
	@echo "  make ci            Run lint + test (mirrors .github/workflows/ci.yml)"
	@echo "  make clean         Remove caches, build artifacts, and logs"
	@echo "  make docker-build  Build the reproducible Docker image"
	@echo "  make docker-run    Run an interactive shell inside the Docker image"

setup:
	pip install --upgrade pip
	pip install -r requirements.txt
	pip install -e ".[dev]"

setup-uv:
	uv sync
	@echo "Note: 'uv sync' installs the [dependency-groups] dev group automatically"
	@echo "(pytest, pytest-cov, coverage, ruff, black, mypy) — no --extra flag needed."

lint:
	ruff check src tests
	black --check src tests

format:
	ruff check --fix src tests
	black src tests

test:
	pytest

ci: lint test

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov build dist *.egg-info logs

docker-build:
	docker build -t l1-gec:latest .

docker-run:
	docker run --rm -it -v $(CURDIR):/workspace l1-gec:latest bash
