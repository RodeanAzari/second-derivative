# Mirrors CI (CLAUDE.md 15.1). On Windows without make, run the uv commands directly.
.PHONY: install lint format typecheck test audit licences check

install:
	uv sync
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .

typecheck:
	uv run mypy

test:
	uv run pytest --cov --cov-report=term-missing

audit:
	uv run pip-audit --skip-editable

# peewee (a yfinance dependency) is MIT: its wheel ships the MIT text but no licence metadata.
licences:
	uv run pip-licenses --from=mixed --partial-match --ignore-packages second-derivative peewee --allow-only "MIT;BSD;Apache;ISC;Python Software Foundation;PSF;MPL;Mozilla Public License 2.0;NCSA"

check: lint typecheck test audit licences
