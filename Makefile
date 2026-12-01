.PHONY: install test lint ingest eval

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check .

ingest:
	altair-rag ingest

eval:
	altair-rag eval
