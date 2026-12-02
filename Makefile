.PHONY: all run lint

all: run

run:
	uv run streamlit run src/visioner/app.py

lint:
	uv run ruff check src
