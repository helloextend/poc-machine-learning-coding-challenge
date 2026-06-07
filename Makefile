.PHONY: data train eval test lint

data:
	uv run python data/generate.py

train:
	uv run python models/return-risk/src/train.py

eval:
	uv run python models/return-risk/src/train.py --eval-only

test:
	uv run pytest

lint:
	uv run ruff check .
