.PHONY: data train eval test lint ground-truth check-calibration render-docs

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

ground-truth:
	uv run python -m interviewer.tools.compute_ground_truth

check-calibration:
	uv run python -m interviewer.tools.check_calibration

render-docs:
	uv run python -m interviewer.tools.render_docs
