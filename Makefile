.PHONY: install inspect validate prepare train evaluate test api app lint

install:
	python -m pip install -e .
	python -m pip install -r requirements.txt

inspect:
	python scripts/inspect_dataset.py

validate:
	python scripts/validate_dataset.py

prepare:
	python scripts/prepare_yolo_dataset.py

train:
	python scripts/train.py

evaluate:
	python scripts/evaluate.py --split test

test:
	pytest

api:
	uvicorn api.main:app --reload

app:
	streamlit run app/streamlit_app.py

lint:
	ruff check .
