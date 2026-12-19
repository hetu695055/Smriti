PYTHON ?= python

.PHONY: setup test lint train-video eval-video api web

setup:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest -v tests/

download-ucf:
	$(PYTHON) -m smriti.data.download_ucf

prepare-data:
	$(PYTHON) -m smriti.data.prepare_ucf

train-video:
	$(PYTHON) -m smriti.train.train_video --config configs/train_video.yaml

eval-video:
	$(PYTHON) -m smriti.train.eval_video --config configs/train_video.yaml

api:
	$(PYTHON) -m uvicorn smriti.api.main:app --host 0.0.0.0 --port 8000 --reload

savings:
	$(PYTHON) scripts/savings_calc.py
