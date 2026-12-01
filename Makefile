PYTHON ?= .venv/bin/python
.PHONY: setup pipeline test run drift mlflow package
setup:
	python3.12 -m venv .venv
	$(PYTHON) -m pip install -r requirements-lock.txt
pipeline:
	$(PYTHON) -m careerfit.cli pipeline
test:
	$(PYTHON) -m pytest --cov=careerfit --cov-report=term-missing
run:
	$(PYTHON) -m careerfit.cli serve
drift:
	$(PYTHON) -m careerfit.cli drift-demo
mlflow:
	.venv/bin/mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
package:
	$(PYTHON) scripts/package_submission.py
