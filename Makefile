# SupportPilot – one-command pipeline steps.  `make help` lists targets.
PY ?= python
SP  = $(PY) -m supportpilot

.PHONY: help llm-check setup test lint data baseline zeroshot tune train train-best evaluate rag-eval simulate monitor gate pipeline app mlflow tensorboard notebook release aws-deploy aws-teardown clean

help:
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-12s %s\n", $$1, $$2}'

llm-check: ## verify Fireworks key + models, show spend so far
	$(SP) llm-check

setup: ## install dependencies + package (editable)
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e . --no-deps

test: ## unit + smoke tests (offline, mock LLM)
	$(PY) -m pytest

lint: ## ruff static checks
	ruff check src tests app aws

data: ## download, validate, split, augment, version Banking77
	$(SP) data

baseline: ## TF-IDF + LR, with and without augmentation
	$(SP) baseline && $(SP) baseline --no-aug

zeroshot: ## zero-shot LLM classification baseline (Fireworks)
	$(SP) zeroshot

tune: ## Optuna hyper-parameter sweep (GPU recommended)
	$(SP) tune

train: ## fine-tune DistilBERT (+ no-augmentation ablation)
	$(SP) train && $(SP) train --no-aug

train-best: ## fine-tune DistilBERT with the best Optuna params
	$(SP) train --use-best-params

evaluate: ## metrics, figures, TensorBoard + MLflow dashboards
	$(SP) evaluate

rag-eval: ## RAG + agent auto-evaluation (LLM-as-judge)
	$(SP) rag-eval

simulate: ## simulate production traffic (no LLM)
	$(SP) simulate -n 300

monitor: ## drift / monitoring report
	$(SP) monitor

gate: ## metric quality gate (run before deploying)
	$(SP) gate

pipeline: data baseline train zeroshot evaluate rag-eval simulate monitor gate ## full pipeline

app: ## run the Streamlit demo
	$(PY) -m streamlit run app/streamlit_app.py

mlflow: ## MLflow UI on http://localhost:5000
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

tensorboard: ## TensorBoard on http://localhost:6006
	tensorboard --logdir reports/tensorboard

notebook: ## regenerate the notebook from notebooks/build_notebook.py
	$(PY) notebooks/build_notebook.py

release: ## gated model release to the Hugging Face Hub (make release HF_REPO=user/name)
	$(SP) hub-upload --repo $(HF_REPO)

aws-deploy: ## optional: deploy classifier to AWS Lambda + S3
	bash aws/deploy.sh

aws-teardown: ## optional: delete all AWS resources
	bash aws/teardown.sh

clean:
	rm -rf .cache logs .pytest_cache
