# AWS Lambda container image for the intent classifier.
# Build from the repo root (see aws/deploy.sh):
#   docker build --platform linux/amd64 --provenance=false -f aws/lambda/Dockerfile -t supportpilot-intent .
FROM public.ecr.aws/lambda/python:3.11

# CPU-only PyTorch keeps the image ~1 GB instead of ~5 GB.
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir "transformers>=4.46"

ENV HF_HOME=/tmp/hf MODEL_DIR=/var/task/model
COPY models/intent_classifier/ ${LAMBDA_TASK_ROOT}/model/
COPY aws/lambda/handler.py ${LAMBDA_TASK_ROOT}/

CMD ["handler.lambda_handler"]
