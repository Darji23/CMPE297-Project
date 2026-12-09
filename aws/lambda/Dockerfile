# AWS Lambda container image for the intent classifier.
# Build from the repo root (see aws/deploy.sh):
#   docker build --platform linux/amd64 --provenance=false -f aws/lambda/Dockerfile -t supportpilot-intent .
FROM public.ecr.aws/lambda/python:3.11

# CPU-only PyTorch keeps the image ~1.5 GB instead of ~5 GB.
# transformers 5.x (the version the model was trained/saved with) needs torch >= 2.6.
RUN pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir "transformers==5.25.1"

ENV HF_HOME=/tmp/hf MODEL_DIR=/var/task/model
COPY models/intent_classifier/ ${LAMBDA_TASK_ROOT}/model/
COPY aws/lambda/handler.py ${LAMBDA_TASK_ROOT}/
# Lambda runs the function as a non-root user: make the model files world-readable
# (model.safetensors is saved with 600 permissions on macOS).
RUN chmod -R a+rX ${LAMBDA_TASK_ROOT}/model ${LAMBDA_TASK_ROOT}/handler.py

CMD ["handler.lambda_handler"]
