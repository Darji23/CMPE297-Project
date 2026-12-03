"""AWS Lambda handler – serves the fine-tuned DistilBERT intent classifier.

Invoked through a Lambda Function URL:
    POST {"text": "my card hasn't arrived", "top_k": 3}
 -> {"intent": "card_arrival", "confidence": 0.97, "top_k": [["card_arrival", 0.97], ...],
     "model_version": "...", "latency_ms": 12.3}

Each request is logged as one JSON line to CloudWatch Logs (free tier: 5 GB),
which is our production prediction log for monitoring.
"""

import base64
import json
import os
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = os.environ.get("MODEL_DIR", "/var/task/model")
MODEL_VERSION = os.environ.get("MODEL_VERSION", "dev")
torch.set_num_threads(2)

# Loaded once per container (cold start), reused across invocations.
TOKENIZER = AutoTokenizer.from_pretrained(MODEL_DIR)
MODEL = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).eval()
LABELS = [MODEL.config.id2label[i] for i in range(MODEL.config.num_labels)]

HEADERS = {"Content-Type": "application/json"}


def _response(status, body):
    return {"statusCode": status, "headers": HEADERS, "body": json.dumps(body)}


def lambda_handler(event, context):
    t0 = time.perf_counter()
    try:
        body = event.get("body") or "{}"
        if event.get("isBase64Encoded"):
            body = base64.b64decode(body).decode()
        payload = json.loads(body) if isinstance(body, str) else body
        text = str(payload.get("text", "")).strip()[:512]
        k = max(1, min(int(payload.get("top_k", 3)), 10))
    except (ValueError, TypeError) as e:
        return _response(400, {"error": f"bad request: {e}"})
    if not text:
        return _response(400, {"error": "field 'text' is required"})

    with torch.no_grad():
        enc = TOKENIZER(text, truncation=True, max_length=64, return_tensors="pt")
        probs = torch.softmax(MODEL(**enc).logits, dim=-1)[0]
    top = torch.topk(probs, k)
    top_k = [[LABELS[i], round(float(p), 4)] for p, i in zip(top.values.tolist(), top.indices.tolist(), strict=True)]
    out = {"intent": top_k[0][0], "confidence": top_k[0][1], "top_k": top_k, "model_version": MODEL_VERSION,
           "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
    print(json.dumps({"event": "prediction", "text_len": len(text), **out}))  # -> CloudWatch
    return _response(200, out)
