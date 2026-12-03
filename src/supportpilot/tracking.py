"""Experiment tracking (MLflow) helpers.

Default backend is a local SQLite file (``mlflow.db``) which supports the
model registry. To use a hosted, free MLflow server (e.g. DagsHub) set
MLFLOW_TRACKING_URI / MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD in
.env – no code change needed.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path

from supportpilot.config import ROOT


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _mlflow():
    try:
        import mlflow

        return mlflow
    except ImportError:
        return None


def setup(experiment: str = "supportpilot"):
    mlflow = _mlflow()
    if mlflow is None:
        return None
    uri = os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{ROOT / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    return mlflow


@contextlib.contextmanager
def run(name: str, cfg: dict | None = None, tags: dict | None = None, enabled: bool = True):
    """Context manager yielding the mlflow module (or None if disabled)."""
    mlflow = setup() if enabled and os.environ.get("SUPPORTPILOT_DISABLE_MLFLOW") != "1" else None
    if mlflow is None:
        yield None
        return
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({"stage": name, **(tags or {})})
        if cfg:
            params = {k: str(v)[:250] for k, v in _flatten(cfg).items() if not k.startswith("paths.")}
            # MLflow limits params per batch; log in chunks
            items = list(params.items())
            for i in range(0, len(items), 90):
                mlflow.log_params(dict(items[i : i + 90]))
        yield mlflow


def log_metrics(mlflow, metrics: dict, prefix: str = "") -> None:
    if mlflow is None:
        return
    flat = {f"{prefix}{k}": float(v) for k, v in _flatten(metrics).items() if isinstance(v, (int, float))}
    mlflow.log_metrics(flat)


def log_artifacts(mlflow, path: str | Path, artifact_path: str | None = None) -> None:
    if mlflow is None:
        return
    path = Path(path)
    if path.is_dir():
        mlflow.log_artifacts(str(path), artifact_path)
    elif path.exists():
        mlflow.log_artifact(str(path), artifact_path)


def save_json(obj: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))
    return path
