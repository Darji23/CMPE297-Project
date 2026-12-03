"""Data stage: download -> validate -> clean -> split -> augment -> version.

Inputs : the two official Banking77 CSVs (columns ``text``, ``category``).
Outputs: data/processed/{train,train_aug,val,test}.csv, labels.json and
         manifest.json (row counts + SHA-256 of every file = lightweight data
         versioning, committed to git so every model can be traced to the
         exact data it was trained on).
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from supportpilot.augment import augment_dataframe
from supportpilot.config import ensure_dir, p

SPLITS = ("train", "train_aug", "val", "test")


class DataValidationError(ValueError):
    pass


# ----------------------------------------------------------------------------- download
def download(cfg: dict, force: bool = False) -> dict[str, Path]:
    raw = ensure_dir(p(cfg, "raw_dir"))
    out = {}
    for split in ("train", "test"):
        dest = raw / f"{split}.csv"
        if force or not dest.exists():
            url = cfg["data"][f"{split}_url"]
            print(f"[data] downloading {url}")
            urllib.request.urlretrieve(url, dest)
        out[split] = dest
    return out


def load_raw(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = p(cfg, "raw_dir")
    train = pd.read_csv(raw / "train.csv")
    test = pd.read_csv(raw / "test.csv")
    return _standardise(train), _standardise(test)


def _standardise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={"category": "label"})
    return df[["text", "label"]]


# ----------------------------------------------------------------------------- validation
def validate(df: pd.DataFrame, cfg: dict, name: str, expect_all_labels: bool = True) -> dict:
    """Schema + content checks. Raises DataValidationError on hard failures and
    returns a report dict (logged to MLflow / saved to reports)."""
    errors, report = [], {"split": name, "rows": int(len(df))}
    missing_cols = {"text", "label"} - set(df.columns)
    if missing_cols:
        raise DataValidationError(f"{name}: missing columns {missing_cols}")
    if df["text"].isna().any() or df["label"].isna().any():
        errors.append("null values present")
    lengths = df["text"].astype(str).str.len()
    report["min_chars"], report["max_chars"] = int(lengths.min()), int(lengths.max())
    too_short = int((lengths < cfg["data"]["min_chars"]).sum())
    too_long = int((lengths > cfg["data"]["max_chars"]).sum())
    report["too_short"], report["too_long"] = too_short, too_long
    n_labels = df["label"].nunique()
    report["num_labels"] = int(n_labels)
    if expect_all_labels and n_labels != cfg["data"]["expected_num_labels"]:
        errors.append(f"expected {cfg['data']['expected_num_labels']} labels, found {n_labels}")
    report["duplicates"] = int(df.duplicated(subset=["text"]).sum())
    counts = df["label"].value_counts()
    report["min_class_count"], report["max_class_count"] = int(counts.min()), int(counts.max())
    report["imbalance_ratio"] = round(float(counts.max() / counts.min()), 2)
    report["errors"] = errors
    if errors:
        raise DataValidationError(f"{name}: " + "; ".join(errors))
    return report


# ----------------------------------------------------------------------------- cleaning
_ws = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Minimal normalisation. We deliberately keep case/punctuation: the
    uncased DistilBERT tokenizer lower-cases itself and punctuation such as '?'
    carries signal for intent detection."""
    return _ws.sub(" ", str(text)).strip()


def clean(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.copy()
    df["text"] = df["text"].map(clean_text)
    lengths = df["text"].str.len()
    df = df[(lengths >= cfg["data"]["min_chars"]) & (lengths <= cfg["data"]["max_chars"])]
    df = df.drop_duplicates(subset=["text"])
    return df.reset_index(drop=True)


def remove_leakage(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop training rows whose (lower-cased) text also appears in test."""
    test_texts = set(test["text"].str.lower())
    mask = train["text"].str.lower().isin(test_texts)
    return train[~mask].reset_index(drop=True), int(mask.sum())


# ----------------------------------------------------------------------------- versioning
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(out_dir: Path, extra: dict) -> dict:
    files = sorted(out_dir.glob("*.csv")) + [out_dir / "labels.json"]
    manifest = {
        "files": {f.name: {"sha256": _sha256(f), "bytes": f.stat().st_size} for f in files if f.exists()},
        **extra,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


# ----------------------------------------------------------------------------- main entry
def prepare(cfg: dict, train_raw: pd.DataFrame | None = None, test_raw: pd.DataFrame | None = None) -> dict:
    """Full data stage. Pass dataframes directly to skip the download (tests)."""
    if train_raw is None or test_raw is None:
        download(cfg)
        train_raw, test_raw = load_raw(cfg)
    train_raw, test_raw = _standardise(train_raw), _standardise(test_raw)

    expect_all = cfg["data"]["expected_num_labels"] is not None
    reports = [validate(train_raw, cfg, "train_raw", expect_all), validate(test_raw, cfg, "test_raw", expect_all)]

    train, test = clean(train_raw, cfg), clean(test_raw, cfg)
    train, n_leak = remove_leakage(train, test)

    seed = cfg["project"]["seed"]
    train, val = train_test_split(
        train, test_size=cfg["data"]["val_size"], stratify=train["label"], random_state=seed
    )
    train, val = train.reset_index(drop=True), val.reset_index(drop=True)

    aug_cfg = cfg["augmentation"]
    if aug_cfg["enabled"] and aug_cfg["method"] != "none":
        train_aug = augment_dataframe(train, aug_cfg, seed=seed)
    else:
        train_aug = train.copy()

    labels = sorted(train["label"].unique())
    out = ensure_dir(p(cfg, "processed_dir"))
    for name, df in {"train": train, "train_aug": train_aug, "val": val, "test": test}.items():
        df.to_csv(out / f"{name}.csv", index=False)
    (out / "labels.json").write_text(json.dumps(labels, indent=2))

    summary = {
        "num_labels": len(labels),
        "rows": {"train": len(train), "train_aug": len(train_aug), "val": len(val), "test": len(test)},
        "leakage_rows_removed": n_leak,
        "validation": reports,
    }
    write_manifest(out, summary)
    print(f"[data] {json.dumps(summary['rows'])}  leakage removed={n_leak}")
    return summary


def load_splits(cfg: dict) -> tuple[dict[str, pd.DataFrame], list[str]]:
    out = p(cfg, "processed_dir")
    if not (out / "labels.json").exists():
        raise FileNotFoundError("Processed data not found – run `python -m supportpilot data` first.")
    splits = {s: pd.read_csv(out / f"{s}.csv") for s in SPLITS if (out / f"{s}.csv").exists()}
    labels = json.loads((out / "labels.json").read_text())
    return splits, labels
