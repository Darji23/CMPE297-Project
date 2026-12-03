import json
from pathlib import Path

import pandas as pd
import pytest

from supportpilot.augment import augment_dataframe, eda
from supportpilot.data import DataValidationError, clean_text, load_splits, remove_leakage, validate


def test_prepare_writes_versioned_splits(prepared):
    splits, labels = load_splits(prepared)
    assert set(splits) == {"train", "train_aug", "val", "test"}
    assert len(labels) == 8
    # val is stratified: every intent represented
    assert set(splits["val"]["label"]) == set(labels)
    # augmentation only grows the training split
    assert len(splits["train_aug"]) > len(splits["train"])
    # no overlap between train and test texts
    assert not set(splits["train"]["text"].str.lower()) & set(splits["test"]["text"].str.lower())
    manifest = json.loads((Path(prepared["paths"]["processed_dir"]) / "manifest.json").read_text())
    assert "train.csv" in manifest["files"] and len(manifest["files"]["train.csv"]["sha256"]) == 64


def test_validation_rejects_wrong_label_count(cfg):
    df = pd.DataFrame({"text": ["hello there", "my card"], "label": ["a", "b"]})
    with pytest.raises(DataValidationError):
        validate(df, cfg, "bad")


def test_validation_rejects_missing_columns(cfg):
    with pytest.raises(DataValidationError):
        validate(pd.DataFrame({"x": [1]}), cfg, "bad")


def test_leakage_removed():
    train = pd.DataFrame({"text": ["Card lost", "hello"], "label": ["a", "b"]})
    test = pd.DataFrame({"text": ["card lost"], "label": ["a"]})
    out, n = remove_leakage(train, test)
    assert n == 1 and out["text"].tolist() == ["hello"]


def test_clean_text():
    assert clean_text("  my   card\n is lost ") == "my card is lost"


def test_eda_is_deterministic_and_keeps_labels():
    import random

    a = eda("why was my card payment declined today", random.Random(0), 0.2, 0.2, 0.3)
    b = eda("why was my card payment declined today", random.Random(0), 0.2, 0.2, 0.3)
    assert a == b
    df = pd.DataFrame({"text": ["why was my card payment declined today"] * 3, "label": ["x"] * 3})
    out = augment_dataframe(df, {"n_aug_per_example": 1, "p_swap": 0.2, "p_delete": 0.2, "p_synonym": 0.3})
    assert set(out["label"]) == {"x"}
