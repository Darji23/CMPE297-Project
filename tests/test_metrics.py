import numpy as np

from supportpilot.metrics import classification_metrics, expected_calibration_error, top_k_accuracy
from supportpilot.monitoring import psi


def test_perfect_predictions():
    labels = ["a", "b", "c"]
    probs = np.eye(3)
    m = classification_metrics(["a", "b", "c"], probs, labels)
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0 and m["ece"] < 1e-9


def test_top_k():
    probs = np.array([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]])
    assert top_k_accuracy(np.array([1, 0]), probs, 1) == 0.0
    assert top_k_accuracy(np.array([1, 0]), probs, 2) == 0.5


def test_ece_overconfident():
    conf = np.array([0.99] * 10)
    correct = np.array([1] * 5 + [0] * 5, dtype=float)
    assert abs(expected_calibration_error(conf, correct) - 0.49) < 1e-6


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(10, 2, 2000)
    assert psi(ref, rng.normal(10, 2, 2000)) < 0.05
    assert psi(ref, rng.normal(14, 2, 2000)) > 0.2
