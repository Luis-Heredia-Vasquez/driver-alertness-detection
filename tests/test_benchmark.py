"""Tests for the eye-state benchmark metrics in src/utils/benchmark.py."""
import numpy as np
import pytest

from src.utils.benchmark import (
    best_threshold, binary_metrics, classify_closed, cross_validated_threshold, roc_auc,
)


def test_classify_closed_uses_strict_less_than():
    assert classify_closed([0.1, 0.2, 0.3], 0.2).tolist() == [1, 0, 0]


def test_binary_metrics_counts():
    m = binary_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1)
    assert m["accuracy"] == 0.5
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["specificity"] == 0.5


def test_binary_metrics_no_positive_predictions():
    m = binary_metrics([1, 0], [0, 0])
    assert m["precision"] == 0.0
    assert m["f1"] == 0.0


def test_binary_metrics_length_mismatch():
    with pytest.raises(ValueError):
        binary_metrics([1, 0], [1])


def test_roc_auc_perfect_and_reversed():
    labels = [1, 1, 0, 0]
    assert roc_auc(labels, [0.05, 0.1, 0.3, 0.35]) == 1.0
    assert roc_auc(labels, [0.3, 0.35, 0.05, 0.1]) == 0.0


def test_roc_auc_ties_count_half():
    assert roc_auc([1, 0], [0.2, 0.2]) == 0.5


def test_roc_auc_needs_both_classes():
    with pytest.raises(ValueError):
        roc_auc([1, 1], [0.1, 0.2])


def test_best_threshold_separates_classes():
    labels = [1, 1, 1, 0, 0, 0]
    ears = [0.05, 0.08, 0.12, 0.22, 0.28, 0.30]
    t = best_threshold(labels, ears)
    assert 0.12 < t < 0.22
    assert (classify_closed(ears, t) == np.array(labels)).all()


def test_cross_validated_threshold_on_separable_data():
    rng = np.random.default_rng(1)
    closed = rng.uniform(0.02, 0.12, 100)
    opened = rng.uniform(0.22, 0.35, 100)
    ears = np.concatenate([closed, opened])
    labels = np.array([1] * 100 + [0] * 100)
    result = cross_validated_threshold(labels, ears, folds=5)
    assert result["accuracy"] == 1.0
    assert len(result["fold_thresholds"]) == 5
    assert all(0.12 <= t <= 0.22 for t in result["fold_thresholds"])
