"""Metrics for checking the eye-closed rule against labeled images.

The live dashboard calls an eye closed when the average EAR of both eyes
falls below a threshold. These helpers measure how well that rule separates
open and closed eyes on a labeled dataset. Label 1 means closed, 0 means open.
"""
from typing import Dict, Sequence

import numpy as np


def classify_closed(ears: Sequence[float], threshold: float) -> np.ndarray:
    """Return 1 where the EAR is below the threshold (eye closed), else 0."""
    return (np.asarray(ears, dtype=float) < threshold).astype(int)


def binary_metrics(labels: Sequence[int], predictions: Sequence[int]) -> Dict[str, float]:
    """Accuracy, precision, recall, F1 and specificity, with closed as the positive class."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(predictions, dtype=int)
    if y.shape != p.shape:
        raise ValueError("labels and predictions must have the same length")
    tp = int(np.sum((p == 1) & (y == 1)))
    tn = int(np.sum((p == 0) & (y == 0)))
    fp = int(np.sum((p == 1) & (y == 0)))
    fn = int(np.sum((p == 0) & (y == 1)))
    total = len(y)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": total,
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def roc_auc(labels: Sequence[int], ears: Sequence[float]) -> float:
    """Area under the ROC curve when a lower EAR means a closed eye.

    Computed as the probability that a random closed-eye image has a lower EAR
    than a random open-eye image (ties count half).
    """
    y = np.asarray(labels, dtype=int)
    e = np.asarray(ears, dtype=float)
    closed = e[y == 1]
    opened = e[y == 0]
    if len(closed) == 0 or len(opened) == 0:
        raise ValueError("need both open and closed examples")
    lower = (closed[:, None] < opened[None, :]).sum()
    ties = (closed[:, None] == opened[None, :]).sum()
    return float((lower + 0.5 * ties) / (len(closed) * len(opened)))


def best_threshold(labels: Sequence[int], ears: Sequence[float]) -> float:
    """EAR threshold with the highest accuracy on the given data.

    Candidates are midpoints between consecutive sorted EAR values.
    """
    y = np.asarray(labels, dtype=int)
    e = np.asarray(ears, dtype=float)
    values = np.unique(e)
    if len(values) < 2:
        return float(values[0]) if len(values) else 0.0
    candidates = (values[:-1] + values[1:]) / 2.0
    accuracies = [np.mean(classify_closed(e, t) == y) for t in candidates]
    return float(candidates[int(np.argmax(accuracies))])


def cross_validated_threshold(labels: Sequence[int], ears: Sequence[float],
                              folds: int = 5, seed: int = 0) -> Dict[str, object]:
    """Pick the threshold on k-1 folds and score it on the held-out fold.

    This gives an honest accuracy for a tuned threshold, since no image is
    scored with a threshold that was chosen using that image.
    """
    y = np.asarray(labels, dtype=int)
    e = np.asarray(ears, dtype=float)
    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(y), dtype=int)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        fold_of[idx] = np.arange(len(idx)) % folds

    predictions = np.zeros(len(y), dtype=int)
    thresholds = []
    for k in range(folds):
        train = fold_of != k
        test = fold_of == k
        t = best_threshold(y[train], e[train])
        thresholds.append(t)
        predictions[test] = classify_closed(e[test], t)

    result = binary_metrics(y, predictions)
    result["fold_thresholds"] = thresholds
    return result
