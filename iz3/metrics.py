"""Closed-set classification metrics with explicit denominators."""
import numpy as np


def cmatrix(y, pred, n_classes):
    y, pred = np.asarray(y), np.asarray(pred)
    if y.shape != pred.shape or y.ndim != 1 or not len(y):
        raise ValueError("Expected equally sized nonempty label vectors.")
    if not all(np.issubdtype(x.dtype, np.integer) and (x >= 0).all() and (x < n_classes).all()
               for x in (y, pred)):
        raise ValueError("Invalid class IDs.")
    return np.bincount(y * n_classes + pred, minlength=n_classes ** 2).reshape(n_classes, n_classes)


def ratio(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.zeros(a.shape, dtype=float), where=b != 0)


def summarize(y, pred, confidence, n_classes, tau):
    matrix = cmatrix(y, pred, n_classes)
    y, pred = np.asarray(y), np.asarray(pred)
    confidence = np.asarray(confidence, dtype=float)
    if confidence.shape != y.shape or not np.isfinite(confidence).all() or not ((confidence >= 0) & (confidence <= 1)).all():
        raise ValueError("Invalid confidence values.")
    true_pos = matrix.diagonal()
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    recall = ratio(true_pos, support)
    precision = ratio(true_pos, predicted)
    f1 = ratio(2 * true_pos, support + predicted)
    errors = y != pred
    confident_errors = errors & (confidence >= tau)
    n_error, n_conf_error = int(errors.sum()), int(confident_errors.sum())
    return {
        "n": len(y), "accuracy": float(true_pos.sum() / len(y)),
        "macro_f1": float(f1.mean()), "balanced_accuracy": float(recall.mean()),
        "confidence_threshold": tau, "errors": n_error, "confident_errors": n_conf_error,
        "confident_error_rate_all": n_conf_error / len(y),
        "confident_error_rate_among_errors": n_conf_error / n_error if n_error else None,
        "per_class": [
            {"class_id": c, "support": int(support[c]), "predicted": int(predicted[c]),
             "precision": float(precision[c]), "recall": float(recall[c]), "f1": float(f1[c])}
            for c in range(n_classes)
        ],
    }, matrix
