"""Pixel counts; ignored pixels never enter any denominator."""
import numpy as np


def confusion(y, pred, classes=19, ignore=255):
    y, pred = np.asarray(y), np.asarray(pred)
    if y.shape != pred.shape:
        raise ValueError("Shape mismatch")
    valid = y != ignore
    if not np.isin(y[valid], range(classes)).all() or not np.isin(pred[valid], range(classes)).all():
        raise ValueError("Unexpected class ID")
    return np.bincount(classes * y[valid].astype(np.int64) + pred[valid],
                       minlength=classes * classes).reshape(classes, classes)


def union_iou(matrix, ids):
    ids = list(ids)
    intersection = matrix[np.ix_(ids, ids)].sum()
    union = matrix[ids].sum() + matrix[:, ids].sum() - intersection
    return None if union == 0 else float(intersection / union)


def summarize(matrix):
    matrix = np.asarray(matrix)
    tp = np.diag(matrix)
    union = matrix.sum(0) + matrix.sum(1) - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp, dtype=float), where=union > 0)
    valid_classes = union > 0
    total = matrix.sum()
    return {"valid_pixels": int(total),
            "pixel_accuracy": None if total == 0 else float(tp.sum() / total),
            "mean_iou": None if not valid_classes.any() else float(iou[valid_classes].mean()),
            "metal_rails_iou": union_iou(matrix, [17, 18]),
            "track_area_iou": union_iou(matrix, [3, 12]),
            "class_iou": [float(iou[k]) if union[k] else None for k in range(len(tp))],
            "class_support_pixels": matrix.sum(1).astype(int).tolist(),
            "mean_iou_class_ids": np.flatnonzero(valid_classes).tolist()}
