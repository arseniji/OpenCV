"""Evaluate frozen weights: digit and exact full-number metrics; worst examples."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import read_part, sha_file, write_json
from model import batches, model_for, predict

plt.rcParams.update({"font.family": ["Times New Roman", "DejaVu Serif"], "font.size": 12})


def scores(y, probs, rows):
    pred = probs.argmax(1)
    conf = probs.max(1)
    truth_prob = probs[np.arange(len(y)), y]
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (y, pred), 1)
    digit_rows, number_rows, length_stats = [], [], defaultdict(lambda: [0, 0])
    for row in rows:
        start, truth = row["first"], row["text"]
        k = len(truth)
        end = start + k
        got = "".join(map(str, pred[start:end].tolist()))
        failures = sum(a != b for a, b in zip(truth, got, strict=True))
        correct = failures == 0
        length_stats[k][0] += int(correct)
        length_stats[k][1] += 1
        number_rows.append({"source_id": row["id"], "truth": truth, "prediction": got,
                            "length": k, "exact": int(correct), "digit_errors": failures,
                            "mean_loss": float(-np.log(truth_prob[start:end].clip(1e-12)).mean())})
        for j, i in enumerate(range(start, end)):
            digit_rows.append({"source_id": row["id"], "position": j + 1, "array_index": i,
                               "truth": int(y[i]), "prediction": int(pred[i]), "confidence": float(conf[i]),
                               "true_probability": float(truth_prob[i])})
    exact_num = sum(r["exact"] for r in number_rows)
    multi = [r for r in number_rows if r["length"] > 1]
    exact_multi = sum(r["exact"] for r in multi)
    digit_correct = int((pred == y).sum())
    result = {"digit_accuracy": digit_correct / len(y), "digit_correct": digit_correct, "digit_count": len(y),
              "number_accuracy_all": exact_num / len(rows), "number_correct_all": exact_num, "number_count_all": len(rows),
              "number_accuracy_multi": exact_multi / len(multi) if multi else None,
              "number_correct_multi": exact_multi, "number_count_multi": len(multi),
              "by_length": {k: {"correct": a, "count": b, "accuracy": a / b} for k, (a, b) in sorted(length_stats.items())},
              "class_counts": dict(sorted(Counter(y.tolist()).items())), "confusion": matrix.tolist()}
    return result, digit_rows, number_rows


def csv_write(path, rows, fields=None):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def confusion_plot(matrix, out, normalized=False):
    fig, ax = plt.subplots(figsize=(5.5, 5.15), layout="constrained")
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1 if normalized else None)
    ax.set(xlabel="Предсказанная цифра", ylabel="Истинная цифра", xticks=range(10), yticks=range(10))
    threshold = matrix.max() * .51
    for (j, i), val in np.ndenumerate(matrix):
        label = f"{val:.2f}" if normalized else str(val)
        ax.text(i, j, label, ha="center", va="center", color="white" if val > threshold else "#142a49", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=.81, label="Доля по строке" if normalized else "Число цифр")
    fig.savefig(out, dpi=190, facecolor="white")
    plt.close(fig)


def error_plot(x, worst, out):
    fig, ax = plt.subplots(2, 4, figsize=(8, 4.35), layout="constrained")
    for i, axis in enumerate(ax.flat):
        axis.axis("off")
        if i >= len(worst):
            continue
        r = worst[i]
        axis.imshow(x[r["array_index"]], interpolation="nearest")
        axis.set_title(f"{r['truth']} → {r['prediction']}, p={r['confidence']:.6f}".replace(".", ","),
                       color="#8c2835", fontsize=12)
        axis.text(.5, -.04, f"{r['source_id']} · поз. {r['position']}", transform=axis.transAxes,
                  ha="center", va="top", fontsize=9)
    fig.savefig(out, dpi=190, facecolor="white")
    plt.close(fig)


def numbers_plot(x, info, worst, out):
    lookup = {r["id"]: r for r in info}
    fig, axes = plt.subplots(len(worst), 1, figsize=(7.5, 1.35 * len(worst)), layout="constrained", squeeze=False)
    for axis, row in zip(axes[:, 0], worst, strict=True):
        r = lookup[row["source_id"]]
        start, stop = r["first"], r["first"] + row["length"]
        strip = np.concatenate(list(x[start:stop]), axis=1)
        axis.imshow(strip, interpolation="nearest")
        axis.set_title(f"{row['source_id']}: {row['truth']} → {row['prediction']}", loc="center")
        axis.axis("off")
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--part", choices=("val", "test"), default="test")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--no-images", action="store_true", help="Сохранить только численные результаты.")
    a = p.parse_args()
    meta = json.loads((a.run / "run.json").read_text(encoding="utf-8"))
    weights = a.run / "weights.pt"
    if meta["weights_sha256"] != sha_file(weights):
        raise ValueError("Файл весов изменён после фиксации запуска.")
    torch.set_num_threads(a.threads)
    net = model_for(meta["architecture"])
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    x, y, rows = read_part(a.data, a.part)
    probs = predict(net, batches(x, y))
    result, digits, numbers = scores(y, probs, rows)
    result.update({"model_source": meta["source_protocol"], "source_manifest_sha256": meta["source_manifest_sha256"],
                   "target_manifest_sha256": sha_file(a.data / "manifest.json"), "part": a.part,
                   "weights_sha256": meta["weights_sha256"], "best_epoch": meta["best_epoch"]})
    a.out.mkdir(parents=True, exist_ok=True)
    worst = sorted((r for r in digits if r["truth"] != r["prediction"]),
                   key=lambda r: (-r["confidence"], r["source_id"], r["position"]))
    bad_numbers = sorted((r for r in numbers if r["length"] > 1 and not r["exact"]),
                         key=lambda r: (-r["digit_errors"], -r["mean_loss"], r["source_id"]))
    write_json(a.out / "metrics.json", result)
    csv_write(a.out / "digits.csv", digits)
    csv_write(a.out / "numbers.csv", numbers)
    csv_write(a.out / "worst_digits.csv", worst[:25], digits[0].keys())
    csv_write(a.out / "worst_numbers.csv", bad_numbers[:25], numbers[0].keys())
    matrix = np.array(result["confusion"])
    totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=float), where=totals > 0)
    np.savetxt(a.out / "confusion.csv", matrix, fmt="%d", delimiter=",")
    np.savetxt(a.out / "confusion_normalized.csv", normalized, fmt="%.6f", delimiter=",")
    if not a.no_images:
        confusion_plot(matrix, a.out / "confusion.png")
        confusion_plot(normalized, a.out / "confusion_normalized.png", normalized=True)
        if worst:
            error_plot(x, worst[:8], a.out / "worst_digits.png")
        if bad_numbers:
            numbers_plot(x, rows, bad_numbers[:4], a.out / "worst_numbers.png")
            almost_right = next((r for r in bad_numbers if 2 * r["digit_errors"] < r["length"]), None)
            if almost_right:
                numbers_plot(x, rows, [almost_right], a.out / "majority_error.png")
    print({k: v for k, v in result.items() if k.endswith("accuracy") or k.startswith("number_accuracy")})


if __name__ == "__main__":
    main()
