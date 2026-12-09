"""Evaluate the model on the fixed images and create an automatic error report."""
import argparse
import csv
import gzip
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from data import CONDITIONS, GTSRBView, corruption, model_input, view64
from freeze import verify
from metrics import ratio, summarize
from protocol import CONFIG, HERE, N_CLASSES, digest_file, dump_json

plt.rcParams["font.family"] = ["Times New Roman", "DejaVu Serif"]
PLOT_LABELS = {"clean": "Без искажений", "blur": "Размытие", "dark": "Затемнение",
               "overexposed": "Пересвет", "rotation": "Поворот", "perspective": "Перспектива",
               "corrupted_pooled": "Все искажения"}


def class_names():
    with (HERE / "class_names.csv").open(encoding="utf-8", newline="") as f:
        return {int(row["class_id"]): row["name_ru"] for row in csv.DictReader(f)}


def evaluate_condition(model, dataset, batch_size, device):
    pred, labels, confidence, ids = [], [], [], []
    with torch.inference_mode():
        for x, y, names in DataLoader(dataset, batch_size=batch_size):
            scores = model(model_input(x, device))
            if (not isinstance(scores, torch.Tensor) or scores.shape != (len(y), N_CLASSES)
                    or not torch.isfinite(scores).all()):
                raise ValueError("TorchScript must output B×43 finite logits.")
            c, p = scores.softmax(dim=1).max(dim=1)
            pred.extend(p.tolist())
            confidence.extend(c.tolist())
            labels.extend(y.tolist())
            ids.extend(names)
    return np.array(labels), np.array(pred), np.array(confidence), ids


def grid_errors(root, dataset, result, out):
    y, pred, conf, ids = result
    idx = np.flatnonzero(y != pred)
    # High confidence wrong answers, then stable ID for ties.
    idx = sorted(idx, key=lambda i: (-conf[i], ids[i]))[:12]
    if not idx:
        return
    fig, axes = plt.subplots(3, 4, figsize=(10, 7))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), idx):
        row = dataset.rows[i]
        img = corruption(view64(root, row), dataset.condition, row["sample_id"])
        ax.imshow(img)
        ax.set_title(f"{ids[i].split('/')[-1]}\nистина {y[i]} → ответ {pred[i]}, p={conf[i]:.3f}", fontsize=11)
    fig.suptitle(f"Ошибки с наибольшей уверенностью: {PLOT_LABELS[dataset.condition]}", fontsize=15)
    fig.tight_layout()
    fig.savefig(out / f"worst_{dataset.condition}.png", dpi=140)
    plt.close(fig)


def confusion_plot(matrix, name, out):
    norm = ratio(matrix, matrix.sum(axis=1, keepdims=True))
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
    ticks = range(N_CLASSES)
    ax.set_xticks(ticks, ticks, fontsize=6, rotation=90)
    ax.set_yticks(ticks, ticks, fontsize=6)
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
    ax.set_title(f"Матрица ошибок по строкам: {PLOT_LABELS[name]}")
    fig.colorbar(im, ax=ax, label="Доля кадров класса")
    fig.tight_layout()
    fig.savefig(out / f"confusion_{name}.png", dpi=145)
    plt.close(fig)


def summary_plot(results, out):
    names = list(results)
    fig, ax = plt.subplots(figsize=(10.3, 5.1))
    xx = np.arange(len(names))
    metrics = (("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("balanced_accuracy", "Balanced accuracy"))
    for i, (name, title) in enumerate(metrics):
        ax.bar(xx + (i - 1) * 0.24, [results[c][name] for c in names], width=0.23, label=title)
    ax.set_xticks(xx, [PLOT_LABELS[c] for c in names], rotation=24, ha="right")
    ax.set_ylabel("Доля")
    ax.set_ylim(0, 1.04)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "robustness.png", dpi=145)
    plt.close(fig)


def write_condition(name, vals, matrix, results, out):
    results[name] = vals
    np.savetxt(out / f"confusion_{name}.csv", matrix, fmt="%d", delimiter=",")
    with (out / f"per_class_{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        class_rows = vals["per_class"]
        class_labels = class_names()
        writer = csv.DictWriter(f, fieldnames=[*class_rows[0], "name_ru"])
        writer.writeheader()
        for row in class_rows:
            writer.writerow({**row, "name_ru": class_labels[row["class_id"]]})
    if name in ("clean", "corrupted_pooled"):
        confusion_plot(matrix, name, out)


def most_common_errors(matrix, n=12):
    pairs = Counter({(i, j): int(v) for (i, j), v in np.ndenumerate(matrix) if i != j and v})
    return [{"true": i, "predicted": j, "n": v} for (i, j), v in pairs.most_common(n)]


def run(root, model_path, split, out, batch_size=128, device="cpu", clean_only=False):
    out.mkdir(parents=True, exist_ok=False)
    model = torch.jit.load(str(model_path), map_location=device).eval()
    report, full, worst_examples = {}, [], {}
    tau = CONFIG["confidence_threshold"]
    selected = ("clean",) if clean_only else CONDITIONS
    with gzip.open(out / "predictions.csv.gz", "wt", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["condition", "sample_id", "true", "prediction", "confidence"])
        for condition in selected:
            dataset = GTSRBView(root, split, condition)
            vals = evaluate_condition(model, dataset, batch_size, device)
            y, pred, conf, ids = vals
            metrics, matrix = summarize(y, pred, conf, N_CLASSES, tau)
            metrics["common_errors"] = most_common_errors(matrix)
            write_condition(condition, metrics, matrix, report, out)
            writer.writerows((condition, i, t, p, f"{c:.9g}") for i, t, p, c in zip(ids, y, pred, conf))
            grid_errors(root, dataset, vals, out)
            bad = sorted(np.flatnonzero(y != pred), key=lambda i: (-conf[i], ids[i]))[:12]
            worst_examples[condition] = [
                {"sample_id": ids[i], "true": int(y[i]), "prediction": int(pred[i]), "confidence": float(conf[i])}
                for i in bad]
            if condition != "clean":
                full.append((y, pred, conf))
            print(f"{condition}: n={len(y)} accuracy={metrics['accuracy']:.4f} "
                  f"macro_f1={metrics['macro_f1']:.4f} balanced_accuracy={metrics['balanced_accuracy']:.4f}", flush=True)
    if full:
        pooled, matrix = summarize(*(np.concatenate(columns) for columns in zip(*full)), N_CLASSES, tau)
        pooled["common_errors"] = most_common_errors(matrix)
        pooled["condition_mean_macro_f1"] = float(np.mean([report[c]["macro_f1"] for c in CONDITIONS[1:]]))
        pooled["minimum_condition_macro_f1"] = float(min(report[c]["macro_f1"] for c in CONDITIONS[1:]))
        write_condition("corrupted_pooled", pooled, matrix, report, out)
        print(f"corrupted_pooled: n={pooled['n']} macro_f1={pooled['macro_f1']:.4f}", flush=True)
    dump_json(out / "metrics.json", {
        "split": split, "model_sha256": digest_file(model_path), "config_sha256": digest_file(HERE / "config.json"),
        "manifest_sha256": digest_file(root / "manifests" / f"{split}.csv"), "conditions": report,
        "worst_examples": worst_examples, "torch_version": str(torch.__version__),
    })
    summary_plot(report, out)
    lines = [f"# GTSRB: {split}", "", "| Условие | Кадры | Accuracy | Macro-F1 | Balanced accuracy | Уверенные ошибки / все |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, m in report.items():
        lines.append(f"| {PLOT_LABELS[name]} | {m['n']} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | "
                     f"{m['balanced_accuracy']:.4f} | {m['confident_error_rate_all']:.4f} |")
    lines += ["", f"Порог уверенности: {tau:.2f}. Строка «Все искажения» рассчитана по сумме матриц "
              "пяти условий, без чистых изображений.",
              "См. матрицы ошибок, таблицы по классам и изображения наиболее уверенных ошибочных ответов."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=("val", "test"), default="val")
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--model", type=Path, help="Validation only, TorchScript B×3×64×64 -> B×43.")
    m.add_argument("--freeze", type=Path, help="Frozen directory from freeze.py.")
    p.add_argument("--registered-sha256", help="The freeze.json digest registered by the teacher before test.")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--clean-only", action="store_true", help="Validation only.")
    args = p.parse_args()
    if args.split == "test" and (not args.freeze or not args.registered_sha256 or args.clean_only):
        p.error("Official test requires a registered --freeze and all fixed conditions.")
    torch.set_num_threads(args.threads)
    path = verify(args.freeze, args.root, args.registered_sha256) if args.freeze else args.model
    run(args.root, path, args.split, args.out, args.batch_size, args.device, args.clean_only)


if __name__ == "__main__":
    main()
