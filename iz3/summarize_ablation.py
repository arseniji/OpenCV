"""Summarize and freeze the GTSRB candidate using only validation outputs."""

import argparse
import csv
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from freeze import freeze
from protocol import HERE, checked_manifest, digest_file, dump_json, read_rows
import json


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--freeze", required=True, type=Path)
    args = parser.parse_args()
    names = ("baseline", "variant_A", "variant_B", "variant_C")
    measurements = {name: load(args.runs / f"{name}_val/metrics.json") for name in names}
    expected_manifest = digest_file(checked_manifest(args.root, "val"))
    if any(run["split"] != "val" or run["manifest_sha256"] != expected_manifest
           for run in measurements.values()):
        raise ValueError("All comparisons must use the same validation manifest.")
    rows = []
    for name, run in measurements.items():
        conditions = run["conditions"]
        model_file = args.runs / name / ("baseline.pt" if name == "baseline" else "model.pt")
        if digest_file(model_file) != run["model_sha256"]:
            raise ValueError(f"Validation results do not describe the current checkpoint: {name}")
        rows.append({"model": name, "accuracy": conditions["clean"]["accuracy"],
                     "macro_f1": conditions["clean"]["macro_f1"],
                     "balanced_accuracy": conditions["clean"]["balanced_accuracy"],
                     **{f"f1_{kind}": score["macro_f1"] for kind, score in conditions.items() if kind != "clean"}})
    write_table(args.runs / "ablation.csv", rows)
    selected = max(rows[1:], key=lambda row: (row["macro_f1"], row["balanced_accuracy"],
                                             row["f1_corrupted_pooled"]))

    for part in ("train", "val"):
        dest = args.runs / "manifests" / f"{part}.csv"
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(checked_manifest(args.root, part), dest)
    tracking = defaultdict(set)
    for item in read_rows(checked_manifest(args.root, "train")):
        tracking[item["label"]].add(item["group"])
    with (args.runs / f"{selected['model']}_val/per_class_clean.csv").open(encoding="utf-8-sig", newline="") as file:
        classes = [{**row, "train_tracks": len(tracking[int(row["class_id"])])} for row in csv.DictReader(file)]
    write_table(args.runs / "class_balance_val.csv", classes)

    fields = ("macro_f1", "f1_blur", "f1_dark", "f1_overexposed", "f1_rotation", "f1_perspective", "f1_corrupted_pooled")
    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    for row in rows:
        ax.plot(range(len(fields)), [row[k] for k in fields], marker="o", label=row["model"])
    ax.set_xticks(range(len(fields)), ("Исходное", "Размытие", "Темнее", "Пересвет", "Поворот", "Перспектива", "Все искажения"))
    ax.set(ylabel="Macro-F1", ylim=(0, 1), title="Сравнение на фиксированной валидационной части GTSRB")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(args.runs / "ablation.png", dpi=160)
    plt.close(fig)

    summary = args.runs / "selection.json"
    dump_json(summary, {"rule": "maximum clean validation macro-F1, balanced accuracy, pooled corruption macro-F1",
                        "selected": selected, "validation_manifest_sha256": expected_manifest,
                        "training": load(args.runs / selected["model"] / "training.json")})
    with TemporaryDirectory(prefix="iz3-freeze-source-") as scratch:
        source = Path(scratch)
        for name in ("train_ablation.py", "summarize_ablation.py"):
            shutil.copyfile(HERE / name, source / name)
        freeze(args.runs / selected["model"] / "model.pt", args.root, args.freeze, source, summary)


if __name__ == "__main__":
    main()
