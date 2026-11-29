"""Render training and validation curves from a fixed experiment log."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results/learning_curve.png"))
    a = p.parse_args()
    rows = json.loads((a.run / "history.json").read_text(encoding="utf-8"))
    best = json.loads((a.run / "run.json").read_text(encoding="utf-8"))["best_epoch"]
    plt.rcParams.update({"font.family": ["Times New Roman", "DejaVu Serif"], "font.size": 13})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
    for ax, metric, label in zip(axes, ["loss", "digit_accuracy"], ["Кросс-энтропия", "Точность по цифрам"], strict=True):
        for part, word, color in [("train", "Обучение", "#007a79"), ("val", "Проверка", "#a84922")]:
            ax.plot([r["epoch"] for r in rows], [r[f"{part}_{metric}"] for r in rows], color=color,
                    marker="o", markersize=4, label=word)
        ax.axvline(best, color="#555b66", linestyle=":", linewidth=1.2, label=f"Выбор: эпоха {best}")
        ax.set(xlabel="Эпоха", ylabel=label)
        ax.grid(alpha=.22)
        ax.legend(fontsize=9)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=190, facecolor="white")


if __name__ == "__main__":
    main()
