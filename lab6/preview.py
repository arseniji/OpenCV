"""Show real SVHN photos, annotated digit boxes and the classifier's crops."""
import argparse
import io
import tarfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

from common import read_part

plt.rcParams.update({"font.family": ["Times New Roman", "DejaVu Serif"], "font.size": 13})


def originals(raw, wanted, local=None):
    result = {}
    if local:
        for name in wanted:
            path = Path(local) / name
            if path.is_file():
                with Image.open(path) as im:
                    result[name] = im.convert("RGB")
    wanted = wanted - result.keys()
    for official in sorted({name.split("/")[0] for name in wanted}):
        with tarfile.open(Path(raw) / f"{official}.tar.gz", "r|gz") as tar:
            for m in tar:
                if m.name in wanted:
                    with Image.open(io.BytesIO(tar.extractfile(m).read())) as im:
                        result[m.name] = im.convert("RGB")
                if wanted <= result.keys():
                    break
    return result


def draw(out, rows, x, raw, local=None):
    images = originals(raw, {r["id"] for r in rows}, local)
    fig, axs = plt.subplots(len(rows), 2, figsize=(8, max(2.4, 2.35 * len(rows))),
                            layout="constrained", squeeze=False, width_ratios=[1.05, 1.6])
    for (left, right), row in zip(axs, rows, strict=True):
        im = images[row["id"]]
        left.imshow(im)
        left.set_title(f"SVHN · {row['id']}")
        left.axis("off")
        for b in row["boxes"]:
            left.add_patch(Rectangle(tuple(b[:2]), *b[2:], fill=False, edgecolor="#5fffc9", linewidth=1.4))
        left.set_ylim(im.height - .5, -.5)
        left.set_xlim(-.5, im.width - .5)
        first = row["first"]
        digits = row["text"]
        for k, val in enumerate(digits):
            axis = right.inset_axes([k / len(digits) + .012, .05, .96 / len(digits), .83])
            axis.imshow(x[first + k], interpolation="nearest")
            axis.set_title(val, fontsize=12, pad=3)
            axis.axis("off")
        right.set_title(f"Кропы для CNN · «{digits}»")
        right.axis("off")
    fig.savefig(out, dpi=175, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/svhn"))
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--part", choices=("train", "val", "test"), default="train")
    p.add_argument("--out", type=Path, default=Path("results/train_examples.png"))
    p.add_argument("--count", type=int, default=3)
    p.add_argument("--ids", nargs="+")
    a = p.parse_args()
    x, _, rows = read_part(a.data, a.part)
    if a.ids:
        lookup = {r["id"]: r for r in rows}
        subset = [lookup[n] for n in a.ids]
    else:
        if a.count < 1:
            raise ValueError("Нужно хотя бы одно изображение.")
        options = [r for r in rows if 2 <= len(r["text"]) <= 4]
        zero = next(r for r in options if "0" in r["text"])
        subset = [zero] + [r for r in options if r is not zero][:a.count - 1]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    draw(a.out, subset, x, a.raw, a.data / "preview")


if __name__ == "__main__":
    main()
