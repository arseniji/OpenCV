"""Short MNIST sanity run with the same tensor shape as SVHN."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from common import config, download, rank, save_prepared, sha_image

MNIST = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("data/mnist"))
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    c = config()
    spec = c["mnist"]
    raw = download(MNIST, a.raw / "mnist.npz", spec["sha256"], a.download)
    rows, pics = {}, {}
    previous_indices = set()
    previous_hashes = set()
    with np.load(raw, allow_pickle=False) as f:
        for part in ("test", "val", "train"):
            original = "test" if part == "test" else "train"
            x, y = f["x_" + original], f["y_" + original]
            candidates = sorted(range(len(y)), key=lambda i: rank(c["seed"], f"mnist:{part}:{i}"))
            rows[part], pics[part] = [], []
            this_indices, this_hashes = set(), set()
            for i in candidates:
                key = f"mnist/{original}/{i}"
                im = np.asarray(Image.fromarray(x[i]).resize((c["side"], c["side"]), Image.Resampling.BILINEAR).convert("RGB"))
                src, tile = sha_image(x[i]), sha_image(im)
                if key in previous_indices or {src, tile} & previous_hashes:
                    continue
                rows[part].append({"id": key, "group": key, "source_sha": src,
                                   "near": [], "text": str(y[i]), "official": original})
                pics[part].append([im])
                this_indices.add(key)
                this_hashes.update((src, tile))
                if len(rows[part]) == spec[part]:
                    break
            if len(rows[part]) != spec[part]:
                raise RuntimeError(f"Не хватило примеров MNIST для {part}.")
            previous_indices.update(this_indices)
            previous_hashes.update(this_hashes)
    save_prepared(a.out, rows, pics, "mnist-smoke-v1",
                  {"seed": c["seed"], "archive_sha256": spec["sha256"]})
    print({p: len(rs) for p, rs in rows.items()})


if __name__ == "__main__":
    main()
