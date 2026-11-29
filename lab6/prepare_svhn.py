"""Prepare a deterministic, source-grouped subset of official SVHN format 1."""
import argparse
import io
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from common import NearIndex, config, download, img_hashes, rank, save_prepared, sha_image, square_crop

BASE = "https://ufldl.stanford.edu/housenumbers/"


def load_metadata(tar, official):
    member = tar.getmember(f"{official}/digitStruct.mat")
    data = tar.extractfile(member).read()
    result = {}
    with h5py.File(io.BytesIO(data), "r") as f:
        ds = f["digitStruct"]
        for nref, bref in zip(ds["name"][:, 0], ds["bbox"][:, 0], strict=True):
            name = "".join(chr(int(i)) for i in f[nref][:].ravel())
            if not re.fullmatch(r"\d+\.png", name):
                raise ValueError(f"Неожиданное имя: {name}")
            b = f[bref]

            def col(key):
                seq = b[key][:].ravel()
                if h5py.check_dtype(ref=seq.dtype) is not None:
                    return [float(f[r][0, 0]) for r in seq]
                return [float(x) for x in seq]

            boxes = sorted(zip(*(col(k) for k in ("left", "top", "width", "height", "label")), strict=True),
                           key=lambda b: (b[0] + b[2] / 2, b[1]))
            result[name] = [(int(label) % 10, [x, y, w, h]) for x, y, w, h, label in boxes]
    return result


def choose_pool(meta, official, cfg):
    s = cfg["svhn"]
    seed, block, guard = cfg["seed"], s["block"], s["guard"]
    if official == "test":
        return {"test": sorted(meta, key=lambda name: rank(seed, f"test:{name}"))[:s["test"] * 2]}
    groups = defaultdict(list)
    for name in meta:
        n = int(Path(name).stem) - 1
        g, pos = divmod(n, block)
        if guard <= pos < block - guard:
            groups[g].append(name)
    order = sorted(groups, key=lambda k: rank(seed, f"train:block:{k}"))
    # Reserve whole blocks for validation. Two-sided guard removes adjacent IDs
    # at any boundary. Official test is an independent namespace.
    valgroups = []
    reserve = 0
    for g in order:
        valgroups.append(g)
        reserve += len(groups[g])
        if reserve >= s["val"] * 2:
            break
    valset = set(valgroups)
    folds = {"val": valgroups, "train": [g for g in order if g not in valset]}
    return {
        part: sorted((name for g in gs for name in groups[g]),
                     key=lambda name: rank(seed, f"{part}:{name}"))[:s[part] * 2]
        for part, gs in folds.items()
    }


def load_pool(path, official, cfg):
    with tarfile.open(path, "r:gz") as t:
        meta = load_metadata(t, official)
        pools = choose_pool(meta, official, cfg)
    wanted = {name for names in pools.values() for name in names}
    pool = {}
    s = cfg["svhn"]
    with tarfile.open(path, "r|gz") as t:
        for m in t:
            base = m.name.rsplit("/", 1)[-1]
            if not m.isfile() or base not in wanted or m.name != f"{official}/{base}":
                continue
            raw = t.extractfile(m).read()
            with Image.open(io.BytesIO(raw)) as image0:
                image = image0.convert("RGB")
            boxes = meta[base]
            crops = [square_crop(image, b, cfg["side"], cfg["margin"]) for _, b in boxes]
            gid = int(Path(base).stem) - 1
            row = {"id": f"{official}/{base}", "official": official,
                   "group": f"{official}/block{gid // s['block']}",
                   "ordinal": gid, "source_sha": sha_image(image),
                   "near": img_hashes(image), "boxes": [b for _, b in boxes],
                   "text": "".join(str(y) for y, _ in boxes)}
            pool[base] = row, crops
    return {part: [pool[name] for name in names] for part, names in pools.items()}


def decontaminate(pools, targets, distance):
    """Preserve official test first; reject whole conflicting source photographs."""
    accepted_rows, accepted_crops = {}, {}
    hashes, crop_hashes = set(), set()
    index = NearIndex()
    rejected = Counter()
    for part in ("test", "val", "train"):
        rows, crops, live = [], [], []
        for row, tiles in pools[part]:
            keys = {sha_image(tile) for tile in tiles}
            if row["source_sha"] in hashes or keys & crop_hashes:
                rejected[f"{part}:exact"] += 1
                continue
            if index.find(row["near"], distance):
                rejected[f"{part}:near"] += 1
                continue
            live.append((row, keys))
            rows.append(row)
            crops.append(tiles)
            if len(rows) == targets[part]:
                break
        if len(rows) != targets[part]:
            raise RuntimeError(f"Не хватило групп для {part}: {len(rows)} из {targets[part]}.")
        for row, keys in live:
            hashes.add(row["source_sha"])
            crop_hashes.update(keys)
            index.insert(row["near"], row["id"])
        accepted_rows[part], accepted_crops[part] = rows, crops
    return accepted_rows, accepted_crops, rejected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("data/svhn"))
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    c = config()
    s = c["svhn"]
    pools = {}
    for part in ("test", "train"):
        name = part + ".tar.gz"
        path = download(BASE + name, args.raw / name, s[part + "_sha256"], args.download)
        print(f"Подготовка {name}", flush=True)
        pools.update(load_pool(path, part, c))
    rows, crops, rejected = decontaminate(pools, s, s["hash_distance"])
    metadata = {"seed": c["seed"], "block": s["block"], "guard": s["guard"],
                "hash_distance": s["hash_distance"], "rejected_candidates": dict(rejected),
                "archive_sha256": {p: s[p + "_sha256"] for p in ("train", "test")}}
    save_prepared(args.out, rows, crops, c["protocol"], metadata)
    print({part: (len(rs), sum(len(row["text"]) for row in rs)) for part, rs in rows.items()})
    print("Отброшенные кандидаты:", dict(rejected))


if __name__ == "__main__":
    main()
