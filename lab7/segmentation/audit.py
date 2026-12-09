"""Audit original provenance groups and prepared RailSem19 pixels before training."""
import argparse
import itertools
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from common import CONFIG, read_manifest, safe_path, save_json, sha_file


def audit(root):
    m = read_manifest(root)
    rows = m["records"]
    problems, near = [], []
    ids = [r["sample_id"] for r in rows]
    if len(ids) != len(set(ids)):
        problems.append("Repeated sample IDs")
    groups = {s: {r["source_group"] for r in rows if r["split"] == s} for s in CONFIG["groups_per_split"]}
    for split, expected in CONFIG["groups_per_split"].items():
        if len(groups[split]) != expected:
            problems.append(f"Wrong source-group count in {split}: {len(groups[split])}, expected {expected}")
    per_group = Counter(r["source_group"] for r in rows)
    if any(n > CONFIG["max_images_per_group"] for n in per_group.values()):
        problems.append("Too many images in at least one source group")
    for a, b in itertools.combinations(groups, 2):
        overlap = groups[a] & groups[b]
        if overlap:
            problems.append(f"Source group overlap {a}/{b}: {sorted(overlap)}")
    class_counts = {s: np.zeros(19, dtype=np.int64) for s in groups}
    for r in rows:
        if r["split"] not in groups:
            problems.append(f"Unknown split for {r['sample_id']}"); continue
        for key in ("image", "mask"):
            p = safe_path(root, r[key])
            if sha_file(p) != r[f"prepared_{key}_sha256"]:
                problems.append(f"Changed {key}: {r['sample_id']}")
        with Image.open(safe_path(root, r["image"])) as im, Image.open(safe_path(root, r["mask"])) as f:
            if im.size != f.size or im.size != (CONFIG["image_width"], CONFIG["image_height"]):
                problems.append(f"Wrong prepared image/mask dimensions: {r['sample_id']}")
            if f.mode not in ("L", "P", "I", "I;16"):
                problems.append(f"Non-integer mask mode: {r['sample_id']}")
            y = np.asarray(f)
            if y.ndim != 2:
                problems.append(f"Non-2D mask: {r['sample_id']}"); continue
            if not np.isin(y, [*range(19), 255]).all():
                problems.append(f"Invalid integer mask: {r['sample_id']}")
            class_counts[r["split"]] += np.bincount(y[y < 19], minlength=19)
    duplicate_fields = ["original_image_sha256", "rgb_sha256", "prepared_image_sha256"]
    exact = []
    for a, b in itertools.combinations(rows, 2):
        if a["split"] == b["split"]:
            continue
        matched = [f for f in duplicate_fields if a[f] == b[f]]
        if matched:
            exact.append({"a": a["sample_id"], "b": b["sample_id"], "hash_types": matched})
        distance = (int(a["phash"], 16) ^ int(b["phash"], 16)).bit_count()
        if distance <= CONFIG["near_duplicate_phash_distance"]:
            near.append({"a": a["sample_id"], "b": b["sample_id"], "distance": distance})
    if exact:
        problems.append("Cross-split exact duplicate images")
    if near:
        problems.append("Cross-split near-duplicate candidates need provenance review and regrouping")
    return {"ok": not problems, "dataset": "RailSem19", "protocol": CONFIG["protocol"],
            "manifest_sha256": sha_file(Path(root) / "manifest.json"),
            "counts": dict(Counter(r["split"] for r in rows)),
            "source_group_counts": {s: len(v) for s, v in groups.items()},
            "pixel_counts": {s: v.tolist() for s, v in class_counts.items()},
            "exact_duplicates": exact, "near_duplicates": near, "problems": problems,
            "limits": "Source-group correctness relies on instructor-verified provenance. Hashes do not prove absence of every related scene."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = audit(a.data)
    save_json(a.out, result)
    print(result["ok"], result["counts"], result["problems"])
    if not result["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
