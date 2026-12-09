"""Prepare a small RailSem19 subset from an authorized local release.

No unauthenticated mirror or account creation is used. The instructor supplies
verified source_groups.csv because rsXXXXX names are not source video IDs.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from common import CONFIG, HERE, save_json, sha_file


def rgb_hash(image):
    a = np.asarray(image.convert("RGB"))
    return hashlib.sha256(str(a.shape).encode() + a.tobytes()).hexdigest()


def phash(image):
    from scipy.fft import dctn
    a = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    a = dctn(a, norm="ortho")[:8, :8].ravel()[1:]
    return format(sum(int(v > np.median(a)) << i for i, v in enumerate(a)), "016x")


def locate(base, extension):
    paths = {}
    for f in sorted(base.rglob("*" + extension)):
        if f.stem.startswith("rs"):
            if f.stem in paths:
                raise ValueError(f"Ambiguous duplicate filename {f.stem}; choose one release")
            paths[f.stem] = f
    return paths


def resize_integer_mask(mask, size):
    """Preserve class indices even for palette-mode PNGs."""
    values = np.asarray(mask).astype(np.uint8)
    return Image.fromarray(values).resize(size, Image.Resampling.NEAREST)


def prepare(images_dir, labels_dir, groups_file, output, label_config=None):
    if output.exists():
        raise ValueError("Output already exists; use a new empty output directory")
    if label_config is None:
        candidates = [p / "rs19-config.json" for p in [labels_dir, *labels_dir.parents]]
        label_config = next((p for p in candidates if p.is_file()), None)
    if label_config is None:
        raise FileNotFoundError("Supply the official release rs19-config.json using --label-config")
    declared = json.loads(label_config.read_text(encoding="utf-8"))
    if [r["name"] for r in declared["labels"]] != CONFIG["labels"]:
        raise ValueError("The original label map differs from this protocol")
    images, labels = locate(images_dir, ".jpg"), locate(labels_dir, ".png")
    with groups_file.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    required = {"sample_id", "source_group", "provenance"}
    if not rows or not required <= rows[0].keys():
        raise ValueError("CSV needs sample_id,source_group,provenance")
    mapping, grouped = {}, {}
    for row in rows:
        sid = row["sample_id"]
        group = row["source_group"].strip()
        provenance = row["provenance"].strip()
        if sid in mapping or not group or not provenance:
            raise ValueError(f"Missing/duplicate source group record: {sid}")
        if group == sid:
            raise ValueError("A frame filename is not an acquisition/source group")
        if sid not in images or sid not in labels:
            raise FileNotFoundError(f"No paired original image/label for {sid}")
        mapping[sid] = row
        grouped.setdefault(group, []).append(sid)
    ranked = sorted(grouped, key=lambda g: hashlib.sha256(f"{CONFIG['seed']}:{g}".encode()).hexdigest())
    needed = sum(CONFIG["groups_per_split"].values())
    if len(ranked) < needed:
        raise ValueError(f"Need at least {needed} verified source groups, got {len(ranked)}")
    selected, offset = [], 0
    for split, count in CONFIG["groups_per_split"].items():
        for group in ranked[offset:offset + count]:
            sids = sorted(grouped[group], key=lambda s: hashlib.sha256(s.encode()).hexdigest())
            for sid in sids[:CONFIG["max_images_per_group"]]:
                selected.append((split, group, sid))
        offset += count
    manifest = {"protocol": CONFIG["protocol"], "config_sha256": sha_file(HERE / "config.json"),
                "source_groups_sha256": sha_file(groups_file), "original_label_config_sha256": sha_file(label_config), "official_source": "https://www.wilddash.cc/railsem19",
                "split_status": "fixed educational source-group split; no official benchmark split",
                "records": []}
    # Validate all data before creating the destination.
    for split, group, sid in selected:
        with Image.open(images[sid]) as image, Image.open(labels[sid]) as mask:
            if image.size != mask.size:
                raise ValueError(f"Image/mask dimensions differ: {sid}")
            if mask.mode not in ("L", "P", "I", "I;16"):
                raise ValueError(f"Mask must contain integer class IDs, not a color visualization: {sid}")
            y = np.asarray(mask)
            if y.ndim != 2 or not np.isin(y, [*range(19), 255]).all():
                raise ValueError(f"Unexpected mask labels for {sid}: {np.unique(y)}")
            manifest["records"].append({"sample_id": sid, "source_group": group, "split": split,
                "provenance": mapping[sid]["provenance"], "image": f"images/{sid}.png", "mask": f"masks/{sid}.png",
                "original_image_sha256": sha_file(images[sid]), "original_mask_sha256": sha_file(labels[sid]),
                "rgb_sha256": rgb_hash(image), "phash": phash(image), "original_size": list(image.size)})
    output.mkdir(parents=True)
    (output / "images").mkdir(); (output / "masks").mkdir()
    for row in manifest["records"]:
        sid = row["sample_id"]
        size = CONFIG["image_width"], CONFIG["image_height"]
        with Image.open(images[sid]) as im:
            im.convert("RGB").resize(size, Image.Resampling.BILINEAR).save(output / row["image"])
        with Image.open(labels[sid]) as m:
            resize_integer_mask(m, size).save(output / row["mask"])
        row["prepared_image_sha256"] = sha_file(output / row["image"])
        row["prepared_mask_sha256"] = sha_file(output / row["mask"])
    save_json(output / "manifest.json", manifest)
    print({s: sum(r["split"] == s for r in manifest["records"]) for s in CONFIG["groups_per_split"]})
    print("Next run audit.py. Do not train if the audit fails.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--source-groups", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--label-config", type=Path, help="Original rs19-config.json; searched above labels directory if omitted")
    a = p.parse_args()
    prepare(a.images, a.labels, a.source_groups, a.out, a.label_config)


if __name__ == "__main__":
    main()
