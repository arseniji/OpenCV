"""Data identity, fixed split, and public configuration for IZ3."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
N_CLASSES = CONFIG["class_count"]
FIELDS = ("sample_id", "path", "label", "group", "x0", "y0", "x1", "y1")
ARCHIVE_BASE = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/"
ARCHIVES = {
    "GTSRB_Final_Training_Images.zip": ("sha256", "d32ac4b5fa9a1cbd1994768413902e8193599d9434cf0a8eb9cfd00a6d3a290c"),
    "GTSRB_Final_Test_Images.zip": ("md5", "c7e4e6327067d32654124b0fe9e82185"),
    "GTSRB_Final_Test_GT.zip": ("md5", "fe31e9c9270bbcd7b84b7f21a9d9d9e5"),
}


def digest_file(path, algo="sha256"):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, algo).hexdigest()


def key(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def dump_json(path, obj):
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_rows(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["sample_id"]))


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for name in ("label", "x0", "y0", "x1", "y1"):
            row[name] = int(row[name])
    return rows


def split_tracks(rows, seed=CONFIG["split_seed"], fraction=CONFIG["val_track_fraction"]):
    by_class = defaultdict(set)
    for row in rows:
        by_class[row["label"]].add(row["group"])
    val_groups = set()
    for tracks in by_class.values():
        if len(tracks) < 2:
            raise ValueError("Two distinct tracks per class are required.")
        order = sorted(tracks, key=lambda name: (key(f"{seed}/{name}"), name))
        n_val = min(len(order) - 1, max(1, math.floor(len(order) * fraction + 0.5)))
        val_groups.update(order[:n_val])
    train = [row for row in rows if row["group"] not in val_groups]
    val = [row for row in rows if row["group"] in val_groups]
    return train, val


def checked_path(root, relative):
    root = Path(root).resolve()
    p = (root / relative).resolve()
    if not p.is_relative_to(root):
        raise ValueError(f"Path outside dataset root: {relative}")
    return p


def checked_manifest(root, split):
    path = Path(root) / "manifests" / f"{split}.csv"
    if digest_file(path) != CONFIG["manifest_sha256"][split]:
        raise ValueError(f"Manifest {split} differs from the fixed release.")
    return path
