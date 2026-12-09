"""Get original GTSRB bytes and produce deterministic student/teacher manifests."""
import argparse
import csv
import re
import shutil
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from protocol import ARCHIVE_BASE, ARCHIVES, CONFIG, N_CLASSES, checked_manifest, checked_path, digest_file, dump_json, split_tracks, write_rows


def acquire(root, splits, archive_dir):
    from torchvision.datasets import GTSRB

    target = root / "gtsrb"
    if archive_dir is None:
        archive_dir = root / "downloads"
        archive_dir.mkdir(parents=True, exist_ok=True)
        fetch = True
    else:
        fetch = False
    target.mkdir(parents=True, exist_ok=True)
    names = list(ARCHIVES)
    required = (names[:1] if "train" in splits else []) + (names[1:] if "test" in splits else [])
    for name in required:
        path = archive_dir / name
        algo, checksum = ARCHIVES[name]
        if not path.exists() and fetch:
            pending = path.with_suffix(".part")
            print(f"Downloading {ARCHIVE_BASE}{name}", flush=True)
            try:
                with urllib.request.urlopen(ARCHIVE_BASE + name, timeout=120) as response, pending.open("wb") as file:
                    shutil.copyfileobj(response, file)
                if digest_file(pending, algo) != checksum:
                    raise ValueError(f"Downloaded archive failed {algo} check: {name}")
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)
        if digest_file(path, algo) != checksum:
            raise ValueError(f"Archive {algo} mismatch: {name}")
        marker = target / (name + ".extracted")
        if marker.is_file() and marker.read_text().strip() == checksum:
            continue
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                relative = member.filename
                if name == names[0]:
                    prefix = "GTSRB/Final_Training/Images/"
                    if not relative.startswith(prefix):
                        continue
                    relative = "GTSRB/Training/" + relative[len(prefix):]
                output = checked_path(target, relative)
                output.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, output.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        marker.write_text(checksum + "\n")
    for split in splits:
        actual = len(GTSRB(root, split=split, download=False))
        expected = CONFIG["dataset_counts"][f"official_{split}"]
        if actual != expected:
            raise ValueError(f"Unexpected torchvision {split} length: {actual}. Prepare in a fresh --root.")


def annotations(path, root, image_dir, training):
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file, delimiter=";", skipinitialspace=True):
            label = int(row["ClassId"])
            name = row["Filename"]
            if training:
                match = re.fullmatch(r"(\d{5})_\d{5}\.ppm", name)
                if match is None or image_dir.name != f"{label:05d}":
                    raise ValueError(f"Inconsistent train annotation {name} {label}")
                group = f"{label:05d}/{match.group(1)}"
                sample_id = f"train/{label:05d}/{name}"
            else:
                if not re.fullmatch(r"\d{5}\.ppm", name):
                    raise ValueError(f"Unexpected official test filename {name}")
                group = ""  # no published test track identity
                sample_id = f"test/{name}"
            image = image_dir / name
            if not image.is_file():
                raise FileNotFoundError(image)
            yield dict(sample_id=sample_id, path=image.relative_to(root).as_posix(),
                       label=label, group=group, x0=int(row["Roi.X1"]), y0=int(row["Roi.Y1"]),
                       x1=int(row["Roi.X2"]), y1=int(row["Roi.Y2"]))


def sanity(rows, name):
    if len(rows) != CONFIG["dataset_counts"][f"official_{name}"]:
        raise ValueError(f"Unexpected {name} count: {len(rows)}")
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError(f"Repeated IDs in {name}")
    if set(r["label"] for r in rows) != set(range(N_CLASSES)):
        raise ValueError(f"Class inventory mismatch in {name}")


def summarize(rows):
    return {
        "images": len(rows),
        "known_tracks": len({r["group"] for r in rows if r["group"]}),
        "class_images": dict(sorted(Counter(r["label"] for r in rows).items())),
    }


def prepare(root, phase, archive_dir):
    root = root.resolve()
    splits = ["train"] if phase == "dev" else ["test"]
    acquire(root, splits, archive_dir)
    target = root / "gtsrb" / "GTSRB"
    manifests = root / "manifests"
    manifests.mkdir(exist_ok=True)
    if phase == "dev":
        original = [
            row for path in sorted((target / "Training").glob("*/GT-*.csv"))
            for row in annotations(path, root, path.parent, True)
        ]
        sanity(original, "train")
        raw_train, raw_val = split_tracks(original)
        quarantine = set(CONFIG["quarantined_training_tracks"])
        excluded = [r for r in original if r["group"] in quarantine]
        if len(excluded) != CONFIG["quarantined_training_images"] or {r["group"] for r in excluded} != quarantine:
            raise ValueError("The original training release does not match the quarantine policy.")
        train = [r for r in raw_train if r["group"] not in quarantine]
        val = [r for r in raw_val if r["group"] not in quarantine]
        write_rows(manifests / "train.csv", train)
        write_rows(manifests / "val.csv", val)
        summary = {name: summarize(rows) for name, rows in (("train", train), ("val", val))}
    else:
        test = list(annotations(root / "gtsrb" / "GT-final_test.csv", root, target / "Final_Test" / "Images", False))
        sanity(test, "test")
        write_rows(manifests / "test.csv", test)
        summary = {"test": summarize(test)}
    for split in summary:
        summary[split]["manifest_sha256"] = digest_file(checked_manifest(root, split))
    dump_json(manifests / f"{phase}_summary.json", summary)
    for split, values in summary.items():
        print(f"{split}: {values['images']} images, {values['known_tracks']} known tracks")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--phase", choices=("dev", "test"), default="dev",
                        help="Use test only on the teacher's evaluation copy.")
    parser.add_argument("--archive-dir", type=Path,
                        help="Optional local copies of the official final GTSRB ZIP archives.")
    args = parser.parse_args()
    prepare(args.root, args.phase, args.archive_dir)


if __name__ == "__main__":
    main()
