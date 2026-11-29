"""Adapt a locally authorized UFPR-AMR copy; never downloads it."""
import argparse
import re
from pathlib import Path

from PIL import Image

from common import config, img_hashes, save_prepared, sha_image, square_crop

ALIASES = {"train": {"train", "training", "treino"},
           "val": {"val", "valid", "validation", "validacao"},
           "test": {"test", "testing", "teste"}}


def annotation(text):
    fields = dict((k.strip().lower(), v.strip()) for line in text.splitlines()
                  if ":" in line for k, v in (line.split(":", 1),))
    reading = fields.get("reading", "")
    if not re.fullmatch(r"[0-9]{5}", reading):
        raise ValueError(f"Ожидается поле reading: из 5 цифр, получено {reading!r}.")
    boxes = []
    for i in range(1, 6):
        val = fields.get(f"digit {i}", "")
        numbers = [int(k) for k in re.findall(r"-?\d+", val)]
        if len(numbers) != 4 or min(numbers[2:]) <= 0:
            raise ValueError(f"Не найдена рамка x y w h в поле digit {i}: {val!r}.")
        boxes.append(numbers)
    if any(x[0] + x[2] / 2 >= y[0] + y[2] / 2 for x, y in zip(boxes, boxes[1:])):
        raise ValueError("Порядок digit 1–5 в разметке не совпадает с порядком слева направо.")
    return reading, boxes


def official_file_lists(root, manifest):
    """Optional CSV header path,split[,group] copied from official assignments."""
    import csv
    groups = {}
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            part, relative = row["split"].strip().lower(), row["path"]
            path = (root / relative).resolve()
            if part not in ALIASES or not path.is_relative_to(root) or path in groups:
                raise ValueError(f"Неверная строка официального списка: {row}.")
            groups[path] = (part, row.get("group", "").strip() or path.stem)
    return groups


def from_folders(root):
    groups = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        names = set(k.lower() for k in path.relative_to(root).parts[:-1])
        hits = [part for part, aliases in ALIASES.items() if aliases & names]
        if len(hits) == 1:
            groups[path] = (hits[0], path.stem)
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--official-csv", type=Path, help="Если имена папок нестандартны: официальный path,split[,group].")
    p.add_argument("--out", type=Path, default=Path("data/ufpr"))
    a = p.parse_args()
    c = config()
    root = a.root.resolve()
    groups = official_file_lists(root, a.official_csv) if a.official_csv else from_folders(root)
    rows, pics = {p: [] for p in ALIASES}, {p: [] for p in ALIASES}
    counts = {p: sum(k == p for k, _ in groups.values()) for p in ALIASES}
    if counts != c["ufpr"]:
        raise ValueError(f"Число фото по официальным частям {counts}, требуется {c['ufpr']}. "
                         "Проверьте корень или передайте --official-csv, не создавая новое разбиение.")
    ann_by_stem = {}
    ambiguous = set()
    for ann in root.rglob("*.txt"):
        if ann.stem in ann_by_stem:
            ambiguous.add(ann.stem)
        ann_by_stem[ann.stem] = ann
    for path, (part, group) in sorted(groups.items()):
        ann = path.with_suffix(".txt")
        if not ann.is_file() and path.stem not in ambiguous:
            ann = ann_by_stem.get(path.stem, ann)
        reading, boxes = annotation(ann.read_text(encoding="utf-8-sig"))
        with Image.open(path) as src:
            image = src.convert("RGB")
        rows[part].append({"id": path.relative_to(root).as_posix(), "group": f"ufpr/{group}",
                           "text": reading, "official": part, "boxes": boxes,
                           "source_sha": sha_image(image), "near": img_hashes(image)})
        pics[part].append([square_crop(image, b, c["side"], c["margin"]) for b in boxes])
    save_prepared(a.out, rows, pics, "ufpr-amr-official-v1",
                  {"hash_distance": c["svhn"]["hash_distance"], "counts": counts})
    print(counts)


if __name__ == "__main__":
    main()
