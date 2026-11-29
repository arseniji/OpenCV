"""Check split boundaries, source groups, duplicate photos and pixel-identical crops."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

from common import NearIndex, PARTS, config, read_part, sha_file, sha_image, write_json


def collect(root, parts=PARTS):
    result = {}
    for part in parts:
        x, y, rows = read_part(root, part)
        if x.dtype.name != "uint8" or x.ndim != 4 or x.shape[1:] != (32, 32, 3):
            raise ValueError(f"Неверный формат изображений в {part}.")
        if y.shape != (len(x),):
            raise ValueError(f"Неверная длина меток в {part}.")
        ids, gs, source, tile, ordinal = set(), set(), set(), set(), set()
        expected = 0
        for r in rows:
            if r["id"] in ids:
                raise ValueError(f"Повтор идентификатора {r['id']}.")
            ids.add(r["id"])
            gs.add(r["group"])
            source.add(r["source_sha"])
            first, text = r["first"], r["text"]
            if not text or not text.isascii() or not text.isdigit() or first != expected:
                raise ValueError(f"Нарушена последовательность цифр для {r['id']}.")
            last = first + len(text)
            if "".join(map(str, y[first:last].tolist())) != text:
                raise ValueError(f"Метки не совпадают с разметкой {r['id']}.")
            actual = [sha_image(i) for i in x[first:last]]
            if actual != r["crop_sha"]:
                raise ValueError(f"Пиксели не совпадают с манифестом для {r['id']}.")
            tile.update(actual)
            if "ordinal" in r:
                official = "test" if part == "test" else "train"
                if r["official"] != official or not r["id"].startswith(official + "/"):
                    raise ValueError(f"Нарушено официальное разбиение SVHN: {r['id']}.")
                s = config()["svhn"]
                block, pos = divmod(r["ordinal"], s["block"])
                if r["group"] != f"{official}/block{block}":
                    raise ValueError(f"Неверная группа для {r['id']}.")
                if official == "train" and not s["guard"] <= pos < s["block"] - s["guard"]:
                    raise ValueError(f"Нарушена защитная полоса для {r['id']}.")
                ordinal.add(r["ordinal"])
            expected = last
        if len(x) != expected:
            raise ValueError(f"В части {part} есть неучтённые изображения.")
        result[part] = {"rows": rows, "ids": ids, "groups": gs, "source": source,
                        "tiles": tile, "ordinal": ordinal, "digits": len(x)}
    return result


def compare(a, b, dist, check_adjacent=False):
    checks = {key: len(a[key] & b[key]) for key in ("ids", "groups", "source", "tiles")}
    near = NearIndex()
    for r in a["rows"]:
        near.insert(r["near"], r["id"])
    examples = [(k, r["id"]) for r in b["rows"] for k in sorted(near.find(r["near"], dist))]
    checks["near"] = len(examples)
    checks["adjacent_ids"] = sum((i + delta) in b["ordinal"] for i in a["ordinal"] for delta in (-1, 1)) if check_adjacent else 0
    return {"counts": checks, "near_examples": examples[:12]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--against", type=Path,
                   help="Дополнительно сравнить train/val этого набора с внешним test.")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    dist = config()["svhn"]["hash_distance"]
    parts = collect(a.data)
    checks = {f"{p}:{q}": compare(parts[p], parts[q], dist, (p, q) == ("train", "val"))
              for p, q in combinations(PARTS, 2)}
    if a.against:
        target = collect(a.against, ("test",))
        for part in ("train", "val"):
            checks[f"{part}:external_test"] = compare(parts[part], target["test"], dist)
    ok = all(not any(item["counts"].values()) for item in checks.values())
    report = {
        "ok": ok, "manifest_sha256": sha_file(a.data / "manifest.json"),
        "comparison_manifest_sha256": sha_file(a.against / "manifest.json") if a.against else None,
        "hash_distance": dist,
        "counts": {p: {"photos": len(d["rows"]), "digits": d["digits"], "groups": len(d["groups"]),
                       "lengths": dict(sorted(Counter(len(r["text"]) for r in d["rows"]).items()))}
                   for p, d in parts.items()},
        "checks": checks,
        "scope": "Группы и хэши выявляют известные пересечения и часть похожих изображений; они не доказывают уникальность физического адреса или счётчика.",
    }
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(a.out, report)
    print({p: (d["photos"], d["digits"], d["groups"]) for p, d in report["counts"].items()})
    print({k: v["counts"] for k, v in checks.items()})
    if not ok:
        raise SystemExit("Аудит обнаружил пересечения или кандидаты в похожие копии. Проверьте отчёт до обучения.")


if __name__ == "__main__":
    main()
