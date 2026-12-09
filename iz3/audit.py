"""Check exact content and grouped splitting. Run full audit on teacher's machine."""
import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from protocol import CONFIG, N_CLASSES, checked_manifest, checked_path, digest_file, dump_json, read_rows, split_tracks


def fingerprints(root, rows):
    by_raw, by_pixels, by_view = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in rows:
        p = checked_path(root, row["path"])
        sid = row["sample_id"]
        by_raw[digest_file(p)].append(sid)
        with Image.open(p) as src:
            img = src.convert("RGB")
            h = hashlib.sha256(f"{img.width}x{img.height}/".encode() + img.tobytes()).hexdigest()
            by_pixels[h].append(sid)
            size = CONFIG["image_size"]
            h = hashlib.sha256(img.resize((size, size), Image.Resampling.BILINEAR).tobytes()).hexdigest()
            by_view[h].append(sid)
    return {"archive_file_sha256": by_raw, "decoded_rgb_sha256": by_pixels, "resized_rgb_sha256": by_view}


def audit(root, test=False):
    names = ["train", "val"] + (["test"] if test else [])
    manifests = {name: checked_manifest(root, name) for name in names}
    all_rows = {name: read_rows(path) for name, path in manifests.items()}
    original_train = all_rows["train"] + all_rows["val"]
    expected_train, expected_val = split_tracks(original_train)
    as_ids = lambda rows: {r["sample_id"] for r in rows}
    if len(original_train) != CONFIG["dataset_counts"]["official_train"] - CONFIG["quarantined_training_images"]:
        raise ValueError("Official training coverage mismatch.")
    quarantine = set(CONFIG["quarantined_training_tracks"])
    if quarantine & {r["group"] for r in original_train}:
        raise ValueError("A quarantined track remains in dev.")
    if test and len(all_rows["test"]) != CONFIG["dataset_counts"]["official_test"]:
        raise ValueError("Official test coverage mismatch.")
    if as_ids(expected_train) != as_ids(all_rows["train"]) or as_ids(expected_val) != as_ids(all_rows["val"]):
        raise ValueError("Manifests do not reproduce fixed track split.")
    summary, maps, groups, ids, paths = {}, {}, {}, {}, {}
    for name, rows in all_rows.items():
        ids[name] = as_ids(rows)
        paths[name] = {r["path"] for r in rows}
        groups[name] = {r["group"] for r in rows if r["group"]}
        if len(ids[name]) != len(rows) or len(paths[name]) != len(rows):
            raise ValueError(f"Repeated image ID or path in {name}.")
        if set(r["label"] for r in rows) != set(range(N_CLASSES)):
            raise ValueError(f"Missing class in {name}.")
        for r in rows:
            if name in ("train", "val"):
                filename = Path(r["path"]).name
                c = f'{r["label"]:05d}'
                expected_id = f"train/{c}/{filename}"
                expected_group = f"{c}/{filename.split('_')[0]}"
                expected_path = f"gtsrb/GTSRB/Training/{c}/{filename}"
                if (r["sample_id"], r["group"], r["path"]) != (expected_id, expected_group, expected_path):
                    raise ValueError(f"Inconsistent track metadata: {r['sample_id']}")
            elif (r["sample_id"], r["path"], r["group"]) != (
                f"test/{Path(r['path']).name}", f"gtsrb/GTSRB/Final_Test/Images/{Path(r['path']).name}", ""
            ):
                raise ValueError(f"Inconsistent test metadata: {r['sample_id']}")
        maps[name] = fingerprints(root, rows)
        summary[name] = {
            "images": len(rows), "known_tracks": len(groups[name]),
            "track_size_distribution": dict(sorted(Counter(Counter(r["group"] for r in rows).values()).items()))
            if name != "test" else None,
            "class_images": dict(sorted(Counter(r["label"] for r in rows).items())),
            "manifest_sha256": digest_file(manifests[name]),
            "within_split_duplicate_hash_groups": {k: sum(len(v) > 1 for v in index.values())
                                                   for k, index in maps[name].items()},
        }
        print(f"Audited {name}: {len(rows)} images", flush=True)
    overlaps = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = {
                "ids": len(ids[a] & ids[b]), "paths": len(paths[a] & paths[b]),
                "known_tracks": len(groups[a] & groups[b]) if "test" not in (a, b) else None,
            }
            for k in maps[a]:
                common = maps[a][k].keys() & maps[b][k].keys()
                overlap[k] = len(common)
                if common:
                    overlap[f"{k}_examples"] = [
                        [maps[a][k][h], maps[b][k][h]] for h in sorted(common)[:10]]
            overlaps[f"{a}/{b}"] = overlap
    ok = all(not v for overlap in overlaps.values() for v in overlap.values())
    return {
        "passed": ok, "official_test_included": test, "split_seed": CONFIG["split_seed"],
        "splits": summary, "overlaps": overlaps,
        "excluded_tracks": sorted(quarantine), "excluded_images": CONFIG["quarantined_training_images"],
        "scope": ("Exact copies only for image hashes. Official test track IDs are not available. "
                  "Train/val separation is by known physical track; inspect other possible similarities manually."),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-test", action="store_true", help="Teacher only.")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = audit(args.root, args.include_test)
    dump_json(args.out, result)
    print(f"Leakage checks passed: {result['passed']}", flush=True)
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
