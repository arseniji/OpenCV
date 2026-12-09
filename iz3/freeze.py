"""Freeze a trusted TorchScript candidate, metadata and sources before official test."""
import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from protocol import HERE, checked_manifest, checked_path, digest_file, dump_json

CORE = ("config.json", "protocol.py", "data.py", "metrics.py", "evaluate.py", "audit.py",
        "prepare_data.py", "freeze.py", "train_baseline.py", "requirements.txt", "class_names.csv")


def copy_to(path, output, relative, hashes):
    dst = checked_path(output, relative)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dst)
    hashes[relative] = digest_file(dst)


def freeze(model, data_root, output, source_dir=None, notes=None):
    if output.exists():
        raise ValueError(f"Freeze destination already exists: {output}")
    if source_dir is not None and output.resolve().is_relative_to(source_dir.resolve()):
        raise ValueError("Store --out outside --source-dir.")
    if source_dir is not None:
        sources = sorted(p for p in source_dir.rglob("*") if p.is_file())
        if not sources:
            raise ValueError("Source directory must contain the source and training notes.")
        for p in sources:
            if p.is_symlink() or any(s.startswith(".") or s in {"__pycache__", "dataset", "data"}
                                    for s in p.relative_to(source_dir).parts):
                raise ValueError(f"Keep only submitted source and notes in --source-dir: {p}")
    else:
        sources = []
    if not model.is_file():
        raise FileNotFoundError(model)
    out = output.resolve()
    manifests = {split: digest_file(checked_manifest(data_root, split)) for split in ("train", "val")}
    core = [HERE / name for name in CORE]
    if any(not p.is_file() for p in core):
        raise ValueError("Incomplete project; place all distributed files in one directory.")
    out.mkdir(parents=True)
    hashes = {}
    copy_to(model, out, "model.pt", hashes)
    for p in core:
        copy_to(p, out, "protocol/" + p.name, hashes)
    for p in sources:
        copy_to(p, out, "source/" + p.relative_to(source_dir).as_posix(), hashes)
    if notes is not None:
        copy_to(notes, out, "notes" + notes.suffix, hashes)
    dump_json(out / "freeze.json", {
        "format": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "files_sha256": hashes, "dev_manifests_sha256": manifests,
    })
    print(f"Frozen {len(hashes)} files, model SHA-256: {hashes['model.pt']}")
    print(f"Register freeze.json SHA-256: {digest_file(out / 'freeze.json')}")
    return out


def verify(frozen, root, registered_sha256=None):
    manifest = frozen / "freeze.json"
    if registered_sha256 is not None and digest_file(manifest) != registered_sha256:
        raise ValueError("freeze.json differs from teacher-registered digest.")
    receipt = json.loads(manifest.read_text(encoding="utf-8"))
    hashes = receipt["files_sha256"]
    if receipt["format"] != 1 or not {"model.pt", *(f"protocol/{name}" for name in CORE)} <= hashes.keys():
        raise ValueError("Incomplete freeze receipt.")
    found = {p.relative_to(frozen).as_posix() for p in frozen.rglob("*") if p.is_file()}
    if found != set(hashes) | {"freeze.json"}:
        raise ValueError("Freeze folder contains missing or additional files.")
    for path, value in hashes.items():
        if digest_file(checked_path(frozen, path)) != value:
            raise ValueError(f"File changed after freeze: {path}")
        if path.startswith("protocol/") and digest_file(HERE / path.split("/", 1)[1]) != value:
            raise ValueError(f"Teacher evaluation protocol differs: {path}")
    for split in ("train", "val"):
        current = digest_file(checked_manifest(root, split))
        if current != receipt["dev_manifests_sha256"][split]:
            raise ValueError(f"Teacher manifest differs: {split}")
    return frozen / "model.pt"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source-dir", type=Path, help="Candidate's cleaned source, settings and training notes.")
    p.add_argument("--notes", type=Path, help="Optional training log or experiment manifest.")
    args = p.parse_args()
    freeze(args.model, args.root, args.out, args.source_dir, args.notes)


if __name__ == "__main__":
    main()
