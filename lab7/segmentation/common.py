"""Shared, deterministic RailSem19 classroom protocol."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
LABELS = CONFIG["labels"]


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_manifest(root):
    root = Path(root)
    data = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if data["protocol"] != CONFIG["protocol"]:
        raise ValueError("Unknown RailSem19 split protocol")
    if data["config_sha256"] != sha_file(HERE / "config.json"):
        raise ValueError("The fixed configuration differs from the prepared dataset")
    return data


def safe_path(root, relative):
    root = Path(root).resolve()
    result = (root / relative).resolve()
    if not result.is_relative_to(root):
        raise ValueError("Path outside dataset root")
    return result
