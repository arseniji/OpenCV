"""Data conventions shared by the LR6 reproducible experiments."""

import hashlib
import json
import math
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn

PARTS = ("train", "val", "test")


def config(path=None):
    return json.loads(Path(path or Path(__file__).with_name("config.json")).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(url, path, digest, enabled):
    path = Path(path)
    if not path.is_file():
        if not enabled:
            raise FileNotFoundError(f"Нет {path}. Запустите с --download или положите официальный файл в этот каталог.")
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".part")
        print(f"Загрузка {url}", flush=True)
        with urllib.request.urlopen(url, timeout=120) as src, temp.open("wb") as dst:
            while block := src.read(1024 * 1024):
                dst.write(block)
        if sha_file(temp) != digest:
            temp.unlink()
            raise ValueError(f"SHA256 загруженного файла {path.name} не совпадает.")
        temp.replace(path)
    if sha_file(path) != digest:
        raise ValueError(f"SHA256 локального файла {path.name} не совпадает.")
    return path


def rank(seed, key):
    return hashlib.sha256(f"{seed}:{key}".encode()).digest()


def sha_image(image):
    arr = np.asarray(image)
    return hashlib.sha256(str(arr.shape).encode() + arr.tobytes()).hexdigest()


def img_hashes(image):
    gray = image.convert("L")
    a = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
    dh = int.from_bytes(np.packbits(a[:, 1:] > a[:, :-1]).tobytes(), "big")
    b = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    f = dctn(b, norm="ortho")[:8, :8].ravel()
    # Exclude the DC coefficient when choosing the median.
    q = f > np.median(f[1:])
    q[0] = False
    ph = int.from_bytes(np.packbits(q).tobytes(), "big")
    return [f"{dh:016x}", f"{ph:016x}"]


class NearIndex:
    """Pigeonhole index: <=3 differing bits implies one equal 16-bit chunk."""

    def __init__(self):
        self.chunks = defaultdict(list)

    def insert(self, hashes, item):
        for kind, h in enumerate(hashes):
            n = int(h, 16)
            for k in range(4):
                self.chunks[kind, k, n >> (16 * k) & 0xffff].append((n, item))

    def find(self, hashes, distance=3):
        if not 0 <= distance <= 3:
            raise ValueError("Этот индекс поддерживает расстояние от 0 до 3.")
        found = set()
        for kind, h in enumerate(hashes):
            n = int(h, 16)
            for k in range(4):
                for old, item in self.chunks.get((kind, k, n >> (16 * k) & 0xffff), ()):
                    if (n ^ old).bit_count() <= distance:
                        found.add(item)
        return found


def square_crop(image, box, side=32, margin=0.15):
    x, y, w, h = box
    if min(w, h) <= 0:
        raise ValueError("Рамка должна иметь ненулевую ширину и высоту.")
    radius = max(w, h) * (0.5 + margin)
    cx, cy = x + w / 2, y + h / 2
    left, top = math.floor(cx - radius), math.floor(cy - radius)
    size = max(1, math.ceil(2 * radius))
    right, bottom = left + size, top + size
    ix0, iy0 = max(0, left), max(0, top)
    ix1, iy1 = min(image.width, right), min(image.height, bottom)
    if ix0 >= ix1 or iy0 >= iy1:
        raise ValueError("Рамка находится вне изображения.")
    a = np.asarray(image.crop((ix0, iy0, ix1, iy1)).convert("RGB"))
    # Repeat edge pixels where the square extends beyond the image.
    a = np.pad(a, ((iy0-top, bottom-iy1), (ix0-left, right-ix1), (0, 0)), mode="edge")
    return np.asarray(Image.fromarray(a).resize((side, side), Image.Resampling.BILINEAR))


def save_prepared(out, rows, pics, protocol, metadata=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = {"protocol": protocol, "metadata": metadata or {}, "parts": {}}
    for part in PARTS:
        if part not in rows:
            continue
        images, labels = [], []
        data["parts"][part] = rows[part]
        for row, crops in zip(rows[part], pics[part], strict=True):
            row["first"] = len(images)
            row["crop_sha"] = [sha_image(im) for im in crops]
            images.extend(crops)
            labels.extend(map(int, row["text"]))
        if not images:
            raise ValueError(f"Пустая часть {part}.")
        np.savez_compressed(out / f"{part}.npz", x=np.stack(images), y=np.array(labels, dtype=np.uint8))
    write_json(out / "manifest.json", data)


def read_part(root, part):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if part not in manifest["parts"]:
        raise ValueError(f"Часть {part!r} не подготовлена в {root}.")
    with np.load(root / f"{part}.npz", allow_pickle=False) as f:
        x, y = f["x"], f["y"]
    return x, y, manifest["parts"][part]
