"""Shared image interface. A submitted model receives B×3×64×64 RGB in [0,1]."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset
from torchvision.transforms.functional import perspective

from protocol import CONFIG, checked_manifest, checked_path, key, read_rows

SIZE = CONFIG["image_size"]
CONDITIONS = ("clean", *CONFIG["corruptions"])
RGB_FILL = (128, 128, 128)


def view64(root, row):
    with Image.open(checked_path(root, row["path"])) as src:
        return src.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)


def corruption(img, condition, sample_id):
    if condition == "clean":
        return img
    p = CONFIG["corruptions"][condition]
    if condition == "blur":
        return img.filter(ImageFilter.GaussianBlur(p["radius"]))
    if condition in ("dark", "overexposed"):
        return ImageEnhance.Brightness(img).enhance(p["factor"])
    parity = int(key(f"{CONFIG['split_seed']}/{condition}/{sample_id}")[-1], 16) % 2
    if condition == "rotation":
        return img.rotate(p["degrees"] * (1 if parity else -1),
                          resample=Image.Resampling.BILINEAR, fillcolor=RGB_FILL)
    if condition == "perspective":
        end = SIZE - 1
        inset = round(end * p["relative_inset"])
        source = [[0, 0], [end, 0], [end, end], [0, end]]
        dest = [[inset, inset], [end, 0], [end, end], [inset, end - inset]] if parity else [
            [0, 0], [end - inset, inset], [end - inset, end - inset], [0, end]]
        return perspective(img, source, dest, fill=list(RGB_FILL))
    raise ValueError(condition)


def tensor(img):
    return torch.from_numpy(np.array(img, dtype=np.uint8)).permute(2, 0, 1)


class GTSRBView(Dataset):
    def __init__(self, root, split, condition="clean", cache=False):
        if split not in ("train", "val", "test") or condition not in CONDITIONS:
            raise ValueError((split, condition))
        self.root = Path(root)
        self.rows = read_rows(checked_manifest(self.root, split))
        self.condition = condition
        self.images = None
        if cache:
            self.images = torch.empty((len(self.rows), 3, SIZE, SIZE), dtype=torch.uint8)
            for i, row in enumerate(self.rows):
                self.images[i] = self.image(row)

    def image(self, row):
        return tensor(corruption(view64(self.root, row), self.condition, row["sample_id"]))

    def __getitem__(self, index):
        row = self.rows[index]
        img = self.images[index] if self.images is not None else self.image(row)
        return img, row["label"], row["sample_id"]

    def __len__(self):
        return len(self.rows)


def model_input(images, device="cpu"):
    return images.to(device=device, dtype=torch.float32, memory_format=torch.channels_last).div_(255.0)
