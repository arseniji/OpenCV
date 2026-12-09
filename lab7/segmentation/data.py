from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from common import read_manifest, safe_path


class RailDataset(Dataset):
    def __init__(self, root, split):
        self.root = Path(root)
        self.rows = [r for r in read_manifest(root)["records"] if r["split"] == split]
        if not self.rows:
            raise ValueError(f"Empty {split} split")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        with Image.open(safe_path(self.root, r["image"])) as im:
            a = np.asarray(im.convert("RGB")).copy()
        with Image.open(safe_path(self.root, r["mask"])) as mask:
            y = np.asarray(mask).astype(np.int64)
        x = torch.from_numpy(a).permute(2, 0, 1).float() / 255.0
        return x, torch.from_numpy(y), r["sample_id"]
