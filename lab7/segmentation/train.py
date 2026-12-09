"""Compare one fixed random initialization against the trained U-Net.

Only train and validation are loaded. No pretrained or source-dataset model is
implied. If an instructor supplies a pretrained model, its provenance must be
recorded separately and its absence of RailSem19 test exposure checked.
"""
import argparse
import hashlib
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from audit import audit
from common import CONFIG, HERE, save_json, sha_file
from data import RailDataset
from metrics import confusion, summarize
from model import TinyUNet


def run(data, out, epochs, threads):
    if out.exists():
        raise ValueError("Run output already exists")
    checked = audit(data)
    if not checked["ok"]:
        raise ValueError(checked["problems"])
    torch.set_num_threads(threads)
    random.seed(CONFIG["seed"]); np.random.seed(CONFIG["seed"]); torch.manual_seed(CONFIG["seed"])
    torch.use_deterministic_algorithms(True)
    train, val = RailDataset(data, "train"), RailDataset(data, "val")
    generator = torch.Generator().manual_seed(CONFIG["seed"])
    tl = DataLoader(train, batch_size=CONFIG["batch_size"], shuffle=True, generator=generator)
    vl = DataLoader(val, batch_size=CONFIG["batch_size"])
    model = TinyUNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    loss_fn = nn.CrossEntropyLoss(ignore_index=CONFIG["ignore_index"])
    out.mkdir(parents=True)
    torch.save(model.state_dict(), out / "initial.pt")
    best = -1.0; history = []
    for epoch in range(1, epochs + 1):
        model.train(); loss_sum = batches = 0
        for x, y, _ in tl:
            if not (y != 255).any():
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward(); optimizer.step()
            loss_sum += float(loss.detach()); batches += 1
        matrix = np.zeros((19, 19), np.int64)
        model.eval()
        with torch.inference_mode():
            for x, y, _ in vl:
                pred = model(x).argmax(1).numpy()
                matrix += confusion(y.numpy(), pred)
        metrics = summarize(matrix)
        if metrics["mean_iou"] is None:
            raise ValueError("Validation has no labeled pixels")
        if metrics["mean_iou"] > best:
            best = metrics["mean_iou"]; best_epoch = epoch
            torch.save(model.state_dict(), out / "best.pt")
        history.append({"epoch": epoch, "train_loss": loss_sum / max(batches, 1), **metrics})
        save_json(out / "history.json", history)
        print(epoch, f"loss={history[-1]['train_loss']:.4f}", f"val mIoU={best:.4f}", flush=True)
    # This receipt is registered before the instructor runs test evaluation.
    save_json(out / "freeze.json", {"model": "TinyUNet(width=8), random initialization; no pretrained weights",
        "best_epoch": best_epoch, "selection_metric": "validation mean_iou",
        "manifest_sha256": sha_file(data / "manifest.json"), "config_sha256": sha_file(HERE / "config.json"),
        "files_sha256": {f: sha_file(out / f) for f in ("initial.pt", "best.pt", "history.json")},
        "source_files_sha256": {p.name: sha_file(p) for p in sorted(HERE.glob("*.py"))},
        "torch_version": str(torch.__version__), "epochs": epochs, "threads": threads,
        "parameter_count": sum(p.numel() for p in model.parameters())})
    print("Register freeze.json SHA-256 before the test:", sha_file(out / "freeze.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    if not 1 <= a.epochs <= CONFIG["epochs"]:
        raise ValueError("Use 1..8 epochs for this classroom protocol")
    run(a.data, a.out, a.epochs, a.threads)


if __name__ == "__main__":
    main()
