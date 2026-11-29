"""Train on train and select weights only by validation digit accuracy."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from common import config, read_part, sha_file, write_json
from model import batches, initialize, model_for, predict


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--architecture", choices=["cnn", "mlp"], default="cnn")
    p.add_argument("--epochs", type=int)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--init", type=Path, help="Необязательно: веса исходной модели для дообучения.")
    a = p.parse_args()
    c = config()
    t = c["training"]
    manifest = a.data / "manifest.json"
    protocol = json.loads(manifest.read_text(encoding="utf-8"))["protocol"]
    epochs = a.epochs if a.epochs is not None else t["epochs_mnist" if protocol.startswith("mnist") else "epochs_svhn"]
    if epochs < 1 or a.threads < 1:
        raise ValueError("Нужно не меньше одной эпохи и одного потока.")
    initialize(c["seed"], a.threads)
    x, y, _ = read_part(a.data, "train")
    xv, yv, _ = read_part(a.data, "val")
    loader = batches(x, y, t["batch"], True, c["seed"])
    valid = batches(xv, yv, t["batch"])
    net = model_for(a.architecture)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True))
    opt = torch.optim.Adam(net.parameters(), lr=t["learning_rate"])
    loss_function = nn.CrossEntropyLoss()
    a.out.mkdir(parents=True, exist_ok=True)
    history, best = [], -1.0
    meta = {"architecture": a.architecture, "source_protocol": protocol, "source_manifest_sha256": sha_file(manifest),
            "init_sha256": sha_file(a.init) if a.init else None, "selection": "maximum validation digit accuracy; ties: earlier epoch",
            "seed": c["seed"], "threads": a.threads, "torch": torch.__version__,
            "batch": t["batch"], "learning_rate": t["learning_rate"], "train_digits": len(y), "val_digits": len(yv),
            "parameters": sum(v.numel() for v in net.parameters())}
    for epoch in range(1, epochs + 1):
        net.train()
        loss_sum, correct = 0.0, 0
        for xx, yy in loader:
            opt.zero_grad(set_to_none=True)
            logits = net(xx.float() / 255)
            loss = loss_function(logits, yy)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(yy)
            correct += int((logits.argmax(1) == yy).sum())
        probs = predict(net, valid)
        score = float(np.mean(probs.argmax(1) == yv))
        vloss = float(-np.log(probs[np.arange(len(yv)), yv].clip(1e-12)).mean())
        row = {"epoch": epoch, "train_loss": loss_sum / len(y), "train_digit_accuracy": correct / len(y),
               "val_loss": vloss, "val_digit_accuracy": score}
        history.append(row)
        print(row, flush=True)
        if score > best:
            best = score
            meta["best_epoch"] = epoch
            meta["best_validation_digit_accuracy"] = best
            torch.save(net.state_dict(), a.out / "weights.pt")
    meta["weights_sha256"] = sha_file(a.out / "weights.pt")
    write_json(a.out / "run.json", meta)
    write_json(a.out / "history.json", history)


if __name__ == "__main__":
    main()
