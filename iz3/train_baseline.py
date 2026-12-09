"""Train the reproducible starter CNN on training tracks; select on validation only."""
import argparse
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from data import GTSRBView, model_input
from metrics import summarize
from protocol import CONFIG, N_CLASSES, digest_file, dump_json


class Baseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classify = nn.Linear(64 * 4 * 4, N_CLASSES)

    def forward(self, x):
        return self.classify(self.features(x).flatten(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--no-cache", action="store_true", help="Read files on demand instead of allocating about 480 MB.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    options = CONFIG["baseline"]
    torch.set_num_threads(args.threads)
    torch.manual_seed(options["seed"])
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    train = GTSRBView(args.root, "train", cache=not args.no_cache)
    val = GTSRBView(args.root, "val", cache=not args.no_cache)
    batch_size = options["batch_size"]
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(options["seed"]))
    val_loader = DataLoader(val, batch_size=batch_size)
    model = Baseline().to(device=args.device, memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=options["learning_rate"])
    loss_fn = nn.CrossEntropyLoss()
    records = []
    best = (-1, -1)
    output = args.out / "baseline.pt"
    for epoch in range(1, options["epochs"] + 1):
        start_epoch = time.perf_counter()
        model.train()
        loss_sum = 0.0
        for imgs, y, _ in train_loader:
            imgs = model_input(imgs, args.device)
            y = y.to(args.device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(imgs), y)
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach()) * len(y)
        model.eval()
        labels, preds, conf = [], [], []
        with torch.inference_mode():
            for imgs, y, _ in val_loader:
                c, p = model(model_input(imgs, args.device)).softmax(dim=1).max(dim=1)
                labels.extend(y.tolist())
                preds.extend(p.tolist())
                conf.extend(c.tolist())
        val_metrics, _ = summarize(labels, preds, conf, N_CLASSES, CONFIG["confidence_threshold"])
        record = {"epoch": epoch, "train_loss": loss_sum / len(train),
                  **{k: val_metrics[k] for k in ("accuracy", "macro_f1", "balanced_accuracy")}}
        records.append(record)
        rank = (record["macro_f1"], record["accuracy"])
        if rank > best:
            best = rank
            best_epoch = epoch
            torch.jit.script(model).save(str(output))
        print(f"epoch={epoch} loss={record['train_loss']:.4f} val_acc={record['accuracy']:.4f} "
              f"val_f1={record['macro_f1']:.4f} seconds={time.perf_counter() - start_epoch:.1f}", flush=True)
    dump_json(args.out / "training.json", {
        "model": "three_convolution_baseline", "best_epoch": best_epoch,
        "history": records, "parameters": sum(p.numel() for p in model.parameters()),
        "training_config": options, "torch_version": str(torch.__version__),
        "device": args.device, "threads": args.threads, "model_sha256": digest_file(output),
        "manifest_sha256": {split: digest_file(args.root / "manifests" / f"{split}.csv")
                            for split in ("train", "val")},
        "elapsed_seconds": time.perf_counter() - started,
    })


if __name__ == "__main__":
    main()
