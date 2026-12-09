"""Train the compact GTSRB candidate with one of three fixed dev protocols."""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from data import GTSRBView, model_input
from metrics import summarize
from protocol import CONFIG, N_CLASSES, checked_manifest, digest_file, dump_json


class CompactSignCNN(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", mean.reshape(1, 3, 1, 1))
        self.register_buffer("std", std.reshape(1, 3, 1, 1))
        self.features = nn.Sequential(
            nn.Conv2d(3, 20, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(20), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(20, 40, 3, padding=1, bias=False),
            nn.BatchNorm2d(40), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(40, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(nn.Linear(64 * 4 * 4, 96), nn.ReLU(),
                                  nn.Dropout(0.10), nn.Linear(96, N_CLASSES))

    def forward(self, images):
        return self.head(self.features((images - self.mean) / self.std).flatten(1))


def train_statistics(images):
    total = torch.zeros(3, dtype=torch.float64)
    square = torch.zeros_like(total)
    for chunk in images.split(256):
        values = chunk.to(torch.float64).div_(255)
        total += values.sum(dim=(0, 2, 3))
        square += values.square_().sum(dim=(0, 2, 3))
    count = images.shape[0] * images.shape[2] * images.shape[3]
    mean = total / count
    std = (square / count - mean.square()).clamp_min(1e-8).sqrt()
    return mean.float(), std.float()


def augment(images, generator):
    factors = torch.rand((len(images), 6), generator=generator).to(images.device)
    angle = (factors[:, 0] - 0.5) * (24 * torch.pi / 180)
    scale = 0.90 + 0.20 * factors[:, 1]
    cos, sin = angle.cos() * scale, angle.sin() * scale
    dx, dy = ((factors[:, 2:4] - 0.5) * 0.16).unbind(dim=1)
    transform = torch.stack((cos, -sin, dx, sin, cos, dy), dim=1).reshape(-1, 2, 3)
    grid = F.affine_grid(transform, images.shape, align_corners=False)
    warped = F.grid_sample(images - 0.5, grid, align_corners=False) + 0.5
    brightness = (0.65 + 0.85 * factors[:, 4]).reshape(-1, 1, 1, 1)
    blur = (factors[:, 5] < 0.20).reshape(-1, 1, 1, 1)
    smoothed = F.avg_pool2d(F.pad(warped, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    return (torch.where(blur, smoothed, warped) * brightness).clamp_(0, 1).contiguous(
        memory_format=torch.channels_last)


def score(model, loader, device):
    labels, predictions, confidences = [], [], []
    model.eval()
    with torch.inference_mode():
        for images, y, _ in loader:
            conf, pred = model(model_input(images, device)).softmax(dim=1).max(dim=1)
            labels.extend(y.tolist())
            predictions.extend(pred.tolist())
            confidences.extend(conf.tolist())
    metrics, _ = summarize(labels, predictions, confidences, N_CLASSES, CONFIG["confidence_threshold"])
    return {k: metrics[k] for k in ("accuracy", "macro_f1", "balanced_accuracy")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--variant", required=True, choices=("A", "B", "C"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    options = CONFIG["baseline"]
    seed = options["seed"]
    batch = options["batch_size"]
    torch.set_num_threads(args.threads)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    use_augmentation = args.variant == "C"
    if args.device == "cpu":
        torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    train, val = [GTSRBView(args.root, split, cache=True) for split in ("train", "val")]
    mean, std = (torch.zeros(3), torch.ones(3)) if args.variant == "A" else train_statistics(train.images)
    train_loader = DataLoader(train, batch_size=batch, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val, batch_size=batch)
    augmentation_rng = torch.Generator().manual_seed(seed + 1)
    model = CompactSignCNN(mean, std).to(device=args.device, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=options["learning_rate"])
    loss_fn = nn.CrossEntropyLoss()
    history, best = [], (-1.0, -1.0)
    path = args.out / "model.pt"
    for epoch in range(1, options["epochs"] + 1):
        model.train()
        started_epoch = time.perf_counter()
        loss_sum = 0.0
        for images, labels, _ in train_loader:
            inputs = model_input(images, args.device)
            if use_augmentation:
                inputs = augment(inputs, augmentation_rng)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(inputs), labels.to(args.device))
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(labels)
        metrics = score(model, val_loader, args.device)
        rank = (metrics["macro_f1"], metrics["balanced_accuracy"])
        if rank > best:
            best, best_epoch = rank, epoch
            torch.jit.script(model).save(str(path))
        entry = {"epoch": epoch, "train_loss": loss_sum / len(train), **metrics,
                 "seconds": time.perf_counter() - started_epoch}
        history.append(entry)
        print(entry, flush=True)

    dump_json(args.out / "training.json", {
        "model": "compact_sign_cnn", "variant": args.variant, "training_config": options,
        "normalization": {"mean": mean.tolist(), "std": std.tolist(), "statistics": "train" if args.variant != "A" else "identity"},
        "augmentation": use_augmentation, "best_epoch": best_epoch, "history": history,
        "checkpoint_rule": "maximum clean val macro-F1 then balanced accuracy, earlier epoch on ties",
        "parameters": sum(p.numel() for p in model.parameters()), "torch_version": str(torch.__version__),
        "device": args.device, "threads": args.threads, "elapsed_seconds": time.perf_counter() - started,
        "model_sha256": digest_file(path),
        "manifest_sha256": {part: digest_file(checked_manifest(args.root, part)) for part in ("train", "val")},
    })


if __name__ == "__main__":
    main()
