"""Small reference models. Inputs are RGB uint8 crops converted to float in [0,1]."""
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(32 * 8 * 8, 64), nn.ReLU(), nn.Linear(64, 10))

    def forward(self, x):
        return self.head(self.features(x))


def model_for(name):
    if name == "cnn":
        return TinyCNN()
    if name == "mlp":
        return nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 128), nn.ReLU(), nn.Linear(128, 10))
    raise ValueError(name)


def initialize(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def batches(x, y, batch=128, shuffle=False, seed=0):
    # Move channel axis; normalization uses no estimated global statistics.
    t = torch.from_numpy(x.transpose(0, 3, 1, 2).copy())
    y = torch.from_numpy(y.astype(np.int64))
    return DataLoader(TensorDataset(t, y), batch_size=batch, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed), num_workers=0)


@torch.inference_mode()
def predict(model, data):
    model.eval()
    return np.concatenate([model(x.float() / 255).softmax(dim=1).cpu().numpy() for x, _ in data])
