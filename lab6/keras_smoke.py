"""Короткая проверка архитектуры Simple MNIST convnet в Keras 3.

Источник архитектуры: https://keras.io/examples/vision/mnist_convnet/
Малый фиксированный поднабор и одна эпоха вместо полного примера.
Для переноса MNIST → SVHN используйте отдельно основную модель проекта.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
SEED = 20261113


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/mnist.npz"))
    parser.add_argument("--out", type=Path, default=Path("results/keras_smoke.json"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Нужно указать положительное число потоков.")
    if not args.input.is_file():
        parser.error("Подготовьте официальный mnist.npz через prepare_mnist.py.")
    with args.input.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != MNIST_SHA256:
        parser.error("Контрольная сумма mnist.npz не совпадает с официальной.")

    # Не нужен TensorFlow: тот же PyTorch, что уже установлен для основной ЛР.
    os.environ["KERAS_BACKEND"] = "torch"
    import keras
    import torch
    from keras import layers

    torch.set_num_threads(args.threads)
    keras.utils.set_random_seed(SEED)

    rng = np.random.default_rng(SEED)
    with np.load(args.input, allow_pickle=False) as source:
        train = rng.choice(len(source["y_train"]), size=4000, replace=False)
        test = rng.choice(len(source["y_test"]), size=1000, replace=False)
        x_train = source["x_train"][train, ..., None].astype("float32") / 255.0
        x_test = source["x_test"][test, ..., None].astype("float32") / 255.0
        y_train = keras.utils.to_categorical(source["y_train"][train], 10)
        y_test = keras.utils.to_categorical(source["y_test"][test], 10)

    model = keras.Sequential(name="mnist_smoke")
    model.add(keras.Input((28, 28, 1)))
    for filters in (32, 64):
        model.add(layers.Conv2D(filters, 3, activation="relu"))
        model.add(layers.MaxPooling2D(2))
    model.add(layers.Flatten())
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(10, activation="softmax"))
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(x_train, y_train, batch_size=128, epochs=1, verbose=2)
    scores = model.evaluate(x_test, y_test, batch_size=128, verbose=0, return_dict=True)
    report = {
        "purpose": "smoke test only, not SVHN model and not full Keras example",
        "source": "https://keras.io/examples/vision/mnist_convnet/",
        "archive_sha256": digest,
        "seed": SEED,
        "keras": keras.__version__,
        "backend": keras.backend.backend(),
        "torch": torch.__version__,
        "parameters": model.count_params(),
        "epochs": 1,
        "train_count": len(train),
        "test_count": len(test),
        "test_accuracy": float(scores["accuracy"]),
        "test_loss": float(scores["loss"]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
