"""Show saved OCR decisions and the actual region used by the enhanced baseline."""

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from baseline import preprocess, rectify
from common import digest, load, safe_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.data / "manifest.json"
    document = load(args.predictions)
    if document["variant"] != "enhanced" or document["manifest_sha256"] != digest(manifest_path):
        parser.error("Provide enhanced predictions for this exact input manifest.")
    records = {row["id"]: row for row in load(manifest_path)["records"]}
    predictions = {row["id"]: row for row in document["predictions"]}
    with args.evaluation.open(encoding="utf-8-sig", newline="") as file:
        errors = [row for row in csv.DictReader(file)
                  if row["unreadable_gt"] != row["unreadable_pred"] or row["exact_match"] == "False"]
    errors.sort(key=lambda row: (-(row["unreadable_gt"] != row["unreadable_pred"]),
                                -int(row["distance"] or 0), row["id"]))
    chosen = errors[:5]
    accepted = next((row for row in errors if row["unreadable_pred"] == "False"), None)
    if accepted is not None and accepted not in chosen:
        chosen = [*chosen[:4], accepted]
    args.out.mkdir(parents=True, exist_ok=True)
    for row in chosen:
        record, pred = records[row["id"]], predictions[row["id"]]
        image = cv2.imread(str(safe_path(args.data, record["image"])))
        if image is None:
            raise ValueError(record["image"])
        quad = np.asarray(pred["quad"], dtype=np.float32)
        crop = rectify(image, quad)
        overlay = image.copy()
        if record.get("corners"):
            cv2.polylines(overlay, [np.rint(record["corners"]).astype(np.int32)], True, (0, 220, 0), 5)
        cv2.polylines(overlay, [np.rint(quad).astype(np.int32)], True, (0, 150, 255), 5)
        fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
        for axis, title, picture in zip(axes, ("Окно на исходном кадре", "Выравнивание", "Предобработка"),
                                       (cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB),
                                        cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), preprocess(crop))):
            axis.imshow(picture, cmap="gray" if picture.ndim == 2 else None)
            axis.set_title(title)
            axis.axis("off")
        raw = pred["raw_ocr"] or "пусто"
        answer = "отказ" if pred["unreadable"] else pred["text"]
        fig.suptitle(f"{record['id']}   Эталон {record['reading'] or 'нечитаемо'}   OCR {raw}   "
                     f"Ответ {answer}   Уверенность {pred['confidence']:.1f}\n"
                     "Зелёный — эталонное окно при наличии, оранжевый — найденная область")
        fig.savefig(args.out / f"{record['id']}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
