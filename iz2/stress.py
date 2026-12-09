"""Evaluate the unchanged OCR pipeline under separately reported fixed distortions."""

import argparse
import csv
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from common import HERE, digest, load, safe_path, save


def distort(image, condition):
    if condition == "blur_sigma_1_5":
        return cv2.GaussianBlur(image, (0, 0), 1.5)
    if condition == "brightness_0_65":
        return np.rint(image * 0.65).astype(np.uint8)
    height, width = image.shape[:2]
    x, y = width - 1, height - 1
    source = np.float32([[0, 0], [x, 0], [x, y], [0, y]])
    target = np.float32([[0.08 * x, 0.06 * y], [x, 0], [0.94 * x, y], [0, 0.94 * y]])
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(source, target), (width, height),
                               borderMode=cv2.BORDER_REPLICATE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    manifest = load(args.data / "manifest.json")
    if manifest["protocol"] != "yamaton-microreserve-v1" and not manifest.get("technical_reserve"):
        parser.error("This diagnostic accepts the two public technical reserves only.")
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for condition in ("blur_sigma_1_5", "brightness_0_65", "perspective_fixed"):
        with TemporaryDirectory(prefix="meter-stress-") as work:
            root = Path(work)
            (root / "images").mkdir()
            records = []
            for index, row in enumerate(manifest["records"]):
                image = cv2.imread(str(safe_path(args.data, row["image"])))
                if image is None:
                    raise ValueError(row["image"])
                path = root / "images" / f"{index}.png"
                if not cv2.imwrite(str(path), distort(image, condition)):
                    raise OSError(path)
                records.append({**row, "image": path.relative_to(root).as_posix(),
                                "image_sha256": digest(path), "corners": None})
            save(root / "manifest.json", {**manifest, "records": records, "stress_condition": condition,
                                         "source_manifest_sha256": digest(args.data / "manifest.json")})
            out = args.out / condition
            predictions = args.out / f"{condition}_predictions.json"
            for script, flags in (
                ("baseline.py", ["--variant", "enhanced", "--out", predictions]),
                ("evaluate.py", ["--predictions", predictions, "--out", out]),
            ):
                subprocess.run([sys.executable, str(HERE / script), "--data", str(root), "--split",
                                "reserve_test", *map(str, flags)], check=True)
            result = load(out / "metrics.json")
            results.append({"condition": condition, **{key: result[key] for key in (
                "n", "n_readable", "reading_accuracy", "digit_accuracy", "cer", "coverage", "unreadable_f1",
            )}})
    with (args.out / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, results[0].keys())
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
