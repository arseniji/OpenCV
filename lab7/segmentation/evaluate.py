"""Evaluate the frozen initial and selected U-Net on exactly the same split."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from audit import audit
from common import CONFIG, HERE, LABELS, read_manifest, safe_path, save_json, sha_file
from data import RailDataset
from metrics import confusion, summarize
from model import TinyUNet

COLORS = np.array([[128,64,128],[244,35,232],[70,70,70],[192,0,128],[190,153,153],
 [153,153,153],[250,170,30],[220,220,0],[107,142,35],[152,251,152],[70,130,180],
 [220,20,60],[230,150,140],[0,0,142],[0,0,70],[90,40,40],[0,80,100],[0,254,254],[0,68,63]], np.uint8)


def color_mask(y):
    canvas = np.zeros((*y.shape, 3), np.uint8)
    valid = y < 19
    canvas[valid] = COLORS[y[valid]]
    return canvas


def verify(data, run, registered_digest=None):
    receipt = run / "freeze.json"
    if registered_digest and sha_file(receipt) != registered_digest:
        raise ValueError("Freeze differs from the teacher-registered digest")
    meta = json.loads(receipt.read_text(encoding="utf-8"))
    if meta["manifest_sha256"] != sha_file(data / "manifest.json") or meta["config_sha256"] != sha_file(HERE / "config.json"):
        raise ValueError("Data manifest or evaluation configuration changed after training")
    for file, digest in meta["files_sha256"].items():
        if sha_file(safe_path(run, file)) != digest:
            raise ValueError(f"Run file changed: {file}")
    for file, digest in meta["source_files_sha256"].items():
        if sha_file(safe_path(HERE, file)) != digest:
            raise ValueError(f"Code changed after training: {file}")
    checked = audit(data)
    if not checked["ok"]:
        raise ValueError(checked["problems"])
    return meta, checked


def prediction(model, dataset):
    matrix = np.zeros((19, 19), np.int64)
    rows, predictions = [], {}
    with torch.inference_mode():
        for x, y, ids in DataLoader(dataset, batch_size=CONFIG["batch_size"]):
            pred = model(x).argmax(1).numpy()
            for sid, target, answer in zip(ids, y.numpy(), pred):
                cm = confusion(target, answer)
                matrix += cm
                rows.append({"sample_id": sid, **summarize(cm)})
                predictions[sid] = answer.astype(np.uint8)
    return matrix, rows, predictions


def visualize(dataset, initial, trained, scores, out):
    by_id = {r["sample_id"]: i for i, r in enumerate(dataset.rows)}
    worst = sorted(scores, key=lambda r: (r["mean_iou"] is None, r["mean_iou"] or 0, r["sample_id"]))[:6]
    for rank, row in enumerate(worst, 1):
        x, y, sid = dataset[by_id[row["sample_id"]]]
        rgb = x.permute(1, 2, 0).numpy()
        y = y.numpy()
        fig, ax = plt.subplots(1, 4, figsize=(13.4, 2.7))
        for pane in ax:
            pane.axis("off")
        ax[0].imshow(rgb); ax[0].set_title("Исходный кадр")
        ax[1].imshow(color_mask(y)); ax[1].set_title("Эталон, void чёрный")
        ax[2].imshow(color_mask(initial[sid])); ax[2].set_title("До обучения")
        ax[3].imshow(color_mask(trained[sid])); ax[3].set_title("После обучения")
        scene = "нет валидных пикселей" if row["mean_iou"] is None else f"{row['mean_iou']:.4f}"
        fig.suptitle(f"{sid}: mIoU={scene}, металл IoU={row['metal_rails_iou']}",fontsize=11)
        fig.tight_layout()
        fig.savefig(out / f"worst_{rank}_{sid}.png", dpi=135)
        plt.close(fig)
    save_json(out / "worst_cases.json", worst)


def evaluate(data, run, split, out, threads, registered):
    if out.exists():
        raise ValueError("Evaluation output already exists")
    if split == "test" and not registered:
        raise ValueError("For test pass the teacher-registered freeze.json SHA-256 using --registered-freeze-sha256")
    meta, checked = verify(data, run, registered)
    torch.set_num_threads(threads)
    dataset = RailDataset(data, split)
    models, per_frame, answers = {}, {}, {}
    out.mkdir(parents=True)
    for name, file in [("initial", "initial.pt"), ("trained", "best.pt")]:
        model = TinyUNet()
        model.load_state_dict(torch.load(run / file, map_location="cpu", weights_only=True))
        model.eval()
        cm, rows, pred = prediction(model, dataset)
        models[name], per_frame[name], answers[name] = summarize(cm), rows, pred
        np.savetxt(out / f"confusion_{name}.csv", cm, delimiter=",", fmt="%d")
        (out / f"predictions_{name}").mkdir()
        from PIL import Image
        for sid, mask in pred.items():
            Image.fromarray(mask).save(out / f"predictions_{name}" / f"{sid}.png")
        with (out / f"per_image_{name}.csv").open("w",encoding="utf-8-sig",newline="") as f:
            fields=["sample_id", "mean_iou", "metal_rails_iou", "track_area_iou", "pixel_accuracy", "valid_pixels"]
            w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
        with (out / f"per_class_{name}.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f);w.writerow(["class_id","label","iou","support_pixels"])
            w.writerows((i,LABELS[i],models[name]["class_iou"][i],models[name]["class_support_pixels"][i]) for i in range(19))
    visualize(dataset, answers["initial"], answers["trained"], per_frame["trained"], out)
    save_json(out / "metrics.json", {"dataset":"RailSem19", "split":split, "n_images":len(dataset),
        "manifest_sha256":sha_file(data/"manifest.json"), "registered_freeze_sha256":registered,
        "run":meta, "models":models, "metric_definition":"Dataset confusion summed over all valid pixels; absent-union classes excluded from mIoU; no thresholds (argmax)."})
    save_json(out / "audit.json", checked)
    fig, ax=plt.subplots(figsize=(8.5,4))
    names=["mean_iou","metal_rails_iou","track_area_iou"]
    for j,key in enumerate(["initial","trained"]):
        xs=np.arange(3)+(j-.5)*.33
        values=[float("nan") if models[key][n] is None else models[key][n] for n in names]
        ax.bar(xs,values,width=.33,label="До обучения" if j==0 else "После обучения")
        for xx,value in zip(xs,values):
            if np.isnan(value):ax.text(xx,.02,"н/о",ha="center",fontsize=9)
    ax.set_xticks(range(3),["mIoU сцены","IoU металла рельсов","IoU межрельсовой области"])
    ax.set_ylim(0,1);ax.legend();ax.set_ylabel("IoU");fig.tight_layout();fig.savefig(out/"comparison.png",dpi=140);plt.close(fig)
    print(json.dumps(models,ensure_ascii=False,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--split",choices=["val","test"],default="val")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--registered-freeze-sha256")
    a=p.parse_args();evaluate(a.data,a.run,a.split,a.out,a.threads,a.registered_freeze_sha256)


if __name__ == "__main__":
    main()
