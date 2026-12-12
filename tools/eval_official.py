"""Official-protocol evaluator (ProbIoU mAP, as reported by the M4-SAR benchmark), computed with Ultralytics' own code
on a prediction file from any framework.
  * IoU: ProbIoU (ultralytics.utils.metrics.batch_probiou) between rotated boxes as xywhr. Ground-truth and predicted
    quadrilaterals are converted with ultralytics.utils.ops.xyxyxyxy2xywhr, as the Ultralytics OBB dataset does.
  * Matching: BaseValidator.match_predictions (class-aware, greedy by IoU, IoU thresholds 0.50:0.05:0.95), called
    unchanged on a minimal stand-in object.
  * AP: ultralytics.utils.metrics.ap_per_class (101-point COCO interpolation); mAP50 / mAP75 / mAP50-95 are means over
    the classes present in the ground truth, as OBBValidator reports them.
  * Images: all label files by default. Use --subsets for additional user-defined groups.
Ultralytics: the official M4-SAR code (https://github.com/wchao0601/M4-SAR) bundles Ultralytics 8.3.8; set M4SAR_CODE
to a clone of it to use that copy, otherwise the installed `ultralytics` package is imported.
Predictions: same JSON as eval_unified.py (image_id, category_id 0-based, score, poly = 8 pixel coordinates), at most
--max-det per image (highest scores). Ground truth: Ultralytics OBB label txt files (class x1 y1 ... x4 y4, normalised).
Usage: eval_official.py --pred predictions_test.json --labels data/M4-SAR/optical/labels/test
       [--size 512] [--out official_test.json]
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

if os.environ.get("M4SAR_CODE"):
    sys.path.insert(0, os.environ["M4SAR_CODE"])
from ultralytics.engine.validator import BaseValidator  # noqa: E402
from ultralytics.utils.metrics import ap_per_class, batch_probiou  # noqa: E402
from ultralytics.utils.ops import xyxyxyxy2xywhr  # noqa: E402

NAMES = ["bridge", "harbor", "oil_tank", "playground", "airport", "wind_turbine"]


class _Matcher:  # what BaseValidator.match_predictions reads from self
    iouv = torch.linspace(0.5, 0.95, 10)


def to_xywhr(quads):  # (N, 4, 2) pixel quadrilaterals -> (N, 5) float32 tensor
    if len(quads) == 0:
        return torch.zeros((0, 5))
    return torch.from_numpy(np.asarray(xyxyxyxy2xywhr(np.ascontiguousarray(quads, dtype=np.float32).reshape(-1, 8))))


def load_gt(labels_dir, size):
    gt = {}
    for f in sorted(Path(labels_dir).glob("*.txt")):
        a = np.loadtxt(f, ndmin=2, dtype=np.float64)
        iid = int(f.stem) if f.stem.isdigit() else f.stem
        if a.size:
            gt[iid] = (torch.from_numpy(a[:, 0].astype(np.int64)), to_xywhr(a[:, 1:9].reshape(-1, 4, 2) * size))
        else:
            gt[iid] = (torch.zeros(0, dtype=torch.int64), torch.zeros((0, 5)))
    return gt


def load_pred(path, max_det):
    pred = defaultdict(list)
    for d in json.load(open(path)):
        iid = d["image_id"]
        iid = int(iid) if isinstance(iid, str) and iid.isdigit() else iid
        pred[iid].append((int(d["category_id"]), float(d["score"]), d["poly"]))
    out = {}
    for iid, lst in pred.items():
        lst.sort(key=lambda x: -x[1])
        lst = lst[:max_det]
        out[iid] = (torch.tensor([x[0] for x in lst], dtype=torch.int64), torch.tensor([x[1] for x in lst]),
                    to_xywhr(np.array([x[2] for x in lst], np.float64).reshape(-1, 4, 2)))
    return out


def image_stats(gt, pred):
    """Per image: (tp[P,10], conf[P], pred_cls[P], target_cls[G]) as OBBValidator.update_metrics builds them."""
    empty = (torch.zeros(0, dtype=torch.int64), torch.zeros(0), torch.zeros((0, 5)))
    st = {}
    for iid, (gcls, gbox) in gt.items():
        pcls, conf, pbox = pred.get(iid, empty)
        tp = torch.zeros((len(pcls), 10), dtype=torch.bool)
        if len(pcls) and len(gcls):
            tp = BaseValidator.match_predictions(_Matcher, pcls, gcls, batch_probiou(gbox, pbox))
        st[iid] = (tp.numpy(), conf.numpy(), pcls.numpy(), gcls.numpy())
    return st


def summarise(st, ids):
    parts = [st[i] for i in ids if i in st]
    tp, conf, pcls, tcls = (np.concatenate([p[k] for p in parts], 0) for k in range(4))
    r = ap_per_class(tp, conf, pcls, tcls, plot=False, names={i: n for i, n in enumerate(NAMES)})
    ap, ucls = r[5], r[6]
    return {"n_images": len(parts), "n_gt": int(len(tcls)), "n_pred": int(len(conf)),
            "mAP50": float(ap[:, 0].mean()), "mAP75": float(ap[:, 5].mean()), "mAP50-95": float(ap.mean()),
            "per_class": {NAMES[c]: {"AP50": float(ap[k, 0]), "AP75": float(ap[k, 5]), "AP50-95": float(ap[k].mean())}
                          for k, c in enumerate(ucls)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--labels", required=True, help="optical/labels/test of the dataset")
    ap.add_argument("--subsets", default="", help="Optional JSON mapping group names to image IDs")
    ap.add_argument("--size", type=float, default=512.0, help="image size: 512 (M4-SAR) or 256 (OGSOD-2.0)")
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    t0 = time.time()
    gt = load_gt(a.labels, a.size)
    if not gt:
        ap.error(f"No label files found in {a.labels}")
    pred = load_pred(a.pred, a.max_det)
    unknown = set(pred) - set(gt)
    if unknown:
        ap.error(f"{len(unknown)} predicted image IDs have no label file in {a.labels}")
    st = image_stats(gt, pred)
    subsets = {"all": list(gt)}
    if a.subsets:
        with open(a.subsets, encoding="utf-8") as f:
            groups = json.load(f)
        for name, ids in groups.items():
            if name.startswith("_"):
                continue
            if name == "all" or not isinstance(ids, list) or not ids:
                ap.error(f"Invalid group {name!r}. Use a nonempty list and a name other than 'all'.")
            ids = [int(i) if isinstance(i, str) and i.isdigit() else i for i in ids]
            if set(ids) - gt.keys() or len(ids) != len(set(ids)):
                ap.error(f"Unknown or repeated image IDs in group {name!r}.")
            subsets[name] = ids
    res = {name: summarise(st, ids) for name, ids in subsets.items()}
    res["_meta"] = {"protocol": "official (ProbIoU, Ultralytics match_predictions + ap_per_class)", "pred": a.pred,
                    "labels": a.labels, "max_det": a.max_det, "n_pred_images": len(pred),
                    "seconds": round(time.time() - t0, 1)}
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    for name in subsets:
        m = res[name]
        print(f"{name:>9} n={m['n_images']:6d}  mAP50 {100 * m['mAP50']:.2f}  mAP75 {100 * m['mAP75']:.2f}  "
              f"mAP50-95 {100 * m['mAP50-95']:.2f}")
    if not a.out:
        print("JSON " + json.dumps(res))
    print(f"time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
