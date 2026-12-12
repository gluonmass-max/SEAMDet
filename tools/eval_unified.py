"""Unified oriented-box evaluator for M4-SAR and OGSOD-2.0 (framework independent).

Scores every model the same way, whatever framework produced the predictions:
  * IoU: exact polygon IoU (shapely) between predicted rotated boxes and the original ground-truth quadrilaterals
    (convex hull of the 4 label vertices, pixel coordinates, no clipping).
  * COCO-style AP: greedy matching by descending score, 101-point interpolated precision, IoU 0.50:0.05:0.95,
    up to --max-det predictions per image (default 300). Reports AP50, AP75, AP50:95 per class and their means.
  * DOTA-style AP50: VOC07 11-point AP at IoU 0.5 (as in DOTA_devkit), no size ranges.
  * Size ranges (COCO protocol, by GT polygon area): tiny < 16^2, small 16^2-32^2, medium+ >= 32^2 px^2.
  * Image subsets: from --subsets JSON {name: [image ids]}; "all" is always included.

Predictions: JSON list of {"image_id", "category_id" (0-based), "score", "poly": [x1,y1,...,x4,y4]} in pixels.
Ground truth: Ultralytics OBB label txt files (class x1 y1 ... x4 y4, normalised), one per image.
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
from numba import njit

NAMES = ["bridge", "harbor", "oil_tank", "playground", "airport", "wind_turbine"]
THRS = np.round(np.arange(0.5, 0.951, 0.05), 2)
AREAS = {"all": (0.0, 1e12), "tiny": (0.0, 16.0**2), "small": (16.0**2, 32.0**2), "medium+": (32.0**2, 1e12)}
REC_PTS = np.linspace(0.0, 1.0, 101)


def to_polys(q):  # q: (N, 4, 2)
    return shapely.convex_hull(shapely.polygons(q)) if len(q) else np.empty(0, dtype=object)


def iou_matrix(pp, gp, pa, ga, pb, gb):
    m = np.zeros((len(pp), len(gp)))
    if len(pp) == 0 or len(gp) == 0:
        return m
    ov = (pb[:, None, 0] < gb[None, :, 2]) & (pb[:, None, 2] > gb[None, :, 0]) & \
         (pb[:, None, 1] < gb[None, :, 3]) & (pb[:, None, 3] > gb[None, :, 1])
    i, j = np.nonzero(ov)
    if len(i):
        inter = shapely.area(shapely.intersection(pp[i], gp[j]))
        m[i, j] = inter / np.maximum(pa[i] + ga[j] - inter, 1e-9)
    return m


@njit(cache=True)
def match(iou, g_ign, thr):
    """COCO greedy matching. iou: (P, G), preds already sorted by descending score."""
    P, G = iou.shape
    gt_m = np.zeros(G, np.bool_)
    tp = np.zeros(P, np.bool_)
    p_ign = np.zeros(P, np.bool_)
    for p in range(P):
        bi, bv = -1, -1.0
        for g in range(G):  # best non-ignored GT first
            if gt_m[g] or g_ign[g]:
                continue
            v = iou[p, g]
            if v >= thr and v > bv:
                bi, bv = g, v
        if bi >= 0:
            gt_m[bi] = True
            tp[p] = True
            continue
        for g in range(G):  # otherwise an ignored GT: the prediction is ignored too
            if gt_m[g] or not g_ign[g]:
                continue
            v = iou[p, g]
            if v >= thr and v > bv:
                bi, bv = g, v
        if bi >= 0:
            gt_m[bi] = True
            p_ign[p] = True
    return tp, p_ign


def _pr(scores, tp, npos):
    o = np.argsort(-scores, kind="mergesort")
    t = tp[o]
    ctp = np.cumsum(t)
    cfp = np.cumsum(~t)
    return ctp / npos, ctp / np.maximum(ctp + cfp, np.finfo(np.float64).eps)


def ap_coco(scores, tp, npos):
    if npos == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    rec, prec = _pr(scores, tp, npos)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    idx = np.searchsorted(rec, REC_PTS, side="left")
    q = np.where(idx < len(prec), prec[np.minimum(idx, len(prec) - 1)], 0.0)
    return float(q.mean())


def ap_voc07(scores, tp, npos):
    if npos == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    rec, prec = _pr(scores, tp, npos)
    return float(np.mean([prec[rec >= r].max() if (rec >= r).any() else 0.0 for r in np.arange(0.0, 1.01, 0.1)]))


def load_gt(labels_dir, size):
    gt = {}
    for f in sorted(Path(labels_dir).glob("*.txt")):
        a = np.loadtxt(f, ndmin=2, dtype=np.float64)
        iid = int(f.stem) if f.stem.isdigit() else f.stem
        gt[iid] = (a[:, 0].astype(int), a[:, 1:9].reshape(-1, 4, 2) * size) if a.size else (np.zeros(0, int), np.zeros((0, 4, 2)))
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
        out[iid] = (np.array([x[0] for x in lst], int), np.array([x[1] for x in lst]),
                    np.array([x[2] for x in lst], np.float64).reshape(-1, 4, 2))
    return out


def evaluate(gt, pred, subsets):
    rec = {c: [] for c in range(len(NAMES))}  # per class: (image_id, scores, tp[A,T,P], ign[A,T,P])
    npos_img = {c: {} for c in range(len(NAMES))}  # per class per image: #GT in each size range
    empty = (np.zeros(0, int), np.zeros(0), np.zeros((0, 4, 2)))
    for iid, (gcls, gq) in gt.items():
        pcls, psc, pq = pred.get(iid, empty)
        for c in range(len(NAMES)):
            gpol, ppol = to_polys(gq[gcls == c]), to_polys(pq[pcls == c])
            ga = shapely.area(gpol) if len(gpol) else np.zeros(0)
            npos_img[c][iid] = np.array([((ga >= lo) & (ga < hi)).sum() for lo, hi in AREAS.values()])
            sc = psc[pcls == c]
            if len(sc) == 0:
                continue
            pa = shapely.area(ppol)
            gb = shapely.bounds(gpol) if len(gpol) else np.zeros((0, 4))
            iou = iou_matrix(ppol, gpol, pa, ga, shapely.bounds(ppol), gb)
            tp = np.zeros((len(AREAS), len(THRS), len(sc)), bool)
            ign = np.zeros_like(tp)
            for ai, (lo, hi) in enumerate(AREAS.values()):
                g_ign = ~((ga >= lo) & (ga < hi))
                p_out = ~((pa >= lo) & (pa < hi))
                for ti, t in enumerate(THRS):
                    m, pi = match(iou, g_ign, t)
                    tp[ai, ti] = m
                    ign[ai, ti] = pi | (~m & p_out)
            rec[c].append((iid, sc, tp, ign))
    res = {}
    for sname, ids in subsets.items():
        ids = set(ids)
        r = {"n_images": len(ids)}
        for ai, aname in enumerate(AREAS):
            per = {}
            for c, cname in enumerate(NAMES):
                npos = int(sum(npos_img[c][i][ai] for i in ids if i in npos_img[c]))
                items = [x for x in rec[c] if x[0] in ids]
                s = np.concatenate([x[1] for x in items]) if items else np.zeros(0)
                aps = []
                for ti in range(len(THRS)):
                    tpv = np.concatenate([x[2][ai, ti] for x in items]) if items else np.zeros(0, bool)
                    ig = np.concatenate([x[3][ai, ti] for x in items]) if items else np.zeros(0, bool)
                    aps.append(ap_coco(s[~ig], tpv[~ig], npos))
                per[cname] = {"npos": npos, "AP50": aps[0], "AP75": aps[5],
                              "AP50:95": float(np.mean(aps)) if npos else float("nan")}
                if aname == "all":
                    tpv = np.concatenate([x[2][0, 0] for x in items]) if items else np.zeros(0, bool)
                    per[cname]["VOC07_AP50"] = ap_voc07(s, tpv, npos)
            keys = ["AP50", "AP75", "AP50:95"] + (["VOC07_AP50"] if aname == "all" else [])
            has = any(per[n]["npos"] for n in NAMES)
            mean = {k: float(np.nanmean([per[n][k] for n in NAMES])) if has else float("nan") for k in keys}
            r[aname] = {"mean": mean, "per_class": per}
        res[sname] = r
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--labels", required=True, help="optical/labels/test of the dataset")
    ap.add_argument("--subsets", default="", help="Optional JSON mapping group names to image IDs")
    ap.add_argument("--size", type=float, default=512.0, help="image size: 512 (M4-SAR) or 256 (OGSOD-2.0)")
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    gt = load_gt(a.labels, a.size)
    if not gt:
        ap.error(f"No label files found in {a.labels}")
    pred = load_pred(a.pred, a.max_det)
    unknown = set(pred) - set(gt)
    if unknown:
        ap.error(f"{len(unknown)} predicted image IDs have no label file in {a.labels}")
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
    res = evaluate(gt, pred, subsets)
    res["_meta"] = {"pred": a.pred, "labels": a.labels, "max_det": a.max_det, "n_gt_images": len(gt),
                    "n_pred_images": len(pred), "seconds": round(time.time() - t0, 1)}
    # Undefined AP (no ground truth in that class or size range) is JSON null.
    def json_safe(value):
        if isinstance(value, dict):
            return {k: json_safe(v) for k, v in value.items()}
        return None if isinstance(value, float) and not np.isfinite(value) else value

    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(json_safe(res), f, indent=1, allow_nan=False)
    for sname in subsets:
        m = res[sname]["all"]["mean"]
        print(f"{sname:>8} n={res[sname]['n_images']:6d}  AP50 {100*m['AP50']:.1f}  AP75 {100*m['AP75']:.1f}  "
              f"AP50:95 {100*m['AP50:95']:.1f}  VOC07-AP50 {100*m['VOC07_AP50']:.1f}  | AP50:95 tiny/small/med+ "
              + " / ".join(f"{100*res[sname][k]['mean']['AP50:95']:.1f}" for k in ("tiny", "small", "medium+")))
    print(f"time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
