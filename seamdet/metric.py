"""Writes test predictions to a JSON file that tools/eval_unified.py and tools/eval_official.py score."""
import json
import os
import os.path as osp

import torch
from mmengine.evaluator import BaseMetric
from mmrotate.registry import METRICS
from mmrotate.structures.bbox import rbox2qbox


@METRICS.register_module()
class M4SARDumpMetric(BaseMetric):
    """One entry per detection: {"image_id", "category_id" (0-based), "score", "poly": [x1, y1, ..., x4, y4]} in
    pixels of the original image."""
    default_prefix = 'm4sar'

    def __init__(self, outfile: str = 'predictions_test.json', **kwargs) -> None:
        super().__init__(**kwargs)
        self.outfile = outfile

    def process(self, data_batch, data_samples) -> None:
        for ds in data_samples:
            p = ds['pred_instances']
            b = p['bboxes']
            b = b.tensor if hasattr(b, 'tensor') else torch.as_tensor(b)
            q = rbox2qbox(b.float().cpu()).numpy().reshape(-1, 8)
            scores = p['scores'].float().cpu().numpy()
            labels = p['labels'].cpu().numpy()
            iid = str(ds['img_id'])
            iid = int(iid) if iid.isdigit() else iid
            self.results.append([{'image_id': iid, 'category_id': int(l), 'score': round(float(s), 5),
                                  'poly': [round(float(x), 3) for x in qq]} for qq, s, l in zip(q, scores, labels)])

    def compute_metrics(self, results: list) -> dict:
        dets = [d for r in results for d in r]
        os.makedirs(osp.dirname(osp.abspath(self.outfile)), exist_ok=True)
        with open(self.outfile, 'w') as f:
            json.dump(dets, f)
        return {'n_dets': len(dets), 'n_images': len(results)}
