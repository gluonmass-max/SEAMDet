"""Paired optical / SAR dataset and loading.

Layout (M4-SAR official release; OGSOD-2.0 after tools/make_ogsod.py):
    <data_root>/optical/images/<split>/<id>.<ext>
    <data_root>/sar/images/<split>/<id>.<ext>      (same file name as the optical image)
    <data_root>/optical/labels/<split>/<id>.txt    Ultralytics OBB: class x1 y1 x2 y2 x3 y3 x4 y4, normalised to [0, 1]
"""
import os
import os.path as osp
from typing import List

import mmcv
import numpy as np
from mmcv.transforms import BaseTransform
from mmengine.dataset import BaseDataset
from mmrotate.registry import DATASETS, TRANSFORMS

CLASSES = ('bridge', 'harbor', 'oil_tank', 'playground', 'airport', 'wind_turbine')


@DATASETS.register_module()
class M4SARDataset(BaseDataset):
    """Optical / SAR image pairs with oriented boxes. `img_size` is the (square) image size used to de-normalise the
    labels: 512 for M4-SAR, 256 for OGSOD-2.0 (pass metainfo=dict(classes=...) for a class subset)."""
    METAINFO = {'classes': CLASSES,
                'palette': [(220, 20, 60), (0, 0, 230), (255, 165, 0), (0, 160, 0), (128, 0, 128), (0, 200, 200)]}

    def __init__(self, split: str = 'train', img_size: int = 512, **kwargs) -> None:
        self.split = split
        self.img_size = img_size
        super().__init__(**kwargs)

    def load_data_list(self) -> List[dict]:
        root = self.data_root
        opt_dir = osp.join(root, 'optical/images', self.split)
        sar_dir = osp.join(root, 'sar/images', self.split)
        lab_dir = osp.join(root, 'optical/labels', self.split)
        data_list = []
        for name in sorted(os.listdir(opt_dir)):
            stem = osp.splitext(name)[0]
            info = dict(img_path=osp.join(opt_dir, name), sar_path=osp.join(sar_dir, name), file_name=name,
                        img_id=stem, height=self.img_size, width=self.img_size)
            instances = []
            lab = osp.join(lab_dir, stem + '.txt')
            if osp.exists(lab):
                with open(lab) as f:
                    for line in f:
                        v = line.split()
                        if len(v) < 9:
                            continue
                        instances.append(dict(bbox=[float(x) * self.img_size for x in v[1:9]],
                                              bbox_label=int(v[0]), ignore_flag=0))
            info['instances'] = instances
            data_list.append(info)
        return data_list

    def filter_data(self) -> List[dict]:
        if self.test_mode:
            return self.data_list
        if self.filter_cfg is not None and self.filter_cfg.get('filter_empty_gt', False):
            return [d for d in self.data_list if len(d['instances'])]
        return self.data_list

    def get_cat_ids(self, idx: int) -> List[int]:
        return [inst['bbox_label'] for inst in self.get_data_info(idx)['instances']]


@TRANSFORMS.register_module()
class LoadM4SARImage(BaseTransform):
    """Loads the optical image (RGB) and the co-registered SAR image and stacks them into one 4-channel image:
    optical R, G, B + the first channel of the SAR image."""

    def transform(self, results: dict) -> dict:
        opt = mmcv.imread(results['img_path'], flag='color', channel_order='rgb')
        sar = mmcv.imread(results['sar_path'], flag='color', channel_order='rgb')
        img = np.ascontiguousarray(np.concatenate([opt, sar[..., :1]], axis=2))
        results['img'] = img
        results['img_shape'] = img.shape[:2]
        results['ori_shape'] = img.shape[:2]
        return results
