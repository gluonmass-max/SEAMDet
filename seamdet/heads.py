"""4-channel data preprocessor and a faster Oriented RPN head (same outputs as mmrotate's, less overhead)."""
import torch
from mmcv.ops import batched_nms
from mmdet.models.data_preprocessors import DetDataPreprocessor
from mmdet.structures.bbox import BaseBoxes, scale_boxes
from mmengine.structures import InstanceData
from mmrotate.models.dense_heads import OrientedRPNHead
from mmrotate.registry import MODELS
from mmrotate.structures.bbox import rbox2hbox


@MODELS.register_module()
class M4SARDataPreprocessor(DetDataPreprocessor):
    """DetDataPreprocessor that accepts a 4-value mean / std (optical RGB + SAR). mmengine's ImgDataPreprocessor only
    allows 1 or 3 values, although the normalisation itself is per channel."""

    def __init__(self, mean=None, std=None, **kwargs):
        super().__init__(mean=None, std=None, **kwargs)
        if mean is not None:
            self._enable_normalize = True
            self.register_buffer('mean', torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1), False)
            self.register_buffer('std', torch.tensor(std, dtype=torch.float32).view(-1, 1, 1), False)


def rect_qbox2rbox(boxes: torch.Tensor) -> torch.Tensor:
    """Vectorised minimum-area rectangle of 4-point convex polygons (rotating calipers), on the boxes' device.

    Replaces mmrotate's per-box cv2.minAreaRect loop in MidpointOffsetCoder.delta2bbox. The minimum-area rectangle of
    a convex polygon has a side collinear with one of its edges, so trying the 4 edge directions gives the same
    rectangle as cv2; the coder regularises the angle afterwards (le90).
    """
    shape = boxes.shape[:-1]
    p = boxes.reshape(-1, 4, 2).float()
    e = torch.roll(p, -1, 1) - p                                   # (N, 4, 2) edge vectors
    L = e.norm(dim=-1)                                             # (N, 4)
    u = e / L.clamp(min=1e-12)[..., None]
    v = torch.stack([-u[..., 1], u[..., 0]], -1)
    pu = torch.einsum('nki,nji->nkj', u, p)                        # projections of the 4 points on each edge axis
    pv = torch.einsum('nki,nji->nkj', v, p)
    w = pu.amax(-1) - pu.amin(-1)
    h = pv.amax(-1) - pv.amin(-1)
    area = torch.where(L > 1e-6, w * h, torch.full_like(w, float('inf')))
    k = area.argmin(-1, keepdim=True)
    g = lambda t: t.gather(1, k).squeeze(1)  # noqa: E731
    uk = u.gather(1, k[..., None].expand(-1, -1, 2)).squeeze(1)
    vk = torch.stack([-uk[:, 1], uk[:, 0]], -1)
    mu = (pu.amax(-1) + pu.amin(-1)) / 2
    mv = (pv.amax(-1) + pv.amin(-1)) / 2
    c = g(mu)[:, None] * uk + g(mv)[:, None] * vk
    ww, hh, ang = g(w), g(h), torch.atan2(uk[:, 1], uk[:, 0])
    dead = (L <= 1e-6).all(-1)                                     # all 4 points coincide
    c = torch.where(dead[:, None], p.mean(1), c)
    ww = torch.where(dead, torch.zeros_like(ww), ww)
    hh = torch.where(dead, torch.zeros_like(hh), hh)
    ang = torch.where(dead, torch.zeros_like(ang), ang)
    r = torch.stack([c[:, 0], c[:, 1], ww, hh, ang], -1).to(boxes.dtype)
    return r.view(*shape, 5)


def use_fast_midpoint_decode():
    """Make mmrotate's MidpointOffsetCoder (used by the Oriented RPN) decode with rect_qbox2rbox."""
    import mmrotate.models.task_modules.coders.delta_midpointoffset_rbbox_coder as coder_mod
    coder_mod.qbox2rbox = rect_qbox2rbox


use_fast_midpoint_decode()


@MODELS.register_module()
class FastOrientedRPNHead(OrientedRPNHead):
    """OrientedRPNHead with the same post-processing done on plain tensors.

    mmengine's InstanceData indexes box-type fields (RotatedBoxes) one element at a time, so filtering a large
    set of proposals is slow."""

    def _bbox_post_process(self, results: InstanceData, cfg, rescale: bool = False, with_nms: bool = True,
                           img_meta=None) -> InstanceData:
        assert with_nms, '`with_nms` must be True in RPNHead'
        box_type = type(results.bboxes) if isinstance(results.bboxes, BaseBoxes) else None
        if rescale:
            assert img_meta.get('scale_factor') is not None
            results.bboxes = scale_boxes(results.bboxes, [1 / s for s in img_meta['scale_factor']])
        if box_type is not None:
            results.bboxes = results.bboxes.tensor
        if cfg.get('min_bbox_size', -1) >= 0:
            w, h = results.bboxes[:, 2], results.bboxes[:, 3]
            valid_mask = (w > cfg.min_bbox_size) & (h > cfg.min_bbox_size)
            if not valid_mask.all():
                results = results[valid_mask]
        if results.bboxes.numel() > 0:
            det_bboxes, keep_idxs = batched_nms(rbox2hbox(results.bboxes), results.scores, results.level_ids, cfg.nms)
            results = results[keep_idxs]
            results.scores = det_bboxes[:, -1]
            results = results[:cfg.max_per_img]
            results.labels = results.scores.new_zeros(len(results), dtype=torch.long)
            del results.level_ids
        else:
            results_ = InstanceData()
            results_.bboxes = results.scores.new_zeros(0, 5)
            results_.scores = results.scores.new_zeros(0)
            results_.labels = results.scores.new_zeros(0)
            results = results_
        if box_type is not None:
            results.bboxes = box_type(results.bboxes)
        return results
