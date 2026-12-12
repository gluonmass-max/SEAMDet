"""SEAMDet backbone: LSKNet-S on the stacked optical + SAR input with a SAR stream.

Host (LSK-EF): LSKNet-S whose stem takes the 4-channel input (optical RGB + one SAR channel), i.e. early fusion.

SAR stream: a copy of the host's first `sar_stages` stages (patch embedding, LSK blocks, norm) that reads only the SAR
channel. It is initialised from the host after the host's ImageNet weights are loaded; its stem takes the SAR slice of
the host's 4-channel stem.

Blockwise adapters (optional): after every block of the stages covered by the SAR stream, the two streams exchange
messages in both directions through low-rank bottleneck adapters (1x1 conv to `adapter_rank`, GELU, 1x1 conv back),
in the style of StitchFusion's multi-adapters. The up-projections are zero-initialised.

SSF (SAR-stream fusion): at the end of each stage in `ssf_stages` (0-based), the SAR-stream output is added to the
host output through a zero-initialised 1x1 convolution.

All new paths start at zero, so before the first update the backbone computes exactly the LSKNet-S host.
"""
import copy

import torch
import torch.nn as nn
from mmrotate.registry import MODELS

from projects.LSKNet.lsknet.lsknet import LSKNet


class Adapter(nn.Sequential):
    """Low-rank bottleneck message from one stream to the other; the up-projection is zero-initialised."""

    def __init__(self, c, r):
        super().__init__(nn.Conv2d(c, r, 1), nn.GELU(), nn.Conv2d(r, c, 1))

    def zero_init(self):
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)


class SARStream(nn.Module):
    """A copy of the host's first `n_stages` stages that runs on the SAR channel alone."""

    def __init__(self, host, n_stages):
        super().__init__()
        self.n = n_stages
        for i in range(n_stages):
            pe = copy.deepcopy(getattr(host, f'patch_embed{i + 1}'))
            if i == 0:
                old = pe.proj
                pe.proj = nn.Conv2d(1, old.out_channels, old.kernel_size, old.stride, old.padding)
            setattr(self, f'patch_embed{i + 1}', pe)
            setattr(self, f'block{i + 1}', copy.deepcopy(getattr(host, f'block{i + 1}')))
            setattr(self, f'norm{i + 1}', copy.deepcopy(getattr(host, f'norm{i + 1}')))

    @torch.no_grad()
    def copy_from(self, host):
        """Initialise from the host's (pretrained) weights; the stem takes the SAR slice of the host stem."""
        for i in range(self.n):
            src, dst = getattr(host, f'patch_embed{i + 1}'), getattr(self, f'patch_embed{i + 1}')
            if i == 0:
                dst.proj.weight.copy_(src.proj.weight[:, 3:4])
                dst.proj.bias.copy_(src.proj.bias)
                dst.norm.load_state_dict(src.norm.state_dict())
            else:
                dst.load_state_dict(src.state_dict())
            getattr(self, f'block{i + 1}').load_state_dict(getattr(host, f'block{i + 1}').state_dict())
            getattr(self, f'norm{i + 1}').load_state_dict(getattr(host, f'norm{i + 1}').state_dict())


@MODELS.register_module()
class SEAMDetLSKNet(LSKNet):
    """LSKNet host on the 4-channel input with a SAR stream, blockwise adapters and SSF.

    Args (in addition to LSKNet's):
        sar_stages (int): number of host stages copied into the SAR stream. Default 3.
        ssf_stages (tuple[int]): stages (0-based) whose output receives the SAR-stream output through SSF.
        adapters (bool): exchange messages between the streams after every block (blockwise adapters).
        adapter_rank (int): bottleneck width of the adapters.
    """

    def __init__(self, sar_stages=3, ssf_stages=(0, 1, 2), adapters=True, adapter_rank=16, **kwargs):
        super().__init__(**kwargs)
        assert self.num_stages == 4 and kwargs.get('in_chans', 3) == 4, 'expects the 4-channel optical + SAR input'
        assert 0 < sar_stages <= 4 and all(0 <= i < sar_stages for i in ssf_stages)
        embed_dims = kwargs.get('embed_dims', [64, 128, 256, 512])
        self.ssf_stages = tuple(ssf_stages)
        self.ms_stream = SARStream(self, sar_stages)
        self.ms_proj = nn.ModuleDict({str(i): nn.Conv2d(embed_dims[i], embed_dims[i], 1) for i in self.ssf_stages})
        self.adapters = adapters
        if adapters:
            self.ms_s2h = nn.ModuleList([nn.ModuleList([Adapter(embed_dims[i], adapter_rank)
                                                        for _ in range(self.depths[i])]) for i in range(sar_stages)])
            self.ms_h2s = nn.ModuleList([nn.ModuleList([Adapter(embed_dims[i], adapter_rank)
                                                        for _ in range(self.depths[i])]) for i in range(sar_stages)])
        self._zero_init()

    def _zero_init(self):
        for m in self.ms_proj.values():
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        for m in self.modules():
            if isinstance(m, Adapter):
                m.zero_init()

    def init_weights(self):
        super().init_weights()               # loads the host's ImageNet weights (init_cfg)
        self.ms_stream.copy_from(self)
        self._zero_init()                    # LSKNet's own init would otherwise overwrite the zero-initialised paths

    @staticmethod
    def _to_map(t, B, H, W):
        return t.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

    def forward(self, x):
        B = x.shape[0]
        pe = self.patch_embed1
        h = pe.norm(pe.proj(x))              # host stem on optical RGB + SAR
        s = x[:, 3:4]                        # SAR stream input: the SAR channel
        n_sar, outs = self.ms_stream.n, []
        for i in range(self.num_stages):
            if i > 0:
                h, _, _ = getattr(self, f'patch_embed{i + 1}')(h)
            H, W = h.shape[-2:]
            with_sar = i < n_sar
            if with_sar:
                s, Hs, Ws = getattr(self.ms_stream, f'patch_embed{i + 1}')(s)
                s_blocks = getattr(self.ms_stream, f'block{i + 1}')
            for j, blk in enumerate(getattr(self, f'block{i + 1}')):
                h = blk(h)
                if with_sar:
                    s = s_blocks[j](s)
                    if self.adapters:
                        h, s = h + self.ms_s2h[i][j](s), s + self.ms_h2s[i][j](h)
            h = self._to_map(getattr(self, f'norm{i + 1}')(h.flatten(2).transpose(1, 2)), B, H, W)
            if with_sar:
                s = self._to_map(getattr(self.ms_stream, f'norm{i + 1}')(s.flatten(2).transpose(1, 2)), B, Hs, Ws)
            if i in self.ssf_stages:
                h = h + self.ms_proj[str(i)](s)   # SSF
            outs.append(h)
        return outs
