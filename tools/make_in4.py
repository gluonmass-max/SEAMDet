"""4-channel version of an ImageNet backbone checkpoint for the optical (RGB) + SAR input: the input convolution (the
only 4-D weight with 3 input channels) gets a 4th input channel equal to the mean of its RGB filters. The state dict is
unwrapped from 'state_dict' / 'model' and saved as {'state_dict': ...}.
Usage: python tools/make_in4.py lsk_s_backbone-e9d2e551.pth weights/lsk_s_backbone_in4.pth
"""
import sys
from pathlib import Path

import torch

src, dst = sys.argv[1:3]
ck = torch.load(src, map_location='cpu', weights_only=True)
sd = ck
for key in ('state_dict', 'model', 'state_dict_ema'):
    if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
        sd = sd[key]
        break
first = [k for k, v in sd.items() if torch.is_tensor(v) and v.dim() == 4 and v.shape[1] == 3]
# A module registered under two names would appear twice with equal tensors.
assert first and all(torch.equal(sd[k], sd[first[0]]) for k in first), f'expected one RGB input conv, found {first}'
w = sd[first[0]]
for k in first:
    sd[k] = torch.cat([w, w.mean(1, keepdim=True)], 1)
Path(dst).parent.mkdir(parents=True, exist_ok=True)
torch.save({'state_dict': sd}, dst)
print(f"{src.split('/')[-1]}: {first} {tuple(w.shape)} -> {tuple(sd[first[0]].shape)}; {len(sd)} tensors "
      f"-> {dst.split('/')[-1]}")
