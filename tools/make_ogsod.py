"""make_ogsod.py : OGSOD-2.0 (three-class GaLD release, 256 x 256) in the M4-SAR directory layout, so the same
dataset class, configs and evaluators run on it.
Input  <raw>/{rgb,sar}/{train,val,test}/{images,labelTxt}   (DOTA labels: x1 y1 ... x4 y4 class difficulty, pixels)
Output <out>/{optical,sar}/images/<split>/<id>.png         symlinks to the raw images
       <out>/optical/labels/<split>/<id>.txt                "cls x1 y1 ... x4 y4" normalised by 256 (one file per image,
                                                             empty if the image has no object)
       <out>/id_map.json                                     {split: {id: raw file stem}}
IDs follow the sorted raw filenames within each split. The mapping is saved locally.
Classes: bridge 0, harbor 1, storage_tank -> oil_tank 2. The difficulty flag is ignored.
Train and validation exclude boxes with a short side below one pixel to avoid invalid regression targets.
Test labels retain all boxes from the supported classes.
Usage: python tools/make_ogsod.py <raw OGSOD-2.0 root> data/OGSOD-2.0
"""
import json
import math
import os
import sys

RAW, OUT = os.path.abspath(sys.argv[1]), sys.argv[2]
CLS = {'bridge': 0, 'harbor': 1, 'storage_tank': 2}
SIZE = 256.0
OFFSET = {'train': 1, 'val': 100001, 'test': 200001}
MIN_SIDE = 1.0                      # px, train / val only


def short_side(p):
    return min(math.dist(p[0:2], p[2:4]), math.dist(p[2:4], p[4:6]))


id_map, counts = {}, {}
for split, off in OFFSET.items():
    image_dir = os.path.join(RAW, 'rgb', split, 'images')
    stems = sorted(n[:-4] for n in os.listdir(image_dir) if n.endswith('.png'))
    for d in ('optical/images', 'sar/images', 'optical/labels'):
        os.makedirs(os.path.join(OUT, d, split), exist_ok=True)
    id_map[split] = {}
    n_obj = [0, 0, 0]
    n_drop = 0
    for k, stem in enumerate(stems):
        iid = str(off + k)
        id_map[split][iid] = stem
        for mod, dst in (('rgb', 'optical'), ('sar', 'sar')):
            src = os.path.join(RAW, mod, split, 'images', stem + '.png')
            link = os.path.join(OUT, dst, 'images', split, iid + '.png')
            if not os.path.isfile(src):
                raise FileNotFoundError(src)
            if not os.path.lexists(link):
                os.symlink(src, link)
            elif os.path.realpath(link) != os.path.realpath(src):
                raise FileExistsError(f'{link} points to a different image. Choose a fresh output directory.')
        lines = []
        lab = os.path.join(RAW, 'rgb', split, 'labelTxt', stem + '.txt')
        if os.path.exists(lab):
            for line in open(lab):
                v = line.split()
                if len(v) < 9 or v[8] not in CLS:
                    continue
                if split != 'test' and short_side([float(x) for x in v[:8]]) < MIN_SIDE:
                    n_drop += 1
                    continue
                c = CLS[v[8]]
                n_obj[c] += 1
                lines.append(' '.join([str(c)] + ['%.6f' % (float(x) / SIZE) for x in v[:8]]))
        with open(os.path.join(OUT, 'optical/labels', split, iid + '.txt'), 'w') as f:
            f.write('\n'.join(lines) + ('\n' if lines else ''))
    counts[split] = {'images': len(stems), 'bridge': n_obj[0], 'harbor': n_obj[1], 'oil_tank': n_obj[2],
                     'dropped_degenerate': n_drop}
json.dump(id_map, open(os.path.join(OUT, 'id_map.json'), 'w'))
json.dump(counts, open(os.path.join(OUT, 'counts.json'), 'w'), indent=1)
print(json.dumps(counts))
