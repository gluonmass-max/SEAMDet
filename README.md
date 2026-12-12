# SEAMDet

SEAMDet detects objects with oriented bounding boxes in co-registered optical and synthetic aperture radar (SAR) images. It stacks RGB and SAR into a four-channel input for LSKNet-S. A separate SAR stream exchanges features with the backbone, and a rotated cascade refines the proposed boxes.

[Setup](#setup) · [Data](#data) · [Training](#training) · [Testing](#testing) · [Evaluation](#evaluation)

## Setup

Run the commands from the SEAMDet root after cloning. [train.py](train.py) and [test.py](test.py) forward arguments to the [ai4rs](https://github.com/wokaikaixinxin/ai4rs/tree/9aedabc228d86c15b73429e932251192c34c9742) checkout in `./ai4rs`. That checkout provides MMRotate, LSKNet and the training and testing loops. Keep it at the revision below.

```bash
git clone https://github.com/gluonmass-max/SEAMDet.git
cd SEAMDet
git clone https://github.com/wokaikaixinxin/ai4rs.git ai4rs
git -C ai4rs checkout --detach 9aedabc228d86c15b73429e932251192c34c9742
```

The following installation example targets Linux x86-64 and a GPU supported by the CUDA 12.1 wheels. If your GPU needs a newer runtime, use a matching [PyTorch](https://pytorch.org/get-started/previous-versions/) and [MMCV](https://mmcv.readthedocs.io/en/latest/get_started/installation.html) build with CUDA operators. The ai4rs module registry also imports MMSegmentation.

```bash
conda create -n seamdet python=3.10 -y
conda activate seamdet
python -m pip install torch==2.1.0 torchvision==0.16.0 \
    --index-url https://download.pytorch.org/whl/cu121
python -m pip install mmcv==2.1.0 --only-binary=mmcv \
    -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1.0/index.html \
    -r requirements.txt -r ai4rs/requirements/runtime.txt
python -c "import torch; from mmcv.ops import RoIAlignRotated, nms_rotated; assert torch.cuda.is_available()"
python train.py --help
python test.py --help
```

## Data

Obtain the images and annotations from the dataset providers. Choose one configuration and use its matching data directory and image size throughout training, testing and evaluation.

| Dataset | Configuration | Data directory | Image size |
| --- | --- | --- | --- |
| [M4-SAR](https://github.com/wchao0601/M4-SAR) | [seamdet_m4sar.py](configs/seamdet_m4sar.py) | `data/M4-SAR` | 512 × 512 |
| [OGSOD-2.0](https://github.com/wchao0601/GaLD) | [seamdet_ogsod.py](configs/seamdet_ogsod.py) | `data/OGSOD-2.0` | 256 × 256 |

Each optical image needs a spatially aligned SAR image with the same filename. Under each data directory, use these paths for the `train` and `test` splits.

```text
optical/images/<split>/<id>.png
sar/images/<split>/<id>.png
optical/labels/<split>/<id>.txt
```

The loader reads RGB and the first SAR channel. Each label row contains a zero-based class ID followed by four corners in perimeter order, with coordinates normalized to the image dimensions.

```text
class_id x1 y1 x2 y2 x3 y3 x4 y4
```

For M4-SAR, keep the original layout and class order (`bridge`, `harbor`, `oil_tank`, `playground`, `airport`, `wind_turbine`). The image extension may differ from the example. Keep an empty label file for each test image without objects.

For the GaLD release of OGSOD-2.0, place the raw `rgb/` and `sar/` directories under `data/OGSOD-raw/`. The converter reads PNG pairs and DOTA annotations from `rgb/<split>/labelTxt/` for `train`, `val` and `test`. It maps `storage_tank` to `oil_tank` and creates symbolic links to the original images. Keep the raw files in place.

```bash
python tools/make_ogsod.py data/OGSOD-raw data/OGSOD-2.0
```

## Training

Download the ImageNet-pretrained LSKNet-S backbone and extend the input convolution. The additional channel starts with the mean of the three RGB filters.

```bash
mkdir -p weights
curl -fL https://download.openmmlab.com/mmrotate/v1.0/lsknet/backbones/lsk_s_backbone-e9d2e551.pth \
    -o weights/lsk_s_backbone-e9d2e551.pth
python tools/make_in4.py weights/lsk_s_backbone-e9d2e551.pth weights/lsk_s_backbone_in4.pth
```

Select **one** block. Reuse the same variables for testing and evaluation, or run the block again in a new shell.

**M4-SAR**

```bash
CFG=configs/seamdet_m4sar.py
RUN=work_dirs/seamdet_m4sar
LABELS=data/M4-SAR/optical/labels/test
SIZE=512
```

**OGSOD-2.0**

```bash
CFG=configs/seamdet_ogsod.py
RUN=work_dirs/seamdet_ogsod
LABELS=data/OGSOD-2.0/optical/labels/test
SIZE=256
```

Train the detector in a single run. The SAR stream initializes from the backbone. The configuration saves checkpoints under `$RUN` and leaves validation disabled.

```bash
python train.py "$CFG" --work-dir "$RUN"
```

Append `--resume` to continue the latest checkpoint in the same directory. To reduce memory use, append `--cfg-options train_dataloader.batch_size=2` and adjust the optimizer settings as needed.

## Testing

Use a trained detector checkpoint for the selected dataset. MMEngine records its latest checkpoint path in `last_checkpoint`. You can also set `CKPT` directly to a compatible detector checkpoint.

```bash
CKPT="$(cat "$RUN/last_checkpoint")"
python test.py "$CFG" "$CKPT" --work-dir "$RUN/test" \
    --cfg-options "test_evaluator.outfile=$RUN/predictions.json"
```

Each detection in `predictions.json` contains the image ID, zero-based category ID, confidence score and four polygon corners in original image pixels. The field names are `image_id`, `category_id`, `score` and `poly`.

## Evaluation

Both evaluators score all images with label files in `$LABELS` by default. To also score your own groups, pass `--subsets` with a JSON file mapping group names to lists of image IDs.

**Polygon IoU** compares the predicted polygons with the annotated quadrilaterals. The report includes per-class and size-specific average precision. A null value indicates that the corresponding group has no ground-truth objects.

```bash
python tools/eval_unified.py --pred "$RUN/predictions.json" \
    --labels "$LABELS" --size "$SIZE" --out "$RUN/polygon.json"
```

**ProbIoU** uses Ultralytics matching and average precision for rotated rectangles. Install the optional dependency below or set `M4SAR_CODE` to a local M4-SAR checkout containing Ultralytics.

```bash
python -m pip install -c requirements.txt ultralytics==8.3.8
python tools/eval_official.py --pred "$RUN/predictions.json" \
    --labels "$LABELS" --size "$SIZE" --out "$RUN/probiou.json"
```

## Credits and license

SEAMDet builds on [ai4rs](https://github.com/wokaikaixinxin/ai4rs), [MMRotate](https://github.com/open-mmlab/mmrotate), [MMDetection](https://github.com/open-mmlab/mmdetection) and [LSKNet](https://github.com/zcablii/LSKNet). The blockwise adapters follow StitchFusion.

The SEAMDet code is available under the [MIT License](LICENSE). External code, datasets and pretrained weights retain their respective licenses.
