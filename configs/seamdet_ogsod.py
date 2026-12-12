# SEAMDet on OGSOD-2.0. Run from the SEAMDet repository root.
custom_imports = dict(imports=['projects.LSKNet.lsknet', 'seamdet'], allow_failed_imports=False)
default_scope = 'mmrotate'

data_root = 'data/OGSOD-2.0/'
img_size = 256
num_classes = 3
max_epochs = 50
pretrained = 'weights/lsk_s_backbone_in4.pth'   # tools/make_in4.py on the ImageNet LSKNet-S backbone
angle_version = 'le90'
metainfo = dict(classes=('bridge', 'harbor', 'oil_tank'))

# ---------------- model ----------------
model = dict(
    type='mmdet.FasterRCNN',
    data_preprocessor=dict(
        type='M4SARDataPreprocessor',
        mean=[123.675, 116.28, 103.53, 114.495],       # optical R, G, B, SAR
        std=[58.395, 57.12, 57.375, 57.609],
        bgr_to_rgb=False,
        boxtype2tensor=False,
        pad_size_divisor=32),
    backbone=dict(
        type='SEAMDetLSKNet',
        in_chans=4,
        embed_dims=[64, 128, 320, 512],
        depths=[2, 2, 4, 2],
        drop_rate=0.1,
        drop_path_rate=0.1,
        norm_cfg=dict(type='BN', requires_grad=True),
        init_cfg=dict(type='Pretrained', checkpoint=pretrained),
        sar_stages=3,              # SAR stream: copy of host stages 1-3 on the SAR channel
        ssf_stages=(0, 1, 2),      # SSF at the end of stages 1-3
        adapters=True,             # blockwise adapters
        adapter_rank=16),
    neck=dict(type='mmdet.FPN', in_channels=[64, 128, 320, 512], out_channels=256, num_outs=5),
    rpn_head=dict(
        type='FastOrientedRPNHead',
        in_channels=256,
        feat_channels=256,
        anchor_generator=dict(
            type='mmdet.AnchorGenerator', scales=[2, 8], ratios=[0.5, 1.0, 2.0], strides=[4, 8, 16, 32, 64],
            use_box_type=True),                       # MAC: multi-scale anchor coverage
        bbox_coder=dict(
            type='MidpointOffsetCoder', angle_version=angle_version,
            target_means=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], target_stds=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5]),
        loss_cls=dict(type='mmdet.CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
        loss_bbox=dict(type='mmdet.SmoothL1Loss', beta=0.1111111111111111, loss_weight=1.0)),
    roi_head=dict(
        type='mmdet.CascadeRoIHead',                  # RCR: two-stage rotated cascade refinement
        num_stages=2,
        stage_loss_weights=[1.0, 0.5],
        bbox_roi_extractor=[
            dict(type='RotatedSingleRoIExtractor',
                 roi_layer=dict(type='RoIAlignRotated', out_size=7, sample_num=2, clockwise=True),
                 out_channels=256, featmap_strides=[4, 8, 16, 32]) for _ in range(2)],
        bbox_head=[
            dict(type='mmdet.Shared2FCBBoxHead', in_channels=256, fc_out_channels=1024, roi_feat_size=7,
                 num_classes=num_classes, reg_class_agnostic=True, predict_box_type='rbox',
                 bbox_coder=dict(type='DeltaXYWHTRBBoxCoder', angle_version=angle_version, norm_factor=None,
                                 edge_swap=True, proj_xy=True, target_means=(0.0, 0.0, 0.0, 0.0, 0.0),
                                 target_stds=(0.1, 0.1, 0.2, 0.2, 0.1), use_box_type=True),
                 cls_predictor_cfg=dict(type='mmdet.Linear'), reg_predictor_cfg=dict(type='mmdet.Linear'),
                 loss_cls=dict(type='mmdet.CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
                 loss_bbox=dict(type='mmdet.SmoothL1Loss', beta=1.0, loss_weight=1.0)),
            dict(type='mmdet.Shared2FCBBoxHead', in_channels=256, fc_out_channels=1024, roi_feat_size=7,
                 num_classes=num_classes, reg_class_agnostic=True, predict_box_type='rbox',
                 bbox_coder=dict(type='DeltaXYWHTRBBoxCoder', angle_version=angle_version, norm_factor=None,
                                 edge_swap=True, proj_xy=True, target_means=(0.0, 0.0, 0.0, 0.0, 0.0),
                                 target_stds=(0.05, 0.05, 0.1, 0.1, 0.05)),
                 cls_predictor_cfg=dict(type='mmdet.Linear'), reg_predictor_cfg=dict(type='mmdet.Linear'),
                 loss_cls=dict(type='mmdet.CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
                 loss_bbox=dict(type='mmdet.SmoothL1Loss', beta=1.0, loss_weight=1.0)),
        ]),
    train_cfg=dict(
        rpn=dict(
            assigner=dict(type='mmdet.MaxIoUAssigner', pos_iou_thr=0.7, neg_iou_thr=0.3, min_pos_iou=0.3,
                          match_low_quality=True, ignore_iof_thr=-1,
                          iou_calculator=dict(type='RBbox2HBboxOverlaps2D')),
            sampler=dict(type='mmdet.RandomSampler', num=256, pos_fraction=0.5, neg_pos_ub=-1,
                         add_gt_as_proposals=False),
            allowed_border=0, pos_weight=-1, debug=False),
        rpn_proposal=dict(nms_pre=2000, max_per_img=2000, nms=dict(type='nms', iou_threshold=0.8), min_bbox_size=0),
        rcnn=[
            dict(assigner=dict(type='mmdet.MaxIoUAssigner', pos_iou_thr=0.5, neg_iou_thr=0.5, min_pos_iou=0.5,
                               match_low_quality=False, ignore_iof_thr=-1,
                               iou_calculator=dict(type='RBboxOverlaps2D')),
                 sampler=dict(type='mmdet.RandomSampler', num=512, pos_fraction=0.25, neg_pos_ub=-1,
                              add_gt_as_proposals=True),
                 pos_weight=-1, debug=False),
            dict(assigner=dict(type='mmdet.MaxIoUAssigner', pos_iou_thr=0.6, neg_iou_thr=0.6, min_pos_iou=0.6,
                               match_low_quality=False, ignore_iof_thr=-1,
                               iou_calculator=dict(type='RBboxOverlaps2D')),
                 sampler=dict(type='mmdet.RandomSampler', num=512, pos_fraction=0.25, neg_pos_ub=-1,
                              add_gt_as_proposals=True),
                 pos_weight=-1, debug=False),
        ]),
    test_cfg=dict(
        rpn=dict(nms_pre=2000, max_per_img=500, nms=dict(type='nms', iou_threshold=0.8), min_bbox_size=0),
        rcnn=dict(nms_pre=2000, min_bbox_size=0, score_thr=0.001, nms=dict(type='nms_rotated', iou_threshold=0.5),
                  max_per_img=300)))

# ---------------- data ----------------
train_pipeline = [
    dict(type='LoadM4SARImage'),
    dict(type='mmdet.LoadAnnotations', with_bbox=True, box_type='qbox'),
    dict(type='ConvertBoxType', box_type_mapping=dict(gt_bboxes='rbox')),
    dict(type='mmdet.Resize', scale=(img_size, img_size), keep_ratio=True),
    dict(type='mmdet.RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='mmdet.RandomFlip', prob=0.5, direction='vertical'),
    dict(type='mmdet.PackDetInputs'),
]
test_pipeline = [
    dict(type='LoadM4SARImage'),
    dict(type='mmdet.Resize', scale=(img_size, img_size), keep_ratio=True),
    dict(type='mmdet.PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor')),
]
train_dataloader = dict(
    batch_size=16,
    num_workers=12,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=None,
    dataset=dict(type='M4SARDataset', data_root=data_root, split='train', img_size=img_size, metainfo=metainfo,
                 filter_cfg=dict(filter_empty_gt=True), pipeline=train_pipeline))
test_dataloader = dict(
    batch_size=8,
    num_workers=8,
    persistent_workers=False,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='M4SARDataset', data_root=data_root, split='test', img_size=img_size, metainfo=metainfo, test_mode=True,
                 pipeline=test_pipeline))
test_evaluator = dict(type='M4SARDumpMetric', outfile='predictions_test.json')
val_dataloader = None
val_evaluator = None
val_cfg = None

# ---------------- schedule ----------------
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1000)
test_cfg = dict(type='TestLoop')
optim_wrapper = dict(
    type='AmpOptimWrapper',
    loss_scale='dynamic',
    optimizer=dict(type='AdamW', lr=2e-4, betas=(0.9, 0.999), weight_decay=0.05),
    paramwise_cfg=dict(norm_decay_mult=0.0, bias_decay_mult=0.0),
    clip_grad=dict(max_norm=10, norm_type=2))
param_scheduler = [
    dict(type='LinearLR', start_factor=1e-4, by_epoch=False, begin=0, end=3508),
    dict(type='CosineAnnealingLR', eta_min_ratio=0.01, by_epoch=True, begin=0, end=max_epochs),
]
auto_scale_lr = dict(enable=False, base_batch_size=16)

# ---------------- runtime ----------------
custom_hooks = [dict(type='EMAHook', ema_type='mmdet.ExpMomentumEMA', momentum=0.0002, gamma=2000,
                     update_buffers=True, priority=49)]
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=200),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=5, max_keep_ckpts=1, save_last=True),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='mmdet.DetVisualizationHook'))
env_cfg = dict(cudnn_benchmark=False, mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
               dist_cfg=dict(backend='nccl'))
vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(type='RotLocalVisualizer', vis_backends=vis_backends, name='visualizer')
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)
log_level = 'INFO'
load_from = None
resume = False
randomness = dict(seed=0)
backend_args = None
