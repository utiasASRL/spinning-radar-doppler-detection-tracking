# Reproducing the fine-tuned heads (GT v3)

Two of FT MS3D Ensemble's six detectors are PV-RCNN++ models fine-tuned from Waymo onto
Boreas: an **anchor** head and a **center** head, both at **epoch 10**. They are a
fixed input to the labelling pipeline; reproduce them once with the steps below.
Everything lives in the repo — no scratch scripts.

## Inputs
- **Init:** Waymo-pretrained PV-RCNN++ all-class checkpoints, loaded in full (no
  head surgery): `MS3D/model_zoo/waymo_pretrained/waymo_pv_rcnn_plusplus_resnet_{anchorhead,centerhead}_4f_xyzt_allcls.pth`.
- **Labels:** `boreas-objects-v1/labels_detection` (KITTI-style `.txt` per frame).
- **Configs (snapshotted, reviewable):** `configs/finetune/`
  - `boreas_gtft_v3_pv_rcnn_plusplus_{anchorhead,centerhead}_4f.yaml` — the experiment.
  - `boreas_objects_finetune_v3_dataset.yaml` — the `_BASE_CONFIG_` dataset (absolute
    `DATA_PATH`, `SHIFT_COOR [0,0,2.05]`). Place all three under
    `MS3D/tools/cfgs/target_custom/` and `.../dataset_configs/` respectively.

## Recipe (locked 2026-06-13)
Vehicle = Car ∪ Misc (merged, Waymo-style); 3-class `[Vehicle, Pedestrian, Cyclist]`,
trained on Vehicle. Standard CCW heading (= −stored phi). **No `gt_sampling`.**
`SHIFT_COOR 2.05`. World aug: flip x/y, rot ±0.785, scale 0.95–1.05.
Optimizer `adam_onecycle`, **10 epochs**, batch 2 × 3 GPUs (eff. 6), LR 2e-4,
WD 1e-3, mom 0.9, moms [0.95, 0.85], pct_start 0.1, div 10, decay [7, 9]×0.1,
grad-clip 10. Val Car mAP@0.7 at ep10: **anchor 81.06, center 80.58**.

## Run
```bash
# 1. Build the GT-annotated FT dataset (reuses the unlabelled base build's sweeps)
python -m lidar_gt.finetune build \
  --base   /raid/exi/ms3d_workdir/boreas_objects_finetune \
  --labels /raid/exi/boreas-objects-v1/labels_detection \
  --out    /raid/exi/ms3d_workdir/boreas_objects_finetune_v3

# 2. Fine-tune each head (distributed, 3 GPUs); writes checkpoint_epoch_10.pth
python -m lidar_gt.finetune train --head anchorhead \
  --ms3d-root LIDAR_Groundtruth/third_party/MS3D --python $(which python)
python -m lidar_gt.finetune train --head centerhead \
  --ms3d-root LIDAR_Groundtruth/third_party/MS3D --python $(which python)
```
Outputs land at
`MS3D/output/target_custom/boreas_gtft_v3_pv_rcnn_plusplus_{anchorhead,centerhead}_4f/gtft_v3/ckpt/checkpoint_epoch_10.pth`
— exactly the `ckpt:` paths the two FT heads use in `configs/ensemble_b.yaml`.
