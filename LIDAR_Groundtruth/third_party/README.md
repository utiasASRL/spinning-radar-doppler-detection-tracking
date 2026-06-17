# Third-party (vendored) dependencies

These repos are large and gitignored; reproduce them by cloning at the pinned
commit and applying our patch. Only two are needed for the FT MS3D Ensemble pipeline:

| repo     | role                                                              | env        |
|----------|-------------------------------------------------------------------|------------|
| MS3D     | detection (OpenPCDet `pcdet`) + KBF fusion + SimpleTrack + refine | `ms3d`     |
| pyboreas | Boreas data loading, box geometry/projection, KITTI-style 3D mAP  | `ms3d`     |

`lidar_gt` itself runs in the `ms3d` conda env (it imports `pyboreas` and shells
out to MS3D's tools with the same interpreter — `ms3d.python` in the config).

## MS3D
- Upstream: https://github.com/darrenjkt/MS3D — commit `ffed761`.
- Clone into `LIDAR_Groundtruth/third_party/MS3D`, then:
  ```bash
  git -C LIDAR_Groundtruth/third_party/MS3D apply ../../../patches/ms3d.patch
  pip install -e LIDAR_Groundtruth/third_party/MS3D   # into the ms3d env
  ```
- **What the patch contains (and only this):** the unavoidable source edits where
  MS3D hardcodes its Docker install path `/MS3D/...`, repointed to this checkout,
  plus the per-epoch validation-loss hook in `train_utils.py` used when fine-tuning
  the two Waymo heads. It touches 8 source files — no config YAMLs. All run config
  (ps_config, dataset config, ensemble list) is **generated at runtime** by
  `lidar_gt` into `runs/`, never patched in.
- **Install-path note:** the patch hardcodes this machine's absolute path. On a
  different checkout, retarget it first:
  ```bash
  sed -i "s#/home/exi/Desktop/Eric_X_UTIAS_2026#$(pwd)#g" patches/ms3d.patch
  ```
- **Weights + data the pipeline expects** (created once, all symlinks — never edits):
  - `MS3D/model_zoo/{waymo,lyft,nuscenes}_pretrained/*.pth` → `LIDAR_Groundtruth/weights/ms3d/*`
  - `MS3D/data/<seq_name>` → the `/raid` dataset workdir (created by `lidar_gt build`)
  - `MS3D/output/target_custom/boreas_gtft_v3_*/.../checkpoint_epoch_10.pth` — the
    two fine-tuned heads (produced by the fine-tuning run; see the main README).

## pyboreas
- Upstream: https://github.com/utiasASRL/pyboreas.
  ```bash
  git clone https://github.com/utiasASRL/pyboreas LIDAR_Groundtruth/third_party/pyboreas
  pip install -e LIDAR_Groundtruth/third_party/pyboreas   # into the ms3d env
  ```

> mmdetection3d and DetZero were used by earlier model variants and are **not**
> part of the FT MS3D Ensemble; they are kept only on the `model_zoo` branch.
