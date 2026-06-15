# Patches

`ms3d.patch` — the only vendored-library modification. It carries just the
unavoidable MS3D source edits (hardcoded `/MS3D/` Docker paths repointed to this
checkout + the fine-tuning validation-loss hook); 8 source files, no config YAMLs.

Apply / setup instructions and the install-path caveat live in
[`../LIDAR_Groundtruth/third_party/README.md`](../LIDAR_Groundtruth/third_party/README.md).

All run configuration (ps_config, dataset config, ensemble detection list) is
**generated at runtime** by `lidar_gt` into `runs/` — it is never patched into MS3D.
