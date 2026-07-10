# Patches

`ms3d.patch` — MS3D source edits: just the unavoidable hardcoded `/MS3D/` Docker
paths repointed to this checkout + the fine-tuning validation-loss hook; 8 source
files, no config YAMLs.

`mctrack.patch` — one upstream bug fix in MCTrack's offline post-processing
(`tracker/trajectory.py::Trajectory.filtering`): a track whose first in-window box
is an interpolated/fake one (a leading gap at birth) left `start_xyz_lwh_yaw = None`,
so the gap-interpolation `end - start` crashed with `TypeError: ... 'float' and
'NoneType'`. The fix guards that branch — a leading gap has no past anchor to
interpolate from, so it is skipped rather than crashing. One file, logic unchanged
otherwise.

Apply / setup instructions and the install-path caveat live in
[`../LIDAR_Groundtruth/third_party/README.md`](../LIDAR_Groundtruth/third_party/README.md).

All run configuration (ps_config, dataset config, ensemble detection list) is
**generated at runtime** by `lidar_gt` into `runs/` — it is never patched into MS3D.
