# Leaderboard (pyboreas 3D mAP @ IoU 0.7, Car; py-motmetrics tracking)

## Apples-to-apples: detection mAP on the 96 common test frames

| model | mAP@0.7 |
|---|---|
| center_pvrcnn_mc | 60.2 |
| FT_pvrcnn_anchor | 59.9 |
| ms3d_pvrcnn321 | 35.0 |
| ms3d_persrc | 34.9 |
| ms3d_plus_voxel321 | 33.8 |

## Dense coverage (full 749 test frames): detection + tracking (+SimpleTrack sweep)

| model | frames | mAP@0.7 | MOTA | IDF1 | IDsw |
|---|---|---|---|---|---|
| FT_pvrcnn_anchor | 749 | 78.6 | 0.61 | 0.53 | 1962 |
| center_pvrcnn_mc | 749 | 79.2 | 0.69 | 0.67 | 555 |
| ms3d_persrc | 749 | 44.8 | 0.52 | 0.59 | 466 |

Note: ms3d_plus_voxel321 & ms3d_pvrcnn321 final_ps_dicts cover only 96 of 749 test frames (generated on a 952-frame sampled subset), so they appear only in the common-frame table.
