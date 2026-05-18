"""Model-agnostic evaluation of 3D detection/tracking pipelines against
boreas-objects-v1 ground truth.

All adapters normalise into one common per-frame schema:
    {frame_id_str: {
        'boxes':     (N, 7) float32 [x, y, z, dx, dy, dz, yaw]  lidar frame
        'scores':    (N,)   float32
        'classes':   (N,)   object   one of {'Car','Pedestrian','Cyclist','Misc'}
        'track_ids': (N,)   int64    -1 if no tracker
    }}
"""
