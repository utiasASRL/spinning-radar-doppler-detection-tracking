"""Geometry helpers for RADIATE radar boxes.

Coordinate conventions (locked in SPEC.md):
- Native Navtech Cartesian image: 1152x1152, 0.173611 m/pixel, radar at pixel (576, 576).
- Benchmark input: native-resolution center crop 256x256 -> pixels [448:704] in each axis.
  Radar sits at crop pixel (128, 128). Crop covers +/-22.2 m.
- An oriented box is (cx, cy, w, h, theta) in *crop-pixel* coordinates, where theta follows
  the RADIATE SDK convention: theta = deg2rad(-rotation_deg) and corners are
      corner = (cx, cy) + R(theta) @ (+/- w/2, +/- h/2),  R(theta) = [[cos,-sin],[sin,cos]].
  This reproduces the SDK gen_boundingbox() corners exactly.
"""
import numpy as np

CART_RES = 0.173611          # meters per pixel
CART_CENTER = 576.0          # radar location in full image (pixels)
FULL_SIZE = 1152
CROP_SIZE = 256
CROP_OFFSET = (FULL_SIZE - CROP_SIZE) // 2   # 448
CROP_CENTER = CROP_SIZE / 2.0                # radar at (128,128) in crop

EXCLUDED_CLASSES = ("pedestrian", "group_of_pedestrians")


def parse_box(position, rotation_deg):
    """annotations.json entry -> oriented box (cx, cy, w, h, theta) in FULL image pixels."""
    x, y, w, h = position
    cx = x + w / 2.0
    cy = y + h / 2.0
    theta = np.deg2rad(-rotation_deg)
    return np.array([cx, cy, w, h, theta], dtype=np.float64)


def box_to_corners(box):
    """(cx,cy,w,h,theta) -> (4,2) corner coords, SDK order (TL,TR,BR,BL before rotation)."""
    cx, cy, w, h, theta = box
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    local = np.array([[-w / 2, -h / 2],
                      [w / 2, -h / 2],
                      [w / 2, h / 2],
                      [-w / 2, h / 2]]).T          # (2,4)
    pts = R @ local + np.array([[cx], [cy]])
    return pts.T                                    # (4,2)


def to_crop(box):
    """Shift a full-image box into crop-pixel coordinates (in place-safe copy)."""
    b = np.array(box, dtype=np.float64).copy()
    b[0] -= CROP_OFFSET
    b[1] -= CROP_OFFSET
    return b


def center_in_crop(box, margin=0.0):
    """True if the box center lies inside the [0,CROP_SIZE) crop (crop coords)."""
    cx, cy = box[0], box[1]
    return (-margin <= cx < CROP_SIZE + margin) and (-margin <= cy < CROP_SIZE + margin)


def load_boxes(annotation, frame_idx):
    """Return list of in-crop oriented boxes (crop coords) for one frame.

    `annotation` is the parsed annotations.json (list of tracks). Excludes pedestrians.
    """
    boxes = []
    for track in annotation:
        cls = track.get("class_name")
        if cls in EXCLUDED_CLASSES:
            continue
        bb = track["bboxes"][frame_idx]
        if not bb:
            continue
        full = parse_box(bb["position"], bb["rotation"])
        crop = to_crop(full)
        if center_in_crop(crop):
            boxes.append(crop)
    if boxes:
        return np.stack(boxes).astype(np.float32)
    return np.zeros((0, 5), dtype=np.float32)


def load_flow_pairs(annotation, frame_idx, prev_idx):
    """(M,4) [cx_t, cy_t, cx_prev, cy_prev] in crop coords for non-pedestrian tracks present in
    BOTH frames with current-frame center in the crop. GT object flow = prev - current."""
    pairs = []
    for track in annotation:
        if track.get("class_name") in EXCLUDED_CLASSES:
            continue
        bbs = track["bboxes"]
        if not (0 <= prev_idx < len(bbs)):
            continue
        bb_t, bb_p = bbs[frame_idx], bbs[prev_idx]
        if not bb_t or not bb_p:
            continue
        cur = to_crop(parse_box(bb_t["position"], bb_t["rotation"]))
        if not center_in_crop(cur):
            continue
        prev = to_crop(parse_box(bb_p["position"], bb_p["rotation"]))
        pairs.append([cur[0], cur[1], prev[0], prev[1]])
    if pairs:
        return np.array(pairs, dtype=np.float32)
    return np.zeros((0, 4), dtype=np.float32)
