"""MCTrack association similarities (SIRA Eq 11-13): pseudo-tracklets from DEst
directions, C^tracklet (pseudo-tracklet vs stored track observations) and C^angle
(detection vs phi_ave-rotated KF prediction). GIoU on axis-aligned (cx,cy,w,h) boxes."""
import numpy as np


def giou(a, b):
    """a (n,4), b (m,4) center-format -> (n,m) GIoU in [-1, 1]."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    ax1, ay1 = a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2
    ax2, ay2 = a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2
    bx1, by1 = b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2
    bx2, by2 = b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    ix1 = np.maximum(ax1[:, None], bx1[None])
    iy1 = np.maximum(ay1[:, None], by1[None])
    ix2 = np.minimum(ax2[:, None], bx2[None])
    iy2 = np.minimum(ay2[:, None], by2[None])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] * a[:, 3])[:, None]
    area_b = (b[:, 2] * b[:, 3])[None]
    union = area_a + area_b - inter
    cx1 = np.minimum(ax1[:, None], bx1[None])
    cy1 = np.minimum(ay1[:, None], by1[None])
    cx2 = np.maximum(ax2[:, None], bx2[None])
    cy2 = np.maximum(ay2[:, None], by2[None])
    hull = np.clip(cx2 - cx1, 0, None) * np.clip(cy2 - cy1, 0, None)
    iou = inter / np.clip(union, 1e-9, None)
    return iou - (hull - union) / np.clip(hull, 1e-9, None)


def pseudo_tracklet(box, dirs):
    """Detection box (5,) + dirs (T-1,2) crop-px movement from frame T-tau to T
    -> estimated past boxes z_hat_{T-tau} (T-1,4), tau = 1..T-1 (index tau-1)."""
    out = np.tile(box[:4], (len(dirs), 1))
    out[:, :2] = box[:2] - dirs
    return out


def forward_dirs(box, tracklet):
    """v_hat: consecutive forward directions along [z_hat_{T-(T-1)}, ..., z_hat_{T-1}, z_T]."""
    centers = np.vstack([tracklet[::-1, :2], box[:2][None]])   # oldest -> current
    return np.diff(centers, axis=0)                            # (T-1, 2)


def phi_ave(v):
    """Mean signed angle between consecutive forward directions (Eq: phi_ave)."""
    if len(v) < 2:
        return 0.0
    angs = []
    for i in range(len(v) - 1):
        a, b = v[i + 1], v[i]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-6 or nb < 1e-6:
            continue
        angs.append(np.arctan2(np.cross(b, a), np.dot(b, a)))
    return float(np.mean(angs)) if angs else 0.0


def c_tracklet(track, det_box, dirs, frame_idx):
    """Mean GIoU between the track's stored per-frame observations and the detection's
    pseudo-tracklet; missing frames are skipped (renormalized). -1 when no overlap."""
    trk = pseudo_tracklet(det_box, dirs)
    vals = []
    for tau in range(1, len(dirs) + 1):
        obs = track.obs.get(frame_idx - tau)
        if obs is None:
            continue
        vals.append(giou(obs[None, :4], trk[tau - 1][None])[0, 0])
    return float(np.mean(vals)) if vals else -1.0


def c_angle(track, det_box, dirs):
    """GIoU between the detection and the KF prediction rotated by the detection's
    phi_ave about the track's last updated position."""
    pred = track.predicted                                     # (4,) after predict()
    last = track.last_center                                   # (2,)
    phi = phi_ave(forward_dirs(det_box, pseudo_tracklet(det_box, dirs)))
    c, s = np.cos(phi), np.sin(phi)
    R = np.array([[c, -s], [s, c]])
    p_rot = R @ (pred[:2] - last) + last
    rot_box = np.array([p_rot[0], p_rot[1], pred[2], pred[3]])
    return giou(det_box[None, :4], rot_box[None])[0, 0]


def similarity_matrix(tracks, boxes, dirs, frame_idx, mode="mctrack", lam=0.5):
    """(n_tracks, n_dets) similarity. mode 'iou': GIoU(det, KF prediction) only."""
    n, m = len(tracks), len(boxes)
    S = np.full((n, m), -1.0)
    if n == 0 or m == 0:
        return S
    preds = np.stack([t.predicted for t in tracks])
    if mode == "iou":
        return giou(preds, boxes[:, :4]).reshape(n, m)
    for i, t in enumerate(tracks):
        for j in range(m):
            d = dirs[j] if dirs is not None else None
            if d is None:
                S[i, j] = giou(preds[i][None], boxes[j][None, :4])[0, 0]
                continue
            ca = c_angle(t, boxes[j], d)
            ct = c_tracklet(t, boxes[j], d, frame_idx)
            S[i, j] = lam * ca + (1 - lam) * ct
    return S
