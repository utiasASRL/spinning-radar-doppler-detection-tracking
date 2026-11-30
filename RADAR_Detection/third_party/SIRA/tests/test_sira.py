"""Unit tests for the SIRA reproduction. Run: pytest tests/ -q (rafd conda env)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import torch

import sira  # noqa: F401
from sira.models.etr import cyclic_stacks, frame_mask, TopK, refill, TRWA, ETR, NEG_INF
from sira.models.heads import DetHeads, encode_targets, decode, detection_loss
from sira.models.dest import DEst, dest_loss, sample_map
from sira.models.sira import SIRA
from sira.track.kf import KalmanBox
from sira.track.assoc import giou, pseudo_tracklet, forward_dirs, phi_ave
from sira.track.tracker import SiraTracker


def test_cyclic_stacks_u2():
    x = torch.arange(4).float().view(1, 4, 1, 1, 1).expand(1, 4, 1, 2, 2).clone()
    s = cyclic_stacks(x, U=2)                     # frames 0..3 oldest->newest
    assert s.shape == (1, 4, 2, 2, 2)
    # window {0,1}: Z_1 = (I1, I0), Z_0 = (I0, I1); window {2,3}: Z_3 = (I3, I2), Z_2 = (I2, I3)
    assert s[0, 1, :, 0, 0].tolist() == [1.0, 0.0]
    assert s[0, 0, :, 0, 0].tolist() == [0.0, 1.0]
    assert s[0, 3, :, 0, 0].tolist() == [3.0, 2.0]
    assert s[0, 2, :, 0, 0].tolist() == [2.0, 3.0]


def test_cyclic_stacks_u4():
    x = torch.arange(4).float().view(1, 4, 1, 1, 1).expand(1, 4, 1, 2, 2).clone()
    s = cyclic_stacks(x, U=4)
    # Z_3 (newest) = (I3, I2, I1, I0); Z_1 = (I1, I0, I3, I2) cyclic
    assert s[0, 3, :, 0, 0].tolist() == [3.0, 2.0, 1.0, 0.0]
    assert s[0, 1, :, 0, 0].tolist() == [1.0, 0.0, 3.0, 2.0]


def test_frame_mask_eq19():
    K = 3
    fid = torch.arange(2).repeat_interleave(K)
    M = frame_mask(fid, "cpu")
    # explicit Eq 19: [[I,1],[1,I]] + sigma*(blockdiag(1,1) - I)
    I = np.eye(K)
    ones = np.ones((K, K))
    first = np.block([[I, ones], [ones, I]])
    second = NEG_INF * (np.block([[ones, 0 * ones], [0 * ones, ones]]) - np.eye(2 * K))
    assert np.allclose(M.numpy(), first + second)


def test_topk_refill_roundtrip():
    torch.manual_seed(0)
    Z = torch.randn(2, 4, 8, 16, 16)
    topk = TopK(8, K=8)
    feats, coords, inds, prehm = topk(Z)
    assert feats.shape == (2, 4, 8, 8) and coords.shape == (2, 4, 8, 2)
    # gathered features match manual lookup
    b, t, k = 1, 2, 3
    x, y = int(coords[b, t, k, 0]), int(coords[b, t, k, 1])
    assert torch.allclose(feats[b, t, k], Z[b, t, :, y, x])
    # refilling the SAME features back leaves Z unchanged
    Z2 = refill(Z, feats, inds)
    assert torch.allclose(Z, Z2)


def test_trwa_reverse_regroup_identity():
    # with no attention blocks, TRWA must reduce to the identity (max over duplicates)
    trwa = TRWA(C=8, D=4, U=2, K=8, M=4, S=2, H2=0)
    H = torch.randn(2, 4, 8, 8)
    P = torch.randn(2, 4, 8, 4)
    out = trwa(H, P)
    assert torch.allclose(out, H)


def test_encode_decode_roundtrip():
    boxes = [torch.tensor([[100.0, 60.0, 20.0, 40.0, 0.5],
                           [200.0, 200.0, 16.0, 32.0, -0.3]])]
    tgt = encode_targets(boxes, 64, 4, "cpu")
    out = {"hm": (tgt["hm"] * 20 - 10), "wh": tgt["wh"], "ori": tgt["ori"], "reg": tgt["reg"]}
    dets = decode(out, stride=4, K=8, score_thr=0.5)
    got = dets[0]["boxes"][np.argsort(dets[0]["boxes"][:, 0])]
    exp = boxes[0].numpy()[np.argsort(boxes[0][:, 0].numpy())]
    assert np.allclose(got[:, :4], exp[:, :4], atol=1e-3)
    assert np.allclose(np.sin(got[:, 4] - exp[:, 4]), 0.0, atol=1e-5)


def test_detection_loss_runs():
    heads = DetHeads(8)
    feat = torch.randn(2, 8, 32, 32)
    out = heads(feat)
    boxes = [torch.tensor([[40.0, 40.0, 10.0, 20.0, 0.2]]), torch.zeros(0, 5)]
    total, parts = detection_loss(out, torch.randn(2, 1, 32, 32), boxes, 4, {})
    assert torch.isfinite(total)
    assert set(parts) == {"hm", "prehm", "wh", "ori", "reg"}


def test_dest_loss_pairing():
    torch.manual_seed(0)
    dest = DEst(8)
    Z = torch.randn(1, 2, 8, 16, 16)
    # object id 7 at frame0 (10,20), frame1 (18,20) -> d_gt_{1|0} = (8,0)/stride
    tg = {"boxes_t": [torch.tensor([[10.0, 20.0, 8.0, 8.0, 0.0]]),
                      torch.tensor([[18.0, 20.0, 8.0, 8.0, 0.0]])],
          "ids_t": [torch.tensor([7]), torch.tensor([7])]}
    loss, n = dest_loss(dest, Z, [tg], stride=4)
    assert n == 2 and torch.isfinite(loss)          # both ordered pairs
    tg2 = {"boxes_t": tg["boxes_t"], "ids_t": [torch.tensor([7]), torch.tensor([8])]}
    loss2, n2 = dest_loss(dest, Z, [tg2], stride=4)
    assert n2 == 0


def test_sample_map_exact():
    m = torch.zeros(1, 2, 8, 8)
    m[0, 0, 3, 5] = 7.0                              # (x=5, y=3)
    v = sample_map(m, torch.tensor([[[5.0, 3.0]]]))
    assert torch.allclose(v[0, 0], torch.tensor([7.0, 0.0]))


@pytest.mark.parametrize("variant,T,U,use_dest",
                         [("tr2", 2, 2, False), ("tr4", 4, 4, False),
                          ("etr", 4, 2, False), ("sira", 4, 2, True)])
def test_model_forward_backward(variant, T, U, use_dest):
    torch.manual_seed(0)
    model = SIRA(depth=18, n_frames=T, U=U, C=64, K=8, use_dest=use_dest)
    imgs = torch.rand(2, T, 1, 64, 64)
    targets = []
    for _ in range(2):
        boxes_t = [torch.tensor([[30.0, 30.0, 8.0, 16.0, 0.3]]) for _ in range(T)]
        ids_t = [torch.tensor([1]) for _ in range(T)]
        targets.append({"boxes_t": boxes_t, "ids_t": ids_t, "boxes": boxes_t[-1]})
    loss, parts = model.loss(imgs, targets, {}, "cpu")
    loss.backward()
    assert torch.isfinite(loss)
    if use_dest:
        assert "dest" in parts
    dets = model.detect(imgs, score_thr=0.0)
    assert len(dets) == 2 and dets[0]["boxes"].shape[1] == 5
    dt = model.detect_track(imgs, score_thr=0.0)
    if use_dest:
        assert dt[0]["dirs"].shape == (len(dt[0]["scores"]), T - 1, 2)


def test_giou_known_values():
    a = np.array([[10.0, 10.0, 4.0, 4.0]])
    assert np.isclose(giou(a, a)[0, 0], 1.0)
    b = np.array([[14.0, 10.0, 4.0, 4.0]])          # touching -> IoU 0, hull 8x4
    assert np.isclose(giou(a, b)[0, 0], 0.0)
    c = np.array([[100.0, 100.0, 4.0, 4.0]])
    assert giou(a, c)[0, 0] < -0.9


def test_pseudo_tracklet_and_phi():
    box = np.array([50.0, 50.0, 8.0, 16.0, 0.0])
    dirs = np.array([[2.0, 0.0], [4.0, 0.0], [6.0, 0.0]])   # constant velocity
    trk = pseudo_tracklet(box, dirs)
    assert np.allclose(trk[:, 0], [48.0, 46.0, 44.0])
    v = forward_dirs(box, trk)
    assert np.allclose(v, [[2.0, 0.0]] * 3)
    assert phi_ave(v) == 0.0
    # 90-degree turn
    v2 = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert np.isclose(phi_ave(v2), np.pi / 2)


def test_kf_constant_velocity():
    kf = KalmanBox(np.array([10.0, 10.0, 4.0, 4.0]))
    for i in range(1, 6):
        kf.predict()
        kf.update(np.array([10.0 + 2 * i, 10.0, 4.0, 4.0]))
    pred = kf.predict()
    assert abs(pred[0] - 22.0) < 0.5 and abs(pred[1] - 10.0) < 0.1


def test_tracker_id_consistency():
    trk = SiraTracker(sim="iou", det_thr=0.05, birth_thr=0.1, min_sim=-0.5)
    ids = []
    for k in range(6):
        boxes = np.array([[20.0 + 3 * k, 30.0, 8.0, 16.0, 0.0]])
        out = trk.step(k, boxes, np.array([0.9]))
        assert len(out) == 1
        ids.append(out[0][0])
    assert len(set(ids)) == 1                        # single stable id


def test_tracker_mctrack_sim():
    trk = SiraTracker(sim="mctrack", det_thr=0.05, birth_thr=0.1, min_sim=-0.5)
    ids = []
    for k in range(5):
        boxes = np.array([[20.0 + 3 * k, 30.0, 8.0, 16.0, 0.0]])
        dirs = np.tile(np.array([[3.0, 0.0], [6.0, 0.0], [9.0, 0.0]]), (1, 1, 1))
        out = trk.step(k, boxes, np.array([0.9]), dirs)
        assert len(out) == 1
        ids.append(out[0][0])
    assert len(set(ids)) == 1
