"""SIRA model assembly. Variants (SPEC stages):
  tr2  : T=2, U=2, no DEst  -> TempoRadar (2 frames)
  tr4  : T=4, U=4, no DEst  -> TempoRadar extended to 4 frames (TRWA disabled, U==T)
  etr  : T=4, U=2, no DEst  -> ETR-34 (4)
  sira : T=4, U=2, + DEst   -> SIRA-34 (4)
"""
import torch
import torch.nn as nn

from .backbone import SkipResNet
from .etr import ETR, cyclic_stacks
from .heads import DetHeads, detection_loss, decode
from .dest import DEst, dest_loss, sample_map

VARIANTS = {
    "tr2": dict(n_frames=2, U=2, use_dest=False),
    "tr4": dict(n_frames=4, U=4, use_dest=False),
    "etr": dict(n_frames=4, U=2, use_dest=False),
    "sira": dict(n_frames=4, U=2, use_dest=True),
}


class SIRA(nn.Module):
    def __init__(self, depth=34, n_frames=4, U=2, C=64, K=8, d_pos=64, H1=2, H2=2,
                 L=1, patch_m=None, patch_s=None, n_heads=4, merge="max",
                 use_dest=True, pretrained=False, det_topk=8):
        super().__init__()
        self.T, self.U, self.stride, self.K = n_frames, U, 4, det_topk
        self.backbone = SkipResNet(depth, in_channels=U, out_ch=C, pretrained=pretrained)
        self.etr = ETR(C, K, n_frames, U, D=d_pos, H1=H1, H2=H2, L=L,
                       M=patch_m, S=patch_s, n_heads=n_heads, merge=merge)
        self.heads = DetHeads(C)
        self.dest = DEst(C) if use_dest else None

    def features(self, imgs):
        """imgs [B,T,1,H,W] -> (Z [B,T,C,h,w] refilled, prehm [B,T,1,h,w])."""
        B, T = imgs.shape[:2]
        assert T == self.T, (T, self.T)
        stacks = cyclic_stacks(imgs, self.U)                    # [B,T,U,H,W]
        Z = self.backbone(stacks.flatten(0, 1))
        Z = Z.view(B, T, *Z.shape[1:])
        return self.etr(Z)

    def loss(self, imgs, targets, weights, device):
        B, T = imgs.shape[:2]
        Z, prehm = self.features(imgs)
        out = self.heads(Z.flatten(0, 1))                       # every frame supervised
        # flatten order must match Z.flatten(0,1): (b,t) row-major
        boxes_bt = []
        for tg in targets:
            boxes_bt.extend(tg["boxes_t"])
        total, parts = detection_loss(out, prehm.flatten(0, 1), boxes_bt,
                                      self.stride, weights)
        if self.dest is not None:
            l_dest, n = dest_loss(self.dest, Z, targets, self.stride)
            total = total + weights.get("dest", 1.0) * l_dest
            parts["dest"] = float(l_dest) if n else 0.0
        return total, parts

    @torch.no_grad()
    def detect(self, imgs, targets=None, score_thr=0.0, K=None):
        """Current-frame detections: list(B) of {boxes,scores} (crop coords)."""
        Z, _ = self.features(imgs)
        out = self.heads(Z[:, -1])
        return decode(out, self.stride, K=K or self.K, score_thr=score_thr)

    @torch.no_grad()
    def detect_track(self, imgs, score_thr=0.0, K=None):
        """Detections + pseudo-directions for the tracker.

        Returns list(B) of {boxes, scores, dirs} where dirs is (m, T-1, 2): crop-px
        movement from frame T-1-tau to the current frame, tau = 1..T-1 (dirs[:,tau-1]).
        """
        Z, _ = self.features(imgs)
        out = self.heads(Z[:, -1])
        dets = decode(out, self.stride, K=K or self.K, score_thr=score_thr)
        B = imgs.shape[0]
        if self.dest is None:
            for d in dets:
                d["dirs"] = None
            return dets
        for b in range(B):
            m = len(dets[b]["scores"])
            if m == 0:
                dets[b]["dirs"] = torch.zeros(0, self.T - 1, 2).numpy()
                continue
            pts = torch.from_numpy(dets[b]["boxes"][:, :2] / self.stride).to(Z.device)
            dirs = []
            for tau in range(1, self.T):
                dmap = self.dest(Z[b:b + 1, -1], Z[b:b + 1, -1 - tau])
                d = sample_map(dmap, pts.unsqueeze(0).float())[0]       # [m,2] feature px
                dirs.append(d * self.stride)
            dets[b]["dirs"] = torch.stack(dirs, 1).cpu().numpy()        # [m,T-1,2]
        return dets


def build_model(cfg):
    kw = dict(VARIANTS[cfg.get("variant", "sira")])
    kw.update(depth=cfg.get("depth", 34), C=cfg.get("C", 64), K=cfg.get("K", 8),
              d_pos=cfg.get("d_pos", 64), H1=cfg.get("H1", 2), H2=cfg.get("H2", 2),
              L=cfg.get("L", 1), patch_m=cfg.get("patch_m"), patch_s=cfg.get("patch_s"),
              n_heads=cfg.get("n_heads", 4), merge=cfg.get("merge", "max"),
              pretrained=cfg.get("pretrained_backbone", False),
              det_topk=cfg.get("det_topk", 8))
    if "use_dest" in cfg:
        kw["use_dest"] = cfg["use_dest"]
    if "n_frames" in cfg:
        kw["n_frames"] = cfg["n_frames"]
    if "U" in cfg:
        kw["U"] = cfg["U"]
    return SIRA(**kw)
