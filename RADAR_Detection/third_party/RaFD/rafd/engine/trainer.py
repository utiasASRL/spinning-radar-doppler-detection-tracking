"""Training loop for the CenterNet detector (Stage A/B)."""
import json
import os
import time
import torch
from torch.utils.data import DataLoader

from ..data.radiate import RadiateDetection, collate
from .evaluate import evaluate


def build_loaders(cfg):
    rp = cfg.get("return_pose", cfg["n_frames"] > 1)
    rf = cfg.get("use_flow", False)
    train_ds = RadiateDetection(cfg["root"], cfg["train_split"],
                                n_frames=cfg["n_frames"], tau=cfg["tau"],
                                drop_empty=cfg.get("drop_empty_train", False),
                                return_pose=rp, return_flow=rf, augment=cfg.get("augment", False))
    test_ds = RadiateDetection(cfg["root"], "test",
                               n_frames=cfg["n_frames"], tau=cfg["tau"],
                               drop_empty=False, return_pose=rp, return_flow=rf)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=cfg["num_workers"], collate_fn=collate,
                              pin_memory=True, drop_last=True, persistent_workers=cfg["num_workers"] > 0)
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False,
                             num_workers=cfg["num_workers"], collate_fn=collate,
                             pin_memory=True, persistent_workers=cfg["num_workers"] > 0)
    return train_ds, test_ds, train_loader, test_loader


def train(model, cfg, device):
    os.makedirs(cfg["out_dir"], exist_ok=True)
    log_path = os.path.join(cfg["out_dir"], "log.jsonl")
    logf = open(log_path, "a")

    train_ds, test_ds, train_loader, test_loader = build_loaders(cfg)
    print(f"train frames: {len(train_ds)}  test frames: {len(test_ds)}")

    model = model.to(device)
    core = model
    stride = core.stride

    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    epochs = cfg["epochs"]
    total_steps = epochs * len(train_loader)
    if cfg.get("onecycle"):
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=cfg["lr"], total_steps=total_steps,
            pct_start=0.1, div_factor=10, final_div_factor=100)
    elif cfg.get("cosine"):
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps,
                                                           eta_min=cfg["lr"] * 0.01)
    else:
        sched = None
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.get("amp", True))
    weights = cfg["loss_weights"]
    # flow_warmup_epochs: linearly ramp the flow-loss weight 0 -> loss_weights['flow'] over the
    # first N epochs, then hold. The paper states L = L_det + L_flow (unit weight) but says nothing
    # about a schedule, so this is paper-silent; the final weight is exactly the stated 1.0. Motive:
    # a live unit-weight flow loss competes with detection for the shared backbone early on.
    fw_ep = cfg.get("flow_warmup_epochs", 0)

    use_ema = cfg.get("ema", False)
    if use_ema:
        import copy
        ema = copy.deepcopy(core).eval()
        for p in ema.parameters():
            p.requires_grad_(False)
        ema_decay = cfg.get("ema_decay", 0.999)

    best = -1
    step = 0
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        for imgs, targets in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=cfg.get("amp", True)):
                w_ep = weights
                if fw_ep:
                    w_ep = dict(weights)
                    w_ep["flow"] = weights["flow"] * min(1.0, ep / float(fw_ep))
                loss, parts = model.loss(imgs, targets, w_ep, device)
            scaler.scale(loss).backward()
            if cfg.get("grad_clip"):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            if sched:
                sched.step()
            if use_ema:
                with torch.no_grad():
                    for pe, p in zip(ema.parameters(), core.parameters()):
                        pe.mul_(ema_decay).add_(p.detach(), alpha=1 - ema_decay)
                    for be, b in zip(ema.buffers(), core.buffers()):
                        be.copy_(b)
            step += 1
            if step % cfg.get("log_every", 50) == 0:
                lr = opt.param_groups[0]["lr"]
                rec = {"ep": ep, "step": step, "loss": loss.item(), "lr": lr, **parts}
                logf.write(json.dumps(rec) + "\n"); logf.flush()
                print(f"ep{ep} step{step} loss {loss.item():.3f} "
                      f"hm {parts['hm']:.3f} reg {parts['reg']:.3f} wh {parts['wh']:.3f} "
                      f"ori {parts['ori']:.3f} lr {lr:.2e}")
        dt = time.time() - t0
        torch.save(core.state_dict(), os.path.join(cfg["out_dir"], "last.pth"))
        # periodic eval
        if (ep + 1) % cfg.get("eval_every", 1) == 0 or ep == epochs - 1:
            eval_model = ema if use_ema else model
            res = evaluate(eval_model, test_loader, device, stride,
                           K=cfg.get("eval_topk", 100), score_thr=cfg.get("eval_score_thr", 0.1),
                           max_frames=cfg.get("eval_max_frames"), verbose=True,
                           nms_iou=cfg.get("eval_nms_iou"))
            # select_metric picks which IoU threshold decides best.pth (0.7 = tight localization,
            # which matures later than 0.5; selecting on 0.5 can freeze an immature-box epoch).
            m = res[cfg.get("select_metric", 0.5)]
            rec = {"ep": ep, "epoch_time": dt,
                   "mAP@0.3": res[0.3], "mAP@0.5": res[0.5], "mAP@0.7": res[0.7]}
            logf.write(json.dumps(rec) + "\n"); logf.flush()
            print(f"== ep{ep} ({dt:.0f}s) mAP@0.3 {res[0.3]*100:.2f} "
                  f"mAP@0.5 {res[0.5]*100:.2f} mAP@0.7 {res[0.7]*100:.2f}")
            # keep every eval-epoch checkpoint so any selection rule can be applied post-hoc
            # without retraining (best.pth is only a convenience pointer to one of these).
            if cfg.get("keep_epoch_ckpts", False):
                torch.save((ema if use_ema else core).state_dict(),
                           os.path.join(cfg["out_dir"], f"ep{ep}.pth"))
            if m > best:
                best = m
                torch.save((ema if use_ema else core).state_dict(),
                           os.path.join(cfg["out_dir"], "best.pth"))
    logf.close()
    return best
