"""SIRA training loop. Paper recipe (Table 5): Adam lr 5e-4, batch 16, 10 epochs,
MultiStepLR x0.1 (epoch 5 good / epoch 2 good+bad), wd 1e-2 detection / 1e-5 DEst."""
import json
import os
import time
import torch
from torch.utils.data import DataLoader

from ..data import RadiateSeq, collate
from rafd.engine.evaluate import evaluate

DEFAULT_WEIGHTS = {"hm": 1.0, "prehm": 1.0, "wh": 1.0, "ori": 1.0, "reg": 1.0, "dest": 1.0}


@torch.no_grad()
def eval_loss(model, loader, weights, device, max_frames=None):
    """Mean training-objective loss over the test/val loader (checkpoint selection)."""
    model.eval()
    total, n = 0.0, 0
    for imgs, targets in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.cuda.amp.autocast():
            loss, _ = model.loss(imgs, targets, weights, device)
        total += loss.item() * len(targets)
        n += len(targets)
        if max_frames and n >= max_frames:
            break
    return total / max(n, 1)


def build_loaders(cfg):
    train_ds = RadiateSeq(cfg["root"], cfg["train_split"], n_frames=cfg["n_frames"],
                          tau=cfg.get("tau", 1),
                          drop_empty=cfg.get("drop_empty_train", False))
    test_ds = RadiateSeq(cfg["root"], "test", n_frames=cfg["n_frames"],
                         tau=cfg.get("tau", 1), drop_empty=False)
    nw = cfg["num_workers"]
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=nw, collate_fn=collate, pin_memory=True,
                              drop_last=True, persistent_workers=nw > 0)
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False,
                             num_workers=nw, collate_fn=collate, pin_memory=True,
                             persistent_workers=nw > 0)
    return train_ds, test_ds, train_loader, test_loader


def param_groups(model, wd_det, wd_dest):
    dest_params = list(model.dest.parameters()) if model.dest is not None else []
    dest_ids = {id(p) for p in dest_params}
    det_params = [p for p in model.parameters() if id(p) not in dest_ids]
    groups = [{"params": det_params, "weight_decay": wd_det}]
    if dest_params:
        groups.append({"params": dest_params, "weight_decay": wd_dest})
    return groups


def train(model, cfg, device):
    os.makedirs(cfg["out_dir"], exist_ok=True)
    logf = open(os.path.join(cfg["out_dir"], "log.jsonl"), "a")
    train_ds, test_ds, train_loader, test_loader = build_loaders(cfg)
    print(f"train samples: {len(train_ds)}  test samples: {len(test_ds)}")

    model = model.to(device)
    opt = torch.optim.Adam(
        param_groups(model, cfg.get("weight_decay", 1e-2), cfg.get("weight_decay_dest", 1e-5)),
        lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt, milestones=cfg.get("lr_steps", [5]), gamma=cfg.get("lr_gamma", 0.1))
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.get("amp", True))
    weights = {**DEFAULT_WEIGHTS, **cfg.get("loss_weights", {})}

    best = -1
    step = 0
    epochs = cfg["epochs"]
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        for imgs, targets in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=cfg.get("amp", True)):
                loss, parts = model.loss(imgs, targets, weights, device)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1
            if step % cfg.get("log_every", 100) == 0:
                lr = opt.param_groups[0]["lr"]
                rec = {"ep": ep, "step": step, "loss": loss.item(), "lr": lr, **parts}
                logf.write(json.dumps(rec) + "\n"); logf.flush()
                print(f"ep{ep} step{step} loss {loss.item():.3f} " +
                      " ".join(f"{k} {v:.3f}" for k, v in parts.items()) + f" lr {lr:.2e}")
        sched.step()
        dt = time.time() - t0
        torch.save(model.state_dict(), os.path.join(cfg["out_dir"], "last.pth"))
        if (ep + 1) % cfg.get("eval_every", 1) == 0 or ep == epochs - 1:
            res = evaluate(model, test_loader, device, stride=model.stride,
                           K=cfg.get("eval_topk", 8), score_thr=cfg.get("eval_score_thr", 0.05),
                           max_frames=cfg.get("eval_max_frames"), verbose=True,
                           nms_iou=cfg.get("eval_nms_iou"))
            vl = eval_loss(model, test_loader, weights, device,
                           max_frames=cfg.get("eval_max_frames"))
            # selection: 'val_loss' = argmin val loss (no test-mAP peeking); else mAP@thr
            if cfg.get("select", "val_loss") == "val_loss":
                m = -vl
            else:
                m = res[cfg.get("select_metric", 0.5)]
            rec = {"ep": ep, "epoch_time": dt, "val_loss": vl,
                   "mAP@0.3": res[0.3], "mAP@0.5": res[0.5], "mAP@0.7": res[0.7]}
            logf.write(json.dumps(rec) + "\n"); logf.flush()
            print(f"== ep{ep} ({dt:.0f}s) val_loss {vl:.4f} mAP@0.3 {res[0.3]*100:.2f} "
                  f"mAP@0.5 {res[0.5]*100:.2f} mAP@0.7 {res[0.7]*100:.2f}", flush=True)
            if cfg.get("keep_epoch_ckpts", True):
                torch.save(model.state_dict(), os.path.join(cfg["out_dir"], f"ep{ep}.pth"))
            if m > best:
                best = m
                torch.save(model.state_dict(), os.path.join(cfg["out_dir"], "best.pth"))
    logf.close()
    return best
