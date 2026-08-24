"""Trainer — minimal train/val loop for a Detector.

Split-agnostic: takes a train Dataset and an optional val Dataset (e.g. from
`data.dataset.temporal_split`). Adam + cosine LR, optional AMP, per-epoch
train/val loss logging, and checkpoint save/load.

Multi-GPU: launched under torchrun (WORLD_SIZE > 1) the trainer runs DDP — one
process per GPU, DistributedSampler over the train set, gradient sync in
backward. Validation, logging, and checkpoints stay on rank 0; checkpoints hold
the raw (unwrapped) module, so single-GPU and DDP runs resume interchangeably.
"""
from __future__ import annotations
import os
from pathlib import Path
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from ..data.dataset import collate


def save_loss_curve(history, out_path):
    """Per-epoch train/val loss (left axis) + val AP (right axis) -> PNG. Rewritten
    every epoch so it can be watched live while training."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    epochs = range(len(history["train"]))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["train"], marker=".", label="train loss")
    if any(v is not None for v in history["val"]):
        ax.plot(epochs, history["val"], marker=".", label="val loss")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.grid(alpha=0.3); ax.legend(loc="upper right")
    metrics = history.get("val_metrics") or []
    if metrics and metrics[0]:
        ax2 = ax.twinx()
        for key in metrics[0]:
            ax2.plot(epochs, [m.get(key) for m in metrics], "--", alpha=0.7, label=key)
        ax2.set_ylabel("val AP"); ax2.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)


class Trainer:
    def __init__(self, model, train_ds, val_ds=None, *, lr=1e-3, weight_decay=0.0,
                 epochs=20, batch_size=4, num_workers=0, device=None, amp=True,
                 ckpt_dir=None, log_every=20, val_metrics_fn=None, seed=42, grad_clip=None,
                 log_fn=None, loader_spawn=False, stop_after=None):
        self.model = model
        self.seed = seed
        # stop_after: run only the first N epochs while the LR schedule still spans
        # `epochs` — for seed-variance replicas of a settled checkpoint, where capping
        # `epochs` itself would change the cosine trajectory and break comparability.
        self.stop_after = int(stop_after) if stop_after else None
        self.grad_clip = grad_clip     # optional max grad norm (None = off); AMP-safe unscale first
        self.log_fn = log_fn           # optional dict sink (e.g. wandb.log); never load-bearing
        self.loader_spawn = loader_spawn  # spawn (not fork) workers: fork segfaults with some
                                          # native cv2 builds (Alliance opencv module)
        self.train_ds, self.val_ds = train_ds, val_ds
        self.epochs, self.batch_size, self.num_workers = epochs, batch_size, num_workers
        self.log_every = log_every
        self.val_metrics_fn = val_metrics_fn  # optional model -> {name: value}, logged each epoch
        self._best_val = None                 # best.pt is the lowest-val-loss epoch so far
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.distributed = self.world > 1
        local_rank = int(os.environ.get("LOCAL_RANK", self.rank))
        if self.distributed and device is None and torch.cuda.is_available():
            device = f"cuda:{local_rank}"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.distributed:
            if not dist.is_initialized():   # backend follows the ACTUAL device (tests force cpu)
                # generous timeout: ranks 1..N idle at the epoch-end barrier for the whole
                # rank-0 validation (>10 min at production size — NCCL's default watchdog
                # SIGABRTs them at 600 s, which killed the first b32 attempts)
                from datetime import timedelta
                dist.init_process_group("nccl" if "cuda" in self.device else "gloo",
                                        timeout=timedelta(hours=3))
            if "cuda" in self.device:
                torch.cuda.set_device(local_rank)
        self.use_amp = bool(amp) and "cuda" in self.device
        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir else None
        if self.ckpt_dir and self.rank == 0:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.model.to(self.device)
        # forward through the DDP wrapper (gradient sync); save/load/val use the raw module.
        # find_unused_parameters: the flow branch can see batches with no flow supervision.
        self.train_model = (torch.nn.parallel.DistributedDataParallel(
            self.model, find_unused_parameters=True) if self.distributed else self.model)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs)
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        self.history = {"train": [], "val": [], "val_metrics": []}

    def _loader(self, dataset, shuffle):
        kwargs = {"pin_memory": "cuda" in self.device}   # faster H2D copies
        if self.num_workers > 0:
            try:                       # cv2's internal thread pool is unsafe across fork
                import cv2
                cv2.setNumThreads(0)
            except ImportError:
                pass
            kwargs["prefetch_factor"] = 4                # deeper queue rides out slow-frame spikes
            if self.loader_spawn:      # persistent: pay the spawn/import cost once, not per epoch
                kwargs.update(multiprocessing_context="spawn", persistent_workers=True)
        if self.distributed and shuffle:                 # train loader: shard across ranks
            kwargs["sampler"] = DistributedSampler(dataset, shuffle=True, seed=self.seed)
            shuffle = False
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle,
                          collate_fn=collate, num_workers=self.num_workers, **kwargs)

    def train(self, resume_from=None):
        torch.manual_seed(self.seed)   # reproducible shuffle + per-worker augmentation seeds
        torch.cuda.manual_seed_all(self.seed)
        start_epoch = 0
        if resume_from is not None:    # continue a checkpointed run: epoch = len(history)
            self.load(resume_from)
            start_epoch = len(self.history["train"])
            past_val = [v for v in self.history["val"] if v is not None]
            self._best_val = min(past_val) if past_val else None
            print(f"resumed {resume_from} -> starting at epoch {start_epoch}/{self.epochs}")
        loader = self._loader(self.train_ds, shuffle=True)
        last_epoch = min(self.epochs, self.stop_after) if self.stop_after else self.epochs
        for epoch in range(start_epoch, last_epoch):
            if isinstance(getattr(loader, "sampler", None), DistributedSampler):
                loader.sampler.set_epoch(epoch)          # fresh shard shuffle each epoch
            self.model.train()
            running_loss, num_batches = 0.0, 0
            for step, batch in enumerate(loader):
                self.optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    loss = self.train_model(batch)["loss"]
                self.scaler.scale(loss).backward()
                if self.grad_clip is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                running_loss += loss.item(); num_batches += 1
                if self.log_every and step % self.log_every == 0 and self.rank == 0:
                    print(f"  ep {epoch} it {step}/{len(loader)} loss {loss.item():.3f}")
            self.scheduler.step()
            if self.distributed:                         # exact epoch mean across ranks
                totals = torch.tensor([running_loss, float(num_batches)], device=self.device)
                dist.all_reduce(totals)
                running_loss, num_batches = float(totals[0]), int(totals[1])
            train_loss = running_loss / max(num_batches, 1)
            val_loss = (self.validate() if self.val_ds is not None and self.rank == 0
                        else None)
            self.history["train"].append(train_loss)
            self.history["val"].append(val_loss)
            metrics = (self.val_metrics_fn(self.model)
                       if self.val_metrics_fn is not None and self.rank == 0 else {})
            self.history["val_metrics"].append(metrics)
            # best-so-far = lowest val loss
            is_best = val_loss is not None and (self._best_val is None or val_loss < self._best_val)
            if is_best:
                self._best_val = val_loss
            message = (f"[epoch {epoch}] train {train_loss:.3f}"
                       + (f" | val {val_loss:.3f}" if val_loss is not None else ""))
            if metrics:
                message += " | " + "  ".join(f"{name}={value:.3f}" for name, value in metrics.items())
            if self.rank == 0:
                print(message + ("  (best)" if is_best else ""))
            if self.log_fn:  # epoch logged as a field (not a panel): stable x-axis across resumes
                payload = {"epoch": epoch, "loss/train": train_loss,
                           "lr": self.scheduler.get_last_lr()[0]}
                if val_loss is not None:
                    payload["loss/val"] = val_loss
                payload.update(metrics)   # val_metrics_fn names pass through (e.g. "ap/0.5")
                self.log_fn(payload)
            if self.ckpt_dir and self.rank == 0:
                self.save(self.ckpt_dir / f"epoch_{epoch:02d}.pt")   # snapshot every epoch

                self.save(self.ckpt_dir / "last.pt")      # always the latest
                if is_best:
                    self.save(self.ckpt_dir / "best.pt")  # lowest val loss so far
                save_loss_curve(self.history, self.ckpt_dir / "loss_curve.png")  # live, per epoch
            if self.distributed:                          # lockstep before the next epoch
                dist.barrier()
        return self.history

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        running_loss, num_batches = 0.0, 0
        for batch in self._loader(self.val_ds, shuffle=False):
            running_loss += self.model(batch)["loss"].item(); num_batches += 1
        return running_loss / max(num_batches, 1)

    def save(self, path):
        torch.save({"model": self.model.state_dict(), "opt": self.optimizer.state_dict(),
                    "sched": self.scheduler.state_dict(), "scaler": self.scaler.state_dict(),
                    "history": self.history}, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["opt"])
        self.scheduler.load_state_dict(checkpoint["sched"])
        if "scaler" in checkpoint:     # absent in pre-resume checkpoints
            self.scaler.load_state_dict(checkpoint["scaler"])
        self.history = checkpoint.get("history", self.history)
