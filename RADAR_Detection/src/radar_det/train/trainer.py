"""Trainer — minimal train/val loop for a Detector.

Split-agnostic: takes a train Dataset and an optional val Dataset (e.g. from
`data.dataset.temporal_split`). Adam + cosine LR, optional AMP, per-epoch
train/val loss logging, and checkpoint save/load.
"""
from __future__ import annotations
from pathlib import Path
import torch
from torch.utils.data import DataLoader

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
                 ckpt_dir=None, log_every=20, val_metrics_fn=None, seed=42, grad_clip=None):
        self.model = model
        self.seed = seed
        self.grad_clip = grad_clip     # optional max grad norm (None = off); AMP-safe unscale first
        self.train_ds, self.val_ds = train_ds, val_ds
        self.epochs, self.batch_size, self.num_workers = epochs, batch_size, num_workers
        self.log_every = log_every
        self.val_metrics_fn = val_metrics_fn  # optional model -> {name: value}, logged each epoch
        self._best_val = None                 # best.pt is the lowest-val-loss epoch so far
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = bool(amp) and "cuda" in self.device
        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir else None
        if self.ckpt_dir:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs)
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        self.history = {"train": [], "val": [], "val_metrics": []}

    def _loader(self, dataset, shuffle):
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle,
                          collate_fn=collate, num_workers=self.num_workers)

    def train(self):
        torch.manual_seed(self.seed)   # reproducible shuffle + per-worker augmentation seeds
        torch.cuda.manual_seed_all(self.seed)
        loader = self._loader(self.train_ds, shuffle=True)
        for epoch in range(self.epochs):
            self.model.train()
            running_loss, num_batches = 0.0, 0
            for step, batch in enumerate(loader):
                self.optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    loss = self.model(batch)["loss"]
                self.scaler.scale(loss).backward()
                if self.grad_clip is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                running_loss += loss.item(); num_batches += 1
                if self.log_every and step % self.log_every == 0:
                    print(f"  ep {epoch} it {step}/{len(loader)} loss {loss.item():.3f}")
            self.scheduler.step()
            train_loss = running_loss / max(num_batches, 1)
            val_loss = self.validate() if self.val_ds is not None else None
            self.history["train"].append(train_loss)
            self.history["val"].append(val_loss)
            metrics = self.val_metrics_fn(self.model) if self.val_metrics_fn is not None else {}
            self.history["val_metrics"].append(metrics)
            # best-so-far = lowest val loss
            is_best = val_loss is not None and (self._best_val is None or val_loss < self._best_val)
            if is_best:
                self._best_val = val_loss
            message = (f"[epoch {epoch}] train {train_loss:.3f}"
                       + (f" | val {val_loss:.3f}" if val_loss is not None else ""))
            if metrics:
                message += " | " + "  ".join(f"{name}={value:.3f}" for name, value in metrics.items())
            print(message + ("  (best)" if is_best else ""))
            if self.ckpt_dir:
                if epoch % 5 == 0:                        # periodic snapshots: epochs 0,5,10,...
                    self.save(self.ckpt_dir / f"epoch_{epoch:02d}.pt")
                self.save(self.ckpt_dir / "last.pt")      # always the latest
                if is_best:
                    self.save(self.ckpt_dir / "best.pt")  # lowest val loss so far
                save_loss_curve(self.history, self.ckpt_dir / "loss_curve.png")  # live, per epoch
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
                    "sched": self.scheduler.state_dict(), "history": self.history}, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["opt"])
        self.scheduler.load_state_dict(checkpoint["sched"])
        self.history = checkpoint.get("history", self.history)
