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


class Trainer:
    def __init__(self, model, train_ds, val_ds=None, *, lr=1e-3, weight_decay=0.0,
                 epochs=20, batch_size=4, num_workers=0, device=None, amp=True,
                 ckpt_dir=None, log_every=20):
        self.model = model
        self.train_ds, self.val_ds = train_ds, val_ds
        self.epochs, self.batch_size, self.num_workers = epochs, batch_size, num_workers
        self.log_every = log_every
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = bool(amp) and "cuda" in self.device
        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir else None
        if self.ckpt_dir:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs)
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        self.history = {"train": [], "val": []}

    def _loader(self, dataset, shuffle):
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle,
                          collate_fn=collate, num_workers=self.num_workers)

    def train(self):
        loader = self._loader(self.train_ds, shuffle=True)
        for epoch in range(self.epochs):
            self.model.train()
            running_loss, num_batches = 0.0, 0
            for step, batch in enumerate(loader):
                self.optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    loss = self.model(batch)["loss"]
                self.scaler.scale(loss).backward()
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
            print(f"[epoch {epoch}] train {train_loss:.3f}"
                  + (f" | val {val_loss:.3f}" if val_loss is not None else ""))
            if self.ckpt_dir:
                self.save(self.ckpt_dir / "last.pt")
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
