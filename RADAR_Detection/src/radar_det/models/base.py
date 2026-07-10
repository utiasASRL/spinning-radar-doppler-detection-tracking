"""Detector — the one contract every radar_det model implements.

Training:  forward(batch) -> dict with a scalar "loss" (+ named components).
Inference: predict(images) -> list of lidar_gt Boxes, one per image.

That is the entire cross-model interface; each model owns its internals (backbone,
decoder, heads, target encoding) privately. New models implement these two methods
and register themselves in build.py — no shared backbone/neck/head structure.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List
import torch.nn as nn


class Detector(nn.Module, ABC):
    @abstractmethod
    def forward(self, batch: dict) -> dict:
        """Training step: consume a collated batch, return {"loss": tensor, ...}."""

    @abstractmethod
    def predict(self, images) -> List:
        """Inference: (B,C,H,W) image tensor -> list of B Boxes (radar frame)."""
