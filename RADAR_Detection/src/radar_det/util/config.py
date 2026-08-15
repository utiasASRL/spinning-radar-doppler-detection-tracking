"""Minimal YAML config: one file per model/run, loaded into a dotted namespace.

Run logic lives in the codebase (cli.py); a config only carries values. Access is
attribute-style (cfg.train.lr); use getattr(node, "field", default) for optionals.
`${VAR}` in string values is expanded from the environment (unset vars are left
literal), so cluster configs can point at $SLURM_TMPDIR-staged data.
"""
from __future__ import annotations
import os
from types import SimpleNamespace
import yaml


def _wrap(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{key: _wrap(value) for key, value in obj.items()})
    if isinstance(obj, list):
        return [_wrap(item) for item in obj]
    if isinstance(obj, str):
        return os.path.expandvars(obj)
    return obj


def load_config(path: str) -> SimpleNamespace:
    with open(path) as fh:
        return _wrap(yaml.safe_load(fh))
