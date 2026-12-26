"""Experiment configuration: a single JSON file (``configs/default.json``) is the source of truth."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .utils import repo_root


def _deep_update(base: dict, new: dict) -> dict:
    """Recursively merge ``new`` into ``base`` (dictionaries are merged, other values replaced)."""
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path | None = None) -> dict:
    """Load the default configuration and, optionally, override it with another JSON file."""
    with open(repo_root() / "configs" / "default.json", encoding="utf-8") as f:
        cfg = json.load(f)
    if path is not None:
        with open(path, encoding="utf-8") as f:
            cfg = _deep_update(copy.deepcopy(cfg), json.load(f))
    return cfg


def resolve(cfg_path: str) -> Path:
    """Resolve a repo-relative path from the config to an absolute path."""
    p = Path(cfg_path)
    return p if p.is_absolute() else repo_root() / p
