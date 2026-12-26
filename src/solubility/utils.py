"""Small shared helpers: seeding, logging, paths and JSON/JSONL input-output."""
from __future__ import annotations

import json
import logging
import random
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch


def repo_root() -> Path:
    """Return the repository root (two levels above ``src/solubility``)."""
    return Path(__file__).resolve().parents[2]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch so weight initialisation and dropout are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_logger(name: str = "solubility", log_file: str | Path | None = None) -> logging.Logger:
    """Create (once) a logger that writes to stdout and, optionally, to a file."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if needed and return it as a ``Path``."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(obj: Any, path: str | Path) -> None:
    """Write ``obj`` as pretty-printed JSON, creating parent folders."""
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def append_jsonl(obj: Any, path: str | Path) -> None:
    """Append one JSON record as a line (used for resumable experiment logs)."""
    ensure_dir(Path(path).parent)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, default=_json_default) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    """Read all records of a JSONL file (empty list if the file does not exist)."""
    p = Path(path)
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_grid(grid: dict[str, Iterable]) -> list[dict]:
    """Expand ``{"a": [1, 2], "b": [3]}`` into ``[{"a": 1, "b": 3}, {"a": 2, "b": 3}]``."""
    import itertools

    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def _json_default(o: Any) -> Any:
    """Make NumPy scalars/arrays JSON serialisable."""
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {type(o)} is not JSON serialisable")
