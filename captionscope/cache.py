"""Tiny on-disk caches so reruns skip model inference.

Cache keys include the model name and generation settings, so changing the
config never silently reuses stale outputs.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def cache_key(*parts: Any) -> str:
    raw = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode()).hexdigest()[:10]


class JsonCache:
    """dict[str, Any] persisted as one JSON file."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data: dict[str, Any] = {}
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
        self._dirty = 0

    def __contains__(self, key) -> bool:
        return str(key) in self.data

    def get(self, key, default=None):
        return self.data.get(str(key), default)

    def set(self, key, value, flush_every: int = 25) -> None:
        self.data[str(key)] = value
        self._dirty += 1
        if self._dirty >= flush_every:
            self.save()

    def save(self) -> None:
        if not self._dirty and self.path.exists():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data))
        os.replace(tmp, self.path)
        self._dirty = 0


class ArrayCache:
    """dict[str, np.ndarray] persisted as one .npz file."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data: dict[str, np.ndarray] = {}
        if self.path.exists():
            with np.load(self.path) as z:
                self.data = {k: z[k] for k in z.files}
        self._dirty = 0

    def __contains__(self, key) -> bool:
        return str(key) in self.data

    def get(self, key):
        return self.data.get(str(key))

    def set(self, key, value: np.ndarray, flush_every: int = 100) -> None:
        self.data[str(key)] = np.asarray(value, dtype=np.float32)
        self._dirty += 1
        if self._dirty >= flush_every:
            self.save()

    def save(self) -> None:
        if not self._dirty and self.path.exists():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez(tmp, **self.data)
        os.replace(tmp, self.path)
        self._dirty = 0
