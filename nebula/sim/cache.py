"""Content-addressed memoisation of simulation results.

Two things make this pay for itself immediately:

* the delta-action policy revisits nearby designs constantly, and after the
  first few thousand steps a large fraction of proposals are exact repeats of
  earlier ones (SAC's replay-driven exploration is not a random walk);
* PVT escalation re-evaluates *the same design* at a wider corner set, so the
  nominal corner is almost always already in the cache.

Keys are exact (values rounded to 6 significant digits in log space, which is
far finer than any physically meaningful sizing step), so the cache never
returns a result for a different design.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..metrics import Metrics
from ..params import Design
from ..pdk import Corner

_SIGDIG = 6


def design_key(design: Design, corner: Corner, tag: str = "") -> str:
    parts = []
    for name in sorted(design):
        v = float(design[name])
        if v > 0:
            parts.append(f"{name}={round(math.log10(v), _SIGDIG)}")
        else:
            parts.append(f"{name}={round(v, _SIGDIG)}")
    parts.append(f"corner={corner.key}")
    if tag:
        parts.append(f"tag={tag}")
    return hashlib.blake2b("|".join(parts).encode(), digest_size=16).hexdigest()


class ResultCache:
    """LRU in memory, optional pickle persistence."""

    def __init__(self, maxsize: int = 400_000, path: str | Path | None = None):
        self.maxsize = int(maxsize)
        self.path = Path(path) if path else None
        self._d: OrderedDict[str, Metrics] = OrderedDict()
        self.hits = 0
        self.misses = 0
        if self.path and self.path.exists():
            self.load()

    # ------------------------------------------------------------------ #
    def get(self, key: str) -> Metrics | None:
        m = self._d.get(key)
        if m is None:
            self.misses += 1
            return None
        self._d.move_to_end(key)
        self.hits += 1
        return m

    def put(self, key: str, value: Metrics) -> None:
        self._d[key] = value
        self._d.move_to_end(key)
        while len(self._d) > self.maxsize:
            self._d.popitem(last=False)

    def __len__(self) -> int:
        return len(self._d)

    @property
    def hit_rate(self) -> float:
        n = self.hits + self.misses
        return self.hits / n if n else 0.0

    def stats(self) -> dict[str, Any]:
        return {"entries": len(self._d), "hits": self.hits,
                "misses": self.misses, "hit_rate": self.hit_rate}

    # ------------------------------------------------------------------ #
    def save(self, path: str | Path | None = None) -> None:
        p = Path(path) if path else self.path
        if p is None:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as fh:
            pickle.dump(dict(self._d), fh, protocol=pickle.HIGHEST_PROTOCOL)

    def load(self, path: str | Path | None = None) -> None:
        p = Path(path) if path else self.path
        if p is None or not p.exists():
            return
        try:
            with open(p, "rb") as fh:
                data = pickle.load(fh)
            self._d = OrderedDict(data)
        except Exception:  # a stale or truncated cache must never be fatal
            self._d = OrderedDict()

    def export_dataset(self, path: str | Path) -> int:
        """Dump the cache as JSON-lines, for surrogate refitting or analysis."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with open(p, "w", encoding="utf-8") as fh:
            for key, m in self._d.items():
                fh.write(json.dumps({"key": key, **m.as_dict(),
                                     "corner": m.corner, "valid": m.valid}) + "\n")
                n += 1
        return n


class CachedBackend:
    """Wraps any :class:`~nebula.sim.base.SimBackend` with a result cache."""

    def __init__(self, backend, cache: ResultCache | None = None):
        self.backend = backend
        # `cache or ResultCache()` would be a bug: ResultCache defines
        # __len__, so an empty cache is falsy and the caller's instance would
        # be silently replaced by a fresh one.
        self.cache = cache if cache is not None else ResultCache()
        self.name = f"cached[{backend.name}]"
        self.ctx = backend.ctx

    def _tag(self) -> str:
        op = self.ctx.operating
        op_key = "|".join(
            f"{k}={float(v):.12g}" for k, v in sorted(op.to_dict().items()))
        pdk = getattr(getattr(self.ctx, "pdk", None), "name", "")
        extra = self.backend.cache_tag() if hasattr(self.backend, "cache_tag") else ""
        return f"{self.backend.name}|{pdk}|{op_key}|{extra}"

    def update_context(self, ctx) -> None:
        self.ctx = ctx
        self.backend.update_context(ctx)

    def evaluate(self, design: Design, corner: Corner) -> Metrics:
        key = design_key(design, corner, self._tag())
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        m = self.backend.evaluate(design, corner)
        self.cache.put(key, m)
        return m

    def evaluate_many(self, design: Design, corners: Iterable[Corner]) -> list[Metrics]:
        corners = list(corners)
        tag = self._tag()
        out: list[Metrics | None] = [None] * len(corners)
        todo: list[int] = []
        for i, c in enumerate(corners):
            key = design_key(design, c, tag)
            hit = self.cache.get(key)
            if hit is None:
                todo.append(i)
            else:
                out[i] = hit
        if todo:
            fresh = self.backend.evaluate_many(design, [corners[i] for i in todo])
            for i, m in zip(todo, fresh, strict=False):
                self.cache.put(design_key(design, corners[i], tag), m)
                out[i] = m
        return [m for m in out if m is not None]

    def close(self) -> None:
        self.backend.close()
        if self.cache.path:
            self.cache.save()
