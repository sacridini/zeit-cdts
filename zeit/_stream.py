"""Statistics of a whole lazy map, computed block by block with the bits of NumPy on the map in memory:
the order statistics of the percentiles and the mean and standard deviation of each layer."""
from typing import Any, List, Sequence, Tuple

import numpy as np

from ._threads import dask_options

_BINS = 1 << 12     # a histogram of each block is held: 32 KB a block
_GATHER = 1 << 20   # values sorted in memory once a rank is narrowed down to this many
_LEAF = 1 << 16     # values summed at a time (np.sum's pairwise tree is cut at a node of its own)


def _finite(block: np.ndarray) -> np.ndarray:
    v = np.asarray(block, dtype=np.float64).ravel()
    return v[np.isfinite(v)]


def _each_block(arr: Any, func: Any, *args: Any) -> List[Any]:
    import dask

    task = dask.delayed(func)
    return list(dask.compute(*[task(b, *args) for b in arr.to_delayed().ravel()], **dask_options()))


def order_statistics(arr: Any, rank_of: Any) -> Tuple[int, List[float]]:
    """``(n, values)``: the number of finite values of a dask array and those at the ranks ``rank_of(n)`` of their
    sorted order, read in passes over the blocks (a histogram narrows each rank down)."""
    def extent(block: np.ndarray) -> Tuple[int, float, float]:
        v = _finite(block)
        return (v.size, v.min(), v.max()) if v.size else (0, np.inf, -np.inf)

    found = _each_block(arr, extent)
    n = int(sum(f[0] for f in found))
    if n == 0:
        return 0, []
    low, high = min(f[1] for f in found), max(f[2] for f in found)

    def count(block: np.ndarray, edges: np.ndarray) -> np.ndarray:
        v = _finite(block)
        v = v[(v >= edges[0]) & (v <= edges[-1])]
        at = np.minimum(np.searchsorted(edges, v, side="right") - 1, max(0, edges.size - 2))
        return np.bincount(at, minlength=max(1, edges.size - 1))

    def gather(block: np.ndarray, lo: float, hi: float) -> np.ndarray:
        v = _finite(block)
        return v[(v >= lo) & (v <= hi)]

    out = []
    for rank in rank_of(n):
        lo, hi, below, inside = low, high, 0, n
        while lo < hi and inside > _GATHER:
            edges = np.unique(np.linspace(lo, hi, _BINS + 1))
            if edges.size <= 2:      # neighbouring floats: only lo and hi are left
                edges = np.array([lo, hi])
                at_lo = int(sum(c.size for c in _each_block(arr, gather, lo, lo)))
                lo = hi = lo if rank - below < at_lo else hi
                break
            counts = np.sum(_each_block(arr, count, edges), axis=0)
            ends = below + np.cumsum(counts)
            k = int(np.searchsorted(ends, rank, side="right"))
            below, inside = int(ends[k] - counts[k]), int(counts[k])
            lo, hi = edges[k], edges[k + 1] if k == counts.size - 1 else np.nextafter(edges[k + 1], -np.inf)
        if lo == hi:
            out.append(float(lo))
        else:
            values = np.concatenate(_each_block(arr, gather, lo, hi))
            out.append(float(np.partition(values, rank - below)[rank - below]))
    return n, out


def _leaves(n: int) -> List[int]:
    if n <= _LEAF:
        return [n]
    half = n // 2
    half -= half % 8
    return _leaves(half) + _leaves(n - half)


def _combine(n: int, sums: Any) -> Any:
    """The leaf sums added as ``np.sum`` adds them."""
    if n <= _LEAF:
        return next(sums)
    half = n // 2
    half -= half % 8
    first = _combine(half, sums)
    return first + _combine(n - half, sums)


def _pairwise(layers: Any, term: Any) -> np.ndarray:
    """``np.sum(term(layer, k))`` of each ``(y, x)`` layer of a lazy ``(layers, y, x)`` array, read by rows."""
    count, height, width = layers.shape
    sizes = iter(_leaves(height * width))
    size = next(sizes)
    held = np.empty((count, 0))
    sums: List[np.ndarray] = []
    top = 0
    for rows in layers.chunks[1]:
        band = np.asarray(layers[:, top:top + rows].compute(**dask_options()), dtype=np.float64)
        top += rows
        held = np.concatenate([held, band.reshape(count, -1)], axis=1)
        start = 0
        while size is not None and held.shape[1] - start >= size:
            sums.append(np.array([np.sum(term(held[k, start:start + size], k)) for k in range(count)]))
            start += size
            size = next(sizes, None)
        held = held[:, start:].copy()
    return _combine(height * width, iter(sums))


def mean_std(layers: Any) -> List[Tuple[float, float]]:
    """``(np.mean, np.std)`` of the finite values of each layer of a lazy ``(layers, y, x)`` array, NaN, NaN
    for a layer without any."""
    def cut(v: np.ndarray, k: int) -> np.ndarray:
        return np.where(np.isfinite(v), v, 0.0)

    valid = np.asarray(np.isfinite(layers).sum((1, 2)).compute(**dask_options()))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = _pairwise(layers, cut) / valid

    def square(v: np.ndarray, k: int) -> np.ndarray:
        d = np.where(np.isfinite(v), v - mean[k], 0.0)
        return d * d

    with np.errstate(invalid="ignore", divide="ignore"):
        std = np.sqrt(_pairwise(layers, square) / valid)
    return [(float(m), float(s)) if c else (np.nan, np.nan) for m, s, c in zip(mean, std, valid)]


def percentiles(arr: Any, q: Sequence[float]) -> Tuple[int, List[float]]:
    """``(n, values)``: ``zeit._fields_core.percentiles`` (numpy's linear method) of the finite values of a
    dask array."""
    def ranks(n: int) -> List[int]:
        out = []
        for p in q:
            i = int(np.floor((n - 1) * (p / 100.0)))
            out += [i, min(i + 1, n - 1)]
        return out

    n, values = order_statistics(arr, ranks)
    result = []
    for k, p in enumerate(q if n else []):
        virt = (n - 1) * (p / 100.0)
        gamma = virt - np.floor(virt)
        a, b = values[2 * k], values[2 * k + 1]
        diff = float(np.float32(b) - np.float32(a)) if arr.dtype == np.float32 else b - a
        result.append(b - diff * (1.0 - gamma) if gamma >= 0.5 else a + diff * gamma)
    return n, result


def quantiles(arr: Any, q: Sequence[float]) -> List[float]:
    """The quantiles of the finite values of a dask array as ``zeit.texture``'s core takes them (NaN without
    any)."""
    def ranks(n: int) -> List[int]:
        return [r for p in q for r in (int(np.floor(p * (n - 1))), min(int(np.floor(p * (n - 1))) + 1, n - 1))]

    n, values = order_statistics(arr, ranks)
    if not n:
        return [float("nan")] * len(q)
    out = []
    for k, p in enumerate(q):
        pos = p * (n - 1)
        out.append(values[2 * k] + (pos - np.floor(pos)) * (values[2 * k + 1] - values[2 * k]))
    return out
