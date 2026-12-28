"""The memory of a raster, one rule for all of zeit: what is read in memory and the blocks of the rest.

With ``chunks=None``, ``load_raster`` reads in memory what fits the budget (``fits``) and the rest as
``chunks="auto"``, in blocks.

The budget is, from the first that applies: ``ZEIT_MEMORY``; ``zeit config memory``, outside a
batch job; half of the free memory. Free memory is the machine's, lowered by the limit of the
container (cgroup v2 and v1) or of the Slurm job (``SLURM_MEM_PER_NODE``, ``SLURM_MEM_PER_CPU``). A value is a size
(``16GB``, ``500MB``, ``0.5TB``; powers of 1024) or a share of the machine's memory (``40%``).

A block holds every date and band of a square of pixels, because the algorithms need the
whole series. Its side is chosen so that the blocks dask runs at once fit in the budget, and
so that it lines up with the blocks of the file.

Functions of a window work on blocks with a margin of their neighbours (``margin_blocks``); those which need
the whole image load a lazy cube after ``need`` says it fits the free memory (``hold``).
"""
import math
import os
import re
from pathlib import Path
from typing import Any, Callable, NamedTuple, Optional, Sequence, Tuple

import numpy as np

# What `variable` is when `zeit config memory` gave the budget.
CONFIG = "zeit config memory"
# The peak of a block per value it reads, copies included: measured with CCDC, the heaviest (31 bytes).
_BYTES_PER_VALUE = 32
_MIN_SIDE, _MAX_SIDE = 64, 1024
_UNITS = {"k": 1024, "m": 1024 ** 2, "g": 1024 ** 3, "t": 1024 ** 4}

_PROC_CGROUP = "/proc/self/cgroup"
_CGROUP_ROOT = "/sys/fs/cgroup"


class Memory(NamedTuple):
    """The memory budget and where it comes from."""
    bytes: int                    # the budget
    variable: Optional[str]       # ZEIT_MEMORY, zeit config memory, or None (auto)
    value: Optional[str]          # what that setting says
    available: int                # free memory, within the container's or job's limit
    total: int                    # memory of the machine

    def describe(self) -> str:
        """``"16.0 GB (ZEIT_MEMORY=16GB; 40.0 GB free of 64.0 GB)"``."""
        free = f"{_gb(self.available)} free of {_gb(self.total)}"
        if self.variable is None:
            return f"{_gb(self.bytes)} (half of the {free})"
        given = f"{self.variable} {self.value}" if self.variable == CONFIG else f"{self.variable}={self.value}"
        return f"{_gb(self.bytes)} ({given}; {free})"


def _gb(n: int) -> str:
    return f"{n / _UNITS['g']:.1f} GB"


def parse(value: str, total: Optional[int] = None) -> int:
    """The bytes of ``"16GB"``, ``"16G"``, ``"500MB"``, ``"0.5TB"`` or ``"40%"`` (of ``total``, the machine's)."""
    found = re.fullmatch(r"\s*(\d+(?:\.\d*)?|\.\d+)\s*([kmgt]b?|%)\s*", str(value), re.IGNORECASE)
    number = float(found.group(1)) if found else 0.0
    if found and found.group(2) == "%":
        if 0 < number <= 100:
            return int((_total() if total is None else total) * number / 100)
    elif number > 0:
        return int(number * _UNITS[found.group(2)[0].lower()])
    raise ValueError(f"{value!r} is not an amount of memory: a size such as 16GB or 500MB, "
                     "or a share of the machine's memory such as 40%")


def _total() -> int:
    import psutil

    return int(psutil.virtual_memory().total)


def available() -> int:
    """The free physical memory, within the limit of the container or of the Slurm job."""
    import psutil

    free = int(psutil.virtual_memory().available)
    for limit in (_cgroup_free(), _slurm_limit()):
        if limit is not None:
            free = min(free, limit)
    return max(0, free)


def _number(path: Path) -> Optional[int]:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):   # no such file, or "max"
        return None


def _file_cache(folder: Path) -> int:
    """The bytes of files read that the kernel keeps in a cgroup until something needs the memory: they count
    as used, and after a large raster they would leave next to nothing free."""
    try:
        stat = dict(line.split() for line in (folder / "memory.stat").read_text().splitlines())
        return int(stat.get("total_inactive_file", stat.get("inactive_file", 0)))   # v1 with its children, v2
    except (OSError, ValueError):
        return 0


def _cgroup_free() -> Optional[int]:
    """What the memory limits of this process's cgroup and of those above it leave, or None."""
    try:
        lines = Path(_PROC_CGROUP).read_text().splitlines()
    except (OSError, ValueError):
        return None
    found = []
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy, controllers, group = parts
        if hierarchy == "0" and not controllers:   # v2
            root, limit_name, used_name = Path(_CGROUP_ROOT), "memory.max", "memory.current"
        elif "memory" in controllers.split(","):   # v1
            root = Path(_CGROUP_ROOT) / "memory"
            limit_name, used_name = "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            continue
        folder = root / group.strip("/")
        while True:
            limit, used = _number(folder / limit_name), _number(folder / used_name)
            if limit is not None and used is not None:
                found.append(min(limit, max(0, limit - used + _file_cache(folder))))
            if folder == root or folder == folder.parent:
                break
            folder = folder.parent
    return min(found) if found else None


def _slurm_limit() -> Optional[int]:
    def number(name: str) -> int:
        try:
            return max(0, int(os.environ.get(name, "")))
        except ValueError:
            return 0

    megabytes = number("SLURM_MEM_PER_NODE") or number("SLURM_MEM_PER_CPU") * number("SLURM_CPUS_ON_NODE")
    return megabytes * _UNITS["m"] or None


def budget() -> Memory:
    """The memory budget now, and where it comes from (see the module)."""
    from . import _config, _threads

    total, free = _total(), available()
    value = os.environ.get("ZEIT_MEMORY", "").strip()
    if value:
        try:
            return Memory(parse(value, total), "ZEIT_MEMORY", value, free, total)
        except ValueError as e:
            raise ValueError(f"ZEIT_MEMORY: {e}") from None
    value = _config.memory()
    if value is not None and _threads.detect().job is None:   # a job's memory is the job's
        try:
            return Memory(parse(value, total), CONFIG, value, free, total)
        except ValueError:
            pass        # a hand-edited config.toml: auto, as for threads
    return Memory(free // 2, None, None, free, total)


def fits(pixels: int, values_per_pixel: int, series: bool, itemsize: int) -> bool:
    """Whether a raster of ``pixels`` with ``values_per_pixel`` (dates x bands) may be read in memory:
    a series costs as much as its blocks (the functions copy it to float64), one date or map 4 times
    its bytes as loaded (``itemsize`` each value)."""
    each = values_per_pixel * (_BYTES_PER_VALUE if series else 4 * itemsize)
    return pixels * each <= budget().bytes


def _workers() -> int:
    """The blocks that may run at once: dask's ``num_workers`` when set, else what dask or
    ``save_raster`` would use, the larger."""
    import dask
    from dask.system import CPU_COUNT

    from ._threads import resolve

    configured = dask.config.get("num_workers", None)
    return int(configured) if configured else max(CPU_COUNT, resolve(-1))


def block_shape(shape: Tuple[int, int], values_per_pixel: int, stored: Optional[Tuple[int, int]] = None,
                workers: Optional[int] = None) -> Tuple[int, int]:
    """The ``(rows, columns)`` of a block of a ``shape`` (rows, columns) image which has
    ``values_per_pixel`` (dates x bands) in each pixel and, in its file, blocks of ``stored``."""
    height, width = int(shape[0]), int(shape[1])
    workers = workers or _workers()
    pixels = budget().bytes // (workers * max(1, int(values_per_pixel)) * _BYTES_PER_VALUE)
    if stored is not None and stored[1] >= width and stored[0] != stored[1]:
        # Strips: a narrower block would read whole rows again for each column of blocks.
        rows = max(1, min(pixels, _MAX_SIDE ** 2) // width)
        if stored[0] <= rows:
            rows -= rows % stored[0]
        return min(rows, height), width
    side = min(_MAX_SIDE, max(_MIN_SIDE, math.isqrt(pixels)))

    def fit(block: Optional[int], size: int) -> int:
        if not block:
            out = side
        elif block <= side:
            out = block * (side // block)
        else:
            out = block
            while out > side:
                out //= 2
        return max(1, min(out, size))

    rows, cols = stored if stored is not None else (None, None)
    return fit(rows, height), fit(cols, width)


def block_of(cube: Any, stored: Optional[Tuple[int, int]] = None, share: int = 1) -> Tuple[int, int]:
    """``block_shape`` of a ``(..., y, x)`` DataArray; ``share``: the reads that end in one block."""
    values = share * math.prod(n for d, n in cube.sizes.items() if d not in ("y", "x"))
    return block_shape((cube.sizes["y"], cube.sizes["x"]), values, stored)


def chunk(cube: Any, chunks: Any) -> Any:
    """``cube.chunk(chunks)``, where ``"auto"`` is every date and band in blocks that fit the budget, and
    ``None`` or ``False`` leave the cube as it is."""
    if chunks is None or chunks is False:
        return cube
    if not (isinstance(chunks, str) and chunks == "auto") or not {"y", "x"} <= set(cube.dims):
        return cube.chunk(chunks)
    rows, cols = block_of(cube)
    return cube.chunk({d: {"y": rows, "x": cols}.get(d, -1) for d in cube.dims})


def _pieces(chunks: Tuple[int, ...], size: int) -> Tuple[int, ...]:
    """Each chunk cut in pieces of ``size`` at most, so that no piece reads two of them."""
    return tuple(n for c in chunks for n in [size] * (c // size) + ([c % size] if c % size else []))


def whole_series(arr: Any, dims: Any = (0,), per_pixel: int = 0) -> Any:
    """A lazy ``(..., y, x)`` cube with ``dims`` in one chunk each, and its blocks in ``y`` and ``x`` cut
    only when one, with all those values, does not fit the budget (a cube with a chunk per date of the
    whole image would become one block of everything). ``arr``: a dask array, with ``dims`` the axes,
    or a DataArray, with ``dims`` their names. ``per_pixel``: the values a block holds for each pixel, when the
    function makes more of them than it reads."""
    named = hasattr(arr, "dims")
    dims = (dims,) if isinstance(dims, (str, int)) else tuple(dims)
    names = list(arr.dims) if named else list(range(arr.ndim))
    chunks = dict(zip(names, arr.chunks))
    spatial = ("y", "x") if named else (arr.ndim - 2, arr.ndim - 1)
    new = {d: -1 for d in dims}
    if all(d in chunks for d in spatial):
        ys, xs = chunks[spatial[0]], chunks[spatial[1]]
        values = max(per_pixel, math.prod(sum(c) if d in dims else max(c) for d, c in chunks.items() if d not in spatial))
        pixels = budget().bytes // (_workers() * max(1, values) * _BYTES_PER_VALUE)
        if max(ys) * max(xs) > max(pixels, _MIN_SIDE ** 2):
            rows, cols = block_shape((sum(ys), sum(xs)), values)
            new[spatial[0]], new[spatial[1]] = _pieces(ys, rows), _pieces(xs, cols)
    return arr.chunk(new) if named else arr.rechunk(new)


def at_least(chunks: Sequence[int], size: int) -> Tuple[int, ...]:
    """`chunks` with the neighbours joined until each has at least `size` (or there is only one)."""
    out, acc = [], 0
    for c in chunks:
        acc += c
        if acc >= size:
            out.append(acc)
            acc = 0
    if acc:
        if out:
            out[-1] += acc
        else:
            out.append(acc)
    return tuple(out)


def margin_blocks(func: Callable, arr: Any, margin: int, *, dtype: Any, lead: Optional[Tuple[int, ...]] = None,
                  per_pixel: int = 0) -> Any:
    """``func`` over a lazy ``(..., y, x)`` array, block by block, each with ``margin`` pixels of its neighbours
    in y and x (none beyond the image, where ``func`` treats the edge as it does in memory), which are cut off
    its result. A pixel then sees what it sees in memory. ``func`` takes a numpy block and returns
    ``(*lead, y, x)``; ``lead``: the leading dims of the result (default: those of ``arr``). It runs on
    ``resolve(n_jobs)`` threads, as in memory: the core has one pool for each thread count, so blocks at once on 1
    thread each would all share one."""
    import dask.array as da

    arr = whole_series(arr, tuple(range(arr.ndim - 2)), per_pixel)
    if margin:
        arr = arr.rechunk({arr.ndim - 2: at_least(arr.chunks[-2], margin), arr.ndim - 1: at_least(arr.chunks[-1], margin)})
    ys, xs = arr.chunks[-2], arr.chunks[-1]
    my, mx = (margin if len(ys) > 1 else 0), (margin if len(xs) > 1 else 0)
    if my or mx:
        depth = {d: 0 for d in range(arr.ndim - 2)}
        depth.update({arr.ndim - 2: my, arr.ndim - 1: mx})
        padded = da.overlap.overlap(arr, depth=depth, boundary="none")
    else:
        padded = arr
    lead = arr.shape[:-2] if lead is None else tuple(lead)
    extra = len(lead) - (arr.ndim - 2)

    def block(b: Any, block_info: Any = None) -> Any:
        iy, ix = block_info[0]["chunk-location"][-2:]
        out = func(b)
        top, left = my if iy else 0, mx if ix else 0
        return out[..., top:top + ys[iy], left:left + xs[ix]]

    return da.map_blocks(block, padded, dtype=dtype, chunks=tuple((n,) for n in lead) + (ys, xs),
                         new_axis=list(range(extra)) if extra > 0 else None,
                         drop_axis=list(range(-extra)) if extra < 0 else [],
                         meta=np.empty((0,) * (len(lead) + 2), dtype))


def need(what: str, size: int, hint: Optional[str] = None) -> None:
    """Raise ``MemoryError`` when ``what`` takes about ``size`` bytes and less than that is free."""
    free = available()
    if size > free:
        raise MemoryError(f"{what} needs the whole image in memory, about {_gb(size)}, and {_gb(free)} is free: "
                          + (hint or "give it a smaller area (zeit.load_raster(..., clip=)), a coarser grid "
                                     "(res=), or work tile by tile"))


def hold(data: Any, what: str, per_value: int, hint: Optional[str] = None, *, loaded: bool = False,
         per_pixel: int = 0) -> Any:
    """A lazy DataArray or dask array in memory, once ``need`` says that ``what``, which takes about
    ``per_value`` bytes for each of its values and ``per_pixel`` for each pixel of its last two dims (measured,
    on the low side), fits. Anything else is returned as it is: ``loaded`` says it was just read from a file, so
    that what is left to allocate is checked."""
    lazy = bool(getattr(data, "chunks", None))
    if not (lazy or loaded):
        return data
    size = data.size * per_value + (math.prod(data.shape[-2:]) * per_pixel if per_pixel else 0)
    if lazy:
        need(what, size, hint)
        from ._threads import dask_options

        return data.compute(**dask_options())
    need(what, size - data.nbytes, hint)
    return data

