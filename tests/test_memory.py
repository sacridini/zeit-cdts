"""The memory budget of ``chunks="auto"`` and the blocks it gives (zeit/_memory.py)."""

from types import SimpleNamespace

import dask
import numpy as np
import pandas as pd
import psutil
import pytest
import rasterio
import xarray as xr
from rasterio.transform import from_origin

import zeit
from zeit import _config, _core, _doctor, _memory, _threads

GB = 1024 ** 3
MB = 1024 ** 2
TRANSFORM = from_origin(500000.0, 8000000.0, 30.0, 30.0)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch, tmp_path):
    for name in ("ZEIT_MEMORY", "SLURM_JOB_ID", "PBS_JOBID", "LSB_JOBID", "SLURM_MEM_PER_NODE",
                 "SLURM_MEM_PER_CPU", "SLURM_CPUS_ON_NODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ZEIT_CONFIG_DIR", str(tmp_path / "config"))   # not the user's settings
    monkeypatch.setattr(_memory, "_PROC_CGROUP", str(tmp_path / "no_cgroup"))
    _core.parallel.refresh()
    with dask.config.set({"num_workers": None, "scheduler": None, "pool": None}):
        yield
    _core.parallel.refresh()


def _machine(monkeypatch, total=64 * GB, free=40 * GB):
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(total=total, available=free))


def _write(path, data, dates=None, sparse=None, **profile):
    """A GeoTIFF of ``data`` (bands, rows, columns), or a sparse one of the shape ``sparse``."""
    count, height, width = data.shape if sparse is None else sparse
    with rasterio.open(path, "w", driver="GTiff", height=height, width=width, count=count,
                       dtype="int16" if sparse else data.dtype.name, crs="EPSG:32721", transform=TRANSFORM,
                       sparse_ok=sparse is not None, **profile) as dst:
        if data is not None:
            dst.write(data)
        for i, label in enumerate(dates or [], start=1):
            dst.set_band_description(i, str(label))
    return path


def _series(shape=(20, 150, 170), seed=0):
    rng = np.random.default_rng(seed)
    data = 7000 + rng.normal(0, 300, shape)
    data[shape[0] // 2:, :shape[1] // 2] -= 3000
    return data.astype("int16")


TILES = dict(tiled=True, blockxsize=64, blockysize=64)


# ---------------------------------------------------------------------------- the budget

@pytest.mark.parametrize("value, expected", [("16GB", 16 * GB), ("16G", 16 * GB), ("500MB", 500 * MB),
                                             ("0.5TB", 512 * GB), (" 2 gb ", 2 * GB), ("1024kb", MB),
                                             ("40%", int(64 * GB * 0.4))])
def test_parse(value, expected):
    assert _memory.parse(value, total=64 * GB) == expected


@pytest.mark.parametrize("value", ["", "16", "auto", "GB", "-1GB", "0GB", "101%", "0%", "16 gigas", "1e3MB"])
def test_parse_rejects(value):
    with pytest.raises(ValueError, match="amount of memory"):
        _memory.parse(value, total=64 * GB)


def test_budget_precedence(monkeypatch):
    _machine(monkeypatch)
    found = _memory.budget()
    assert (found.bytes, found.variable) == (20 * GB, None) and "half of the 40.0 GB free" in found.describe()
    _config.set_setting("memory", "8GB")
    found = _memory.budget()
    assert (found.bytes, found.variable) == (8 * GB, _memory.CONFIG)
    assert "zeit config memory 8GB" in found.describe()
    monkeypatch.setenv("SLURM_JOB_ID", "1")               # a job's memory is the job's
    assert _memory.budget().bytes == 20 * GB
    monkeypatch.delenv("SLURM_JOB_ID")
    monkeypatch.setenv("ZEIT_MEMORY", "25%")              # before the setting
    found = _memory.budget()
    assert (found.bytes, found.variable) == (16 * GB, "ZEIT_MEMORY") and "ZEIT_MEMORY=25%" in found.describe()
    monkeypatch.setenv("ZEIT_MEMORY", "lots")
    with pytest.raises(ValueError, match="ZEIT_MEMORY: 'lots'"):
        _memory.budget()


def test_slurm_memory_lowers_what_is_free(monkeypatch):
    _machine(monkeypatch)
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "4096")
    assert _memory.available() == 4 * GB
    monkeypatch.setenv("SLURM_MEM_PER_NODE", str(100 * 1024))     # more than is free
    assert _memory.available() == 40 * GB
    for harmless in ("", "0", "much"):
        monkeypatch.setenv("SLURM_MEM_PER_NODE", harmless)
        assert _memory.available() == 40 * GB


def test_slurm_memory_per_cpu(monkeypatch):
    _machine(monkeypatch)
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "1024")
    assert _memory.available() == 40 * GB      # of how many processors is not known
    monkeypatch.setenv("SLURM_CPUS_ON_NODE", "6")
    assert _memory.available() == 6 * GB


def _cgroup(monkeypatch, tmp_path, lines, files):
    (tmp_path / "cgroup").write_text(lines)
    for name, value in files.items():
        path = tmp_path / "fs" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{value}\n")
    monkeypatch.setattr(_memory, "_PROC_CGROUP", str(tmp_path / "cgroup"))
    monkeypatch.setattr(_memory, "_CGROUP_ROOT", str(tmp_path / "fs"))


def test_cgroup_v2_limit_of_a_parent(monkeypatch, tmp_path):
    _machine(monkeypatch)
    _cgroup(monkeypatch, tmp_path, "0::/slurm/job_1\n", {
        "slurm/job_1/memory.max": "max", "slurm/job_1/memory.current": GB,
        "slurm/memory.max": 10 * GB, "slurm/memory.current": 2 * GB})
    assert _memory.available() == 8 * GB


def test_cgroup_file_cache_is_free_memory(monkeypatch, tmp_path):
    _machine(monkeypatch)
    _cgroup(monkeypatch, tmp_path, "0::/job\n", {
        "job/memory.max": 10 * GB, "job/memory.current": 9 * GB, "job/memory.stat": f"anon {GB}\ninactive_file {7 * GB}"})
    assert _memory.available() == 8 * GB
    _cgroup(monkeypatch, tmp_path, "4:memory:/a\n", {
        "memory/a/memory.limit_in_bytes": 10 * GB, "memory/a/memory.usage_in_bytes": 9 * GB,
        "memory/a/memory.stat": f"inactive_file 0\ntotal_inactive_file {3 * GB}"})
    assert _memory.available() == 4 * GB


def test_cgroup_v1_and_broken_files(monkeypatch, tmp_path):
    _machine(monkeypatch)
    _cgroup(monkeypatch, tmp_path, "5:cpu:/docker/a\n4:memory:/docker/a\nnonsense\n", {
        "memory/memory.limit_in_bytes": 6 * GB, "memory/memory.usage_in_bytes": GB})
    assert _memory.available() == 5 * GB
    _cgroup(monkeypatch, tmp_path, "0::/\n", {"memory.max": "?", "memory.current": GB})
    assert _memory.available() == 40 * GB


# ---------------------------------------------------------------------------- the block

@pytest.mark.parametrize("shape, values, stored", [((7800, 7800), 40, (256, 256)), ((3660, 3660), 300, (256, 256)),
                                                   ((10980, 10980), 300, (256, 256)), ((7800, 7800), 40, (1, 7800))])
@pytest.mark.parametrize("memory", ["2GB", "16GB", "200GB"])
def test_block_shape_fits_and_lines_up(monkeypatch, shape, values, stored, memory):
    monkeypatch.setenv("ZEIT_MEMORY", memory)
    rows, cols = _memory.block_shape(shape, values, stored, workers=8)
    if stored[1] == shape[1]:                     # strips: the whole width
        assert cols == shape[1] and rows >= 1
    else:
        assert 64 <= rows <= 1024 and rows == cols
        assert rows % 256 == 0 if rows >= 256 else 256 % rows == 0
    # 64 x 64 at least, whatever the budget
    assert rows * cols * values * 32 * 8 <= _memory.parse(memory) or rows == cols == 64


def test_block_shape_of_odd_blocks(monkeypatch):
    monkeypatch.setenv("ZEIT_MEMORY", "1MB")
    assert _memory.block_shape((1000, 1000), 40, (512, 512), workers=8) == (64, 64)
    monkeypatch.setenv("ZEIT_MEMORY", "100GB")
    assert _memory.block_shape((1000, 3000), 40, (128, 128), workers=1) == (1000, 1024)
    assert _memory.block_shape((5000, 5000), 1, None, workers=1) == (1024, 1024)
    assert _memory.block_shape((5000, 5000), 1, (16, 5000), workers=1) == (208, 5000)   # whole strips


def test_blocks_at_once(monkeypatch):
    monkeypatch.setattr(_threads, "resolve", lambda n_jobs: 1000)
    assert _memory._workers() == 1000
    with dask.config.set(num_workers=3):
        assert _memory._workers() == 3


# ---------------------------------------------------------------------------- load_raster

def _largest(cube):
    return {d: max(c) for d, c in zip(cube.dims, cube.chunks)}


def test_auto_keeps_every_date_in_one_bounded_block(monkeypatch, tmp_path):
    path = _write(tmp_path / "big.tif", None, dates=range(1985, 2025), sparse=(40, 4000, 4000), tiled=True,
                  blockxsize=256, blockysize=256)
    monkeypatch.setenv("ZEIT_MEMORY", "1GB")
    with dask.config.set(num_workers=4):
        cube = zeit.load_raster(path, chunks="auto")
        assert _largest(cube) == {"time": 40, "y": 256, "x": 256}
        window = zeit.load_raster(path, window=(0, 0, 100, 3000), chunks="auto")
        assert _largest(window) == {"time": 40, "y": 256, "x": 100}
        given = zeit.load_raster(path, chunks={"time": -1, "y": 900, "x": 1000})
        assert _largest(given) == {"time": 40, "y": 900, "x": 1000}


def test_auto_counts_every_band_read(monkeypatch, tmp_path):
    path = _write(tmp_path / "bands.tif", None, sparse=(40, 2000, 2000), tiled=True, blockxsize=64, blockysize=64)
    monkeypatch.setenv("ZEIT_MEMORY", "16MB")
    with dask.config.set(num_workers=4):
        one = zeit.load_raster(path, band=1, chunks="auto")
        four = zeit.load_raster(path, bands={"blue": 1, "green": 2, "red": 3, "nir": 4}, chunks="auto")
    # four reads end in one block: four times the values, half the side
    assert _largest(one)["y"] == 320 and _largest(four)["y"] == 128


def test_auto_of_strips_keeps_the_width(monkeypatch, tmp_path):
    path = _write(tmp_path / "strips.tif", None, sparse=(40, 4000, 4000), blockysize=1)
    monkeypatch.setenv("ZEIT_MEMORY", "1GB")
    with dask.config.set(num_workers=4):
        cube = zeit.load_raster(path, chunks="auto")
    assert _largest(cube) == {"band": 40, "y": GB // (4 * 40 * 32) // 4000, "x": 4000}


def test_auto_of_a_folder(monkeypatch, tmp_path):
    data = _series((6, 300, 300))
    for i, image in enumerate(data):
        _write(tmp_path / f"ndvi_{2000 + i}-01-01.tif", image[None], **TILES)
    monkeypatch.setenv("ZEIT_MEMORY", "12MB")
    with dask.config.set(num_workers=4):
        cube = zeit.load_raster(tmp_path, chunks="auto")
        assert _largest(cube) == {"time": 1, "y": 128, "x": 128}
        np.testing.assert_array_equal(cube.values, data)


@pytest.mark.parametrize("name", ["cube.zarr", "cube.nc"])
def test_auto_of_a_store(monkeypatch, tmp_path, name):
    data = _series((10, 300, 300))
    cube = xr.DataArray(data, dims=("time", "y", "x"), name="ndvi",
                        coords={"time": pd.date_range("2000-01-01", periods=10, freq="YS")})
    ds = cube.to_dataset()
    if name.endswith(".zarr"):
        ds.to_zarr(tmp_path / name, encoding={"ndvi": {"chunks": (2, 64, 64)}})
    else:
        ds.to_netcdf(tmp_path / name)
    monkeypatch.setenv("ZEIT_MEMORY", "20MB")
    with dask.config.set(num_workers=4):
        lazy = zeit.load_raster(tmp_path / name, chunks="auto")
        side = _largest(lazy)["y"]
        assert _largest(lazy) == {"time": 10, "y": side, "x": side} and 64 <= side <= 128
        if name.endswith(".zarr"):
            assert side % 64 == 0
        np.testing.assert_array_equal(lazy.values, data)


def test_auto_after_a_warp(monkeypatch, tmp_path):
    path = _write(tmp_path / "stack.tif", _series((4, 300, 300)), dates=range(2000, 2004), **TILES)
    monkeypatch.setenv("ZEIT_MEMORY", "1MB")
    with dask.config.set(num_workers=2):
        lazy = zeit.load_raster(path, res=60, chunks="auto")
        assert max(_largest(lazy)["y"], _largest(lazy)["x"]) <= 64
        np.testing.assert_array_equal(lazy.values, zeit.load_raster(path, res=60).values)


# ---------------------------------------------------------------------------- the functions

@pytest.fixture
def stack(tmp_path):
    return _write(tmp_path / "stack.tif", _series(), dates=range(1985, 2005), **TILES)


def _same(lazy, plain):
    assert lazy.chunks and not plain.chunks
    xr.testing.assert_identical(lazy.compute(), plain)


@pytest.mark.parametrize("name", ["mann_kendall", "landtrendr"])
def test_auto_gives_the_bits_of_memory(monkeypatch, stack, name):
    monkeypatch.setenv("ZEIT_MEMORY", "1MB")
    function = getattr(zeit, name)
    with dask.config.set(num_workers=2):
        for data in (stack, zeit.load_raster(stack, chunks=False)):  # a file, and a cube already in memory
            lazy, plain = function(data, chunks="auto"), function(data, chunks=False)
            first = lazy[list(lazy.data_vars)[0]] if isinstance(lazy, xr.Dataset) else lazy
            assert max(first.chunks[-2]) == 64 and max(first.chunks[-1]) == 64
            _same(lazy, plain)


def test_auto_of_screen_noise(monkeypatch):
    cube = xr.DataArray(_series().astype("float32"), dims=("time", "y", "x"),
                        coords={"time": pd.date_range("2000-01-01", periods=20, freq="16D")})
    valid = np.ones(cube.shape, dtype=bool)
    monkeypatch.setenv("ZEIT_MEMORY", "1MB")
    with dask.config.set(num_workers=2):
        lazy = zeit.screen_noise(cube, valid, chunks="auto")
        assert max(lazy.chunks[-2]) == 64 and max(lazy.chunks[-1]) == 64
        np.testing.assert_array_equal(lazy.values, np.asarray(zeit.screen_noise(cube, valid)))


def test_auto_of_a_cube_in_memory(monkeypatch):
    cube = xr.DataArray(_series(), dims=("time", "y", "x"))
    monkeypatch.setenv("ZEIT_MEMORY", "1MB")
    with dask.config.set(num_workers=2):
        assert _memory.chunk(cube, "auto").chunks == ((20,), (64, 64, 22), (64, 64, 42))
    assert _memory.chunk(cube, {"y": 100}).chunks == ((20,), (100, 50), (170,))


def test_save_raster_computes_zeits_threads_at_once(monkeypatch, stack, tmp_path):
    seen = []
    compute = dask.compute

    def recording(*args, **kwargs):
        seen.append(kwargs)
        return compute(*args, **kwargs)

    monkeypatch.setattr(dask, "compute", recording)
    monkeypatch.setenv("ZEIT_NUM_THREADS", "3")
    lazy = zeit.load_raster(stack, chunks={"time": -1, "y": 64, "x": 64})
    maps = {"first": lazy.isel(time=0) * 1, "last": lazy.isel(time=-1) * 1}
    zeit.save_raster(maps, tmp_path / "out")                      # computed together
    assert seen and all(k == {"num_workers": 3} for k in seen)
    np.testing.assert_array_equal(zeit.load_raster(tmp_path / "out" / "last.tif").values, _series()[-1])
    for setting in ({"num_workers": 2}, {"scheduler": "synchronous"}):   # what the user configured stands
        seen.clear()
        with dask.config.set(setting):
            zeit.save_raster(maps["first"], tmp_path / "one.tif")
        assert seen and all(k == {} for k in seen)
    assert _threads.dask_options() == {"num_workers": 3}


# ---------------------------------------------------------------------------- the settings

def test_zeit_config_memory_and_doctor(monkeypatch, capsys):
    from zeit import cli

    _machine(monkeypatch)
    cli.main(["config", "memory", "16GB"])
    assert "memory = 16GB" in capsys.readouterr().out
    assert _memory.budget().bytes == 16 * GB
    assert "budget 16.0 GB (zeit config memory 16GB; 40.0 GB free of 64.0 GB)" in _doctor.report(network=False)
    cli.main(["config", "memory"])
    assert capsys.readouterr().out.strip() == "16GB"
    with pytest.raises(SystemExit, match="zeit config memory: 'many'"):
        cli.main(["config", "memory", "many"])
    cli.main(["config", "memory", "auto"])
    assert "memory: auto" in capsys.readouterr().out and _config.memory() is None
    monkeypatch.setenv("ZEIT_MEMORY", "x")
    assert "Memory: ! ZEIT_MEMORY" in _doctor.report(network=False)


# ---------------------------------------------------------------------------- the default: lazy when it does not fit

def test_fits_counts_a_series_and_a_map(monkeypatch):
    monkeypatch.setenv("ZEIT_MEMORY", "1MB")
    assert _memory.fits(MB // 32, 1, True, 2) and not _memory.fits(MB // 32 + 1, 1, True, 2)
    assert _memory.fits(MB // 8, 1, False, 2) and not _memory.fits(MB // 8 + 1, 1, False, 2)


def _lazy_over_the_budget(monkeypatch, source, small="1MB", **kw):
    """The default reads ``source`` in memory under a large budget and lazily under a small one, with the same bits."""
    monkeypatch.setenv("ZEIT_MEMORY", "1GB")
    plain = zeit.load_raster(source, **kw)
    assert plain.chunks is None
    monkeypatch.setenv("ZEIT_MEMORY", small)
    with dask.config.set(num_workers=2):
        lazy = zeit.load_raster(source, **kw)
        assert lazy.chunks
        xr.testing.assert_identical(lazy.compute(), plain)
        assert zeit.load_raster(source, chunks=False, **kw).chunks is None


@pytest.mark.parametrize("kw", [{}, {"clip": (500000.0, 7995500.0, 505100.0, 8000000.0)}, {"window": (0, 0, 170, 140)},
                                {"bands": {"red": 1, "nir": 2}}, {"qa": 1, "qa_rule": "nonzero"}, {"res": 45}])
def test_default_of_a_stack(monkeypatch, stack, kw):
    # bands= reads one date of each band: two maps, which take more to leave the memory
    _lazy_over_the_budget(monkeypatch, stack, small="100KB" if "bands" in kw else "1MB", **kw)


def test_default_with_like(monkeypatch, stack, tmp_path):
    grid = _write(tmp_path / "grid.tif", _series((1, 150, 170)), **TILES)
    _lazy_over_the_budget(monkeypatch, stack, like=grid)
    _lazy_over_the_budget(monkeypatch, stack, like=zeit.load_raster(grid))


def test_default_of_a_folder_and_a_zarr(monkeypatch, tmp_path):
    data = _series((8, 150, 150))
    folder = tmp_path / "folder"
    folder.mkdir()
    for i, image in enumerate(data):
        _write(folder / f"ndvi_{2000 + i}-01-01.tif", image[None], **TILES)
    _lazy_over_the_budget(monkeypatch, folder)
    cube = xr.DataArray(data, dims=("time", "y", "x"), name="ndvi",
                        coords={"time": pd.date_range("2000-01-01", periods=8, freq="YS")})
    cube.to_dataset().to_zarr(tmp_path / "cube.zarr")
    _lazy_over_the_budget(monkeypatch, tmp_path / "cube.zarr")


def test_a_single_map_stays_in_memory(monkeypatch, tmp_path):
    path = _write(tmp_path / "classes.tif", None, sparse=(1, 1000, 1000), **TILES)
    monkeypatch.setenv("ZEIT_MEMORY", "8MB")                    # 2 MB of int16, four times that
    assert zeit.load_raster(path).chunks is None
    monkeypatch.setenv("ZEIT_MEMORY", "7MB")
    assert zeit.load_raster(path).chunks
    monkeypatch.setenv("ZEIT_MEMORY", "1MB")                    # a window of it fits
    assert zeit.load_raster(path, window=(0, 0, 100, 100)).chunks is None
    assert zeit.load_raster(path, pixel=(3, 4)).chunks is None
    # one date of several bands is a map too
    bands = _write(tmp_path / "scene.tif", None, dates=["2020-01-01_red", "2020-01-01_nir"], sparse=(2, 500, 500))
    monkeypatch.setenv("ZEIT_MEMORY", "4MB")
    assert zeit.load_raster(bands).chunks is None


def test_arrays_of_the_user_are_left_as_they_are(monkeypatch):
    monkeypatch.setenv("ZEIT_MEMORY", "1KB")
    cube = xr.DataArray(_series(), dims=("time", "y", "x"))
    assert zeit.load_raster(cube).chunks is None
    assert zeit.load_raster(cube.values).chunks is None


def _computed(result):
    return result.compute() if result.chunks else result


@pytest.mark.parametrize("name", ["landtrendr", "mann_kendall", "ccdc", "phenology"])
def test_a_path_without_chunks_gives_the_bits_of_memory(monkeypatch, tmp_path, name):
    if name == "ccdc":
        rng = np.random.default_rng(0)
        data = (1000 + rng.normal(0, 30, (24 * 7, 100, 100))).astype("int16")
        dates = pd.date_range("2000-01-01", periods=24, freq="30D")
        names = [f"{d:%Y-%m-%d}_{b}" for d in dates for b in ("blue", "green", "red", "nir", "swir1", "swir2", "thermal")]
    elif name == "phenology":
        data = _series((48, 100, 100))
        names = list(pd.date_range("2000-01-01", periods=48, freq="MS").strftime("%Y-%m-%d"))
    else:
        data, names = _series((20, 100, 100)), range(1985, 2005)
    path = _write(tmp_path / "series.tif", data, dates=names, **TILES)
    function = getattr(zeit, name)
    monkeypatch.setenv("ZEIT_MEMORY", "2GB")
    plain = function(path)
    monkeypatch.setenv("ZEIT_MEMORY", "1MB")
    with dask.config.set(num_workers=2):
        lazy = function(path)
        first = lazy[list(lazy.data_vars)[0]] if isinstance(lazy, xr.Dataset) else lazy
        assert first.chunks and max(first.chunks[-1]) == 64
        xr.testing.assert_identical(lazy.compute(), plain)
        xr.testing.assert_identical(function(path, chunks=False), plain)


# ---------------------------------------------------------------------------- a lazy cube with bad blocks

def test_whole_series_splits_only_over_the_budget(monkeypatch):
    import dask.array as da

    arr = da.zeros((20, 300, 200), chunks=(1, 300, (150, 50)), dtype="float32")
    with dask.config.set(num_workers=2):
        monkeypatch.setenv("ZEIT_MEMORY", "1GB")
        assert _memory.whole_series(arr).chunks == ((20,), (300,), (150, 50))
        monkeypatch.setenv("ZEIT_MEMORY", "8MB")            # 8 MB / 2 blocks / 20 dates / 32 B: 80 x 80
        assert _memory.whole_series(arr).chunks == ((20,), (80, 80, 80, 60), (80, 70, 50))
        cube = xr.DataArray(arr, dims=("time", "y", "x"))
        assert _memory.whole_series(cube, "time").chunks == ((20,), (80, 80, 80, 60), (80, 70, 50))


@pytest.mark.parametrize("name", ["mann_kendall", "landtrendr", "smooth"])
def test_a_cube_with_a_block_per_date(monkeypatch, name):
    cube = xr.DataArray(_series((20, 200, 200)), dims=("time", "y", "x"),
                        coords={"time": pd.date_range("1985-01-01", periods=20, freq="YS")})
    function = getattr(zeit, name)
    plain = function(cube)
    monkeypatch.setenv("ZEIT_MEMORY", "4MB")
    with dask.config.set(num_workers=2):
        lazy = function(cube.chunk({"time": 1}))
        first = lazy[list(lazy.data_vars)[0]] if isinstance(lazy, xr.Dataset) else lazy
        assert max(first.chunksizes["y"]) <= 80 and max(first.chunksizes["x"]) <= 80
        xr.testing.assert_allclose(lazy.compute(), plain, rtol=0, atol=0)


# ---------------------------------------------------------------------------- what zeit computes itself

def test_results_in_memory_are_computed_on_zeits_threads(monkeypatch, stack):
    seen = []
    compute = dask.array.Array.compute

    def recording(self, **kwargs):
        seen.append(kwargs)
        return compute(self, **kwargs)

    monkeypatch.setattr(dask.array.Array, "compute", recording)
    monkeypatch.setenv("ZEIT_NUM_THREADS", "3")
    zeit.mann_kendall(stack)
    assert seen == [{"num_workers": 3}]

