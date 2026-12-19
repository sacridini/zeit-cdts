"""zeit.force_tsa: a FORCE TSA .prm run on a small ARD datacube of 2 x 2 tiles written here; the executor is the plain calls."""
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr

import zeit
from zeit import _force_tsa_run as run
from zeit._force_ard import FORCE_SENSORS
from zeit._force_prm import ForcePrmUnsupported

from test_force_ard import DEFINITION, N, RES, TILES, WKT, _write

TILE_NAMES = [f"X{tx:04d}_Y{ty:04d}" for tx, ty in TILES]
DATES_A = list(pd.date_range("2018-01-02", "2020-12-30", freq="7D").strftime("%Y%m%d"))
DATES_B = [DATES_A[10], DATES_A[40], "20180811", "20190305"]            # two of them on a day SEN2A has
DATES_L = list(pd.date_range("2018-01-05", "2020-12-28", freq="16D").strftime("%Y%m%d"))
RANGE = "2018-01-01 2020-12-31"

BASE = """++PARAM_TSA_START++
DIR_LOWER = {ard}
DIR_HIGHER = {out}
DIR_PROVENANCE = NULL
OUTPUT_FORMAT = GTiff
OUTPUT_SUBFOLDERS = FALSE
NTHREAD_READ = 1
NTHREAD_COMPUTE = 2
NTHREAD_WRITE = 1
RESOLUTION = 30
X_TILE_RANGE = 10 11
Y_TILE_RANGE = 20 21
SENSORS = SEN2A SEN2B
DATE_RANGE = {range}
INDEX = NDVI
OUTPUT_TSS = TRUE
INTERPOLATE = NONE
"""


def _series(rng, dates, nb):
    """(nt, nb, N, N) int16 BOA and (nt, N, N) QAI: a yearly cycle with spikes, clouds, shadows and no data."""
    nt = len(dates)
    doy = pd.to_datetime(dates, format="%Y%m%d").dayofyear.values
    cycle = 0.5 - 0.5 * np.cos(2 * np.pi * (doy - 30) / 365.0)                    # 0 in winter, 1 in summer
    amp = 1.0 + rng.random((1, N, N))
    base = 1000 + 2500 * cycle[:, None, None] * amp + rng.normal(0, 60, (nt, N, N))
    boa = np.stack([base * (0.5 + 0.12 * b) + 80 * b for b in range(nb)], axis=1)
    qai = np.zeros((nt, N, N), np.int16)
    spike = rng.random((nt, N, N)) < 0.04
    spike[[0, -1]] = False
    boa[spike[:, None].repeat(nb, 1)] += 3000
    cloud = rng.random((nt, N, N)) < 0.15
    qai[cloud] = 4
    boa[(cloud & (rng.random((nt, N, N)) < 0.7))[:, None].repeat(nb, 1)] += 2500
    qai[rng.random((nt, N, N)) < 0.04] |= 8
    nod = rng.random((nt, N, N)) < 0.02
    qai[nod] = 1
    boa[nod[:, None].repeat(nb, 1)] = -9999
    return np.clip(boa, -9999, 32000).astype(np.int16), qai


@pytest.fixture(scope="module")
def ard(tmp_path_factory):
    root = tmp_path_factory.mktemp("tsa_ard")
    (root / "datacube-definition.prj").write_text(DEFINITION)
    rng = np.random.default_rng(11)
    for tx, ty in TILES:
        folder = root / f"X{tx:04d}_Y{ty:04d}"
        folder.mkdir()
        for sensor, dates, nb in (("SEN2A", DATES_A, 10), ("SEN2B", DATES_B, 10), ("LND08", DATES_L, 6)):
            boa, qai = _series(rng, dates, nb)
            for i, d in enumerate(dates):
                _write(folder / f"{d}_LEVEL2_{sensor}_BOA.tif", boa[i], tx, ty, -9999)
                _write(folder / f"{d}_LEVEL2_{sensor}_QAI.tif", qai[i][None], tx, ty, 1)
    return root


def prm_text(ard, out, extra="", sensors="SEN2A SEN2B"):
    text = BASE.format(ard=Path(ard).as_posix(), out=Path(out).as_posix(), range=RANGE)
    text = text.replace("SENSORS = SEN2A SEN2B", f"SENSORS = {sensors}")
    for line in extra.strip().splitlines():
        key = line.split("=")[0].strip()
        text = "\n".join(l for l in text.splitlines() if l.split("=")[0].strip() != key) + "\n"
    return text + extra


def write_prm(tmp_path, ard, extra="", sensors="SEN2A SEN2B", name="a.prm", out=None):
    out = out if out is not None else tmp_path / "out"
    p = tmp_path / name
    p.write_text(prm_text(ard, out, extra, sensors))
    return p, Path(out)


def read_files(root):
    """{(tile, name): (array, descriptions, band tags, dataset tags)} of every GeoTIFF under root."""
    out = {}
    for f in sorted(Path(root).glob("X*/**/*.tif")):
        with rasterio.open(f) as ds:
            out[(f.parent.name if f.parent.name.startswith("X") else f.parent.parent.name, f.name)] = (
                ds.read(), tuple(ds.descriptions), [ds.tags(i, ns="FORCE") for i in range(1, ds.count + 1)],
                {k: v for k, v in ds.tags(ns="FORCE").items() if k != "Zeit_function"}, ds.profile)
    return out


def same_files(a, b):
    assert sorted(a) == sorted(b), (sorted(set(a) ^ set(b))[:6])
    for k in a:
        x, y = a[k], b[k]
        np.testing.assert_array_equal(x[0], y[0], err_msg=str(k))
        assert x[1] == y[1], k
        assert x[2] == y[2], k
        assert x[3] == y[3], k
        for key in ("width", "height", "count", "dtype", "nodata", "compress", "predictor", "blockxsize", "blockysize", "crs"):
            assert x[4].get(key) == y[4].get(key), (k, key)
        assert x[4]["transform"] == y[4]["transform"], k


# ---- the plain calls ---------------------------------------------------------------------------------------------------------

def by_hand(plan, out_root, tile):
    """What the .prm asks, written as the calls one after the other on the whole tile (no blocks), for the files of ``tile``."""
    prm = plan.prm
    v = prm.values
    args = dict(plan.load.args)
    root = args.pop("root")
    cube = zeit.load_force_ard(root, tiles=[tile], chunks=None, **args).compute()
    w = plan.write_args
    d0, d1 = v["DATE_RANGE"]
    written = []

    def save(res, name, index, **kw):
        written.extend(zeit.save_force_tsa(res, out_root, name=name, index=index, sensors=w["sensors"], target=w["target"],
                                           date_range=w["date_range"], doy_range=w["doy_range"], grid=cube,
                                           subfolders=w["subfolders"], overwrite=True, **kw))

    def i16(x):
        return xr.apply_ufunc(lambda a: np.trunc(np.asarray(a, np.float64)), x, keep_attrs=True)

    for name in v["INDEX"]:
        spec = zeit._force_prm.INDEX_TABLE.get(name)
        if spec is None:
            tss = i16(zeit.force_index(cube, kind="band", bands=[name], name=name))
        elif spec.kind == "differenced":
            tss = i16(zeit.force_index(cube, kind="differenced", bands=list(spec.bands), name=name))
        elif spec.kind == "resistance":
            tss = i16(zeit.force_index(cube, kind="resistance", bands=list(spec.bands), f=spec.params["f"], rbc=spec.params["rbc"], name=name))
        else:
            tss = i16(zeit.force_index(cube, kind="tasseled", bands=list(spec.bands), component=spec.params["component"], name=name))
        if v["OUTPUT_TSS"]:
            save(tss, "TSS", name)
        if v["INTERPOLATE"] == "NONE":
            tsi = tss
        else:
            kw = {}
            if v["INTERPOLATE"] == "RBF":
                kw = dict(sigma=[float(s) for s in v["RBF_SIGMA"]], cutoff=float(v["RBF_CUTOFF"]))
            elif v["INTERPOLATE"] == "MOVING":
                kw = dict(window=float(v["MOVING_MAX"]))
            elif v["INTERPOLATE"] == "HARMONIC":
                f0, f1 = v["HARMONIC_FIT_RANGE"]
                kw = dict(modes=v["HARMONIC_MODES"], trend=bool(v["HARMONIC_TREND"]), fit=(str(f0), str(f1)) if f0 != f1 else None)
            tsi = i16(zeit.interpolate(tss, v["INTERPOLATE"].lower(), step=v["INT_DAY"], start=str(d0), end=str(d1), calendar="force",
                                       nodata=None, **kw))
        if v["OUTPUT_TSI"]:
            save(tsi, "TSI", name)
        if v["OUTPUT_STM"]:
            stm = plain_metrics(tsi, [run_stat(m) for m in v["STM"]])
            save(stm, "STM", name)
        for code, by, trc, cac in (("FBY", "year", "TRY", "CAY"), ("FBQ", "quarter", "TRQ", "CAQ"), ("FBM", "month", "TRM", "CAM"),
                                   ("FBW", "week", "TRW", "CAW"), ("FBD", "doy", "TRD", "CAD")):
            if not (v[f"OUTPUT_{code}"] or v[f"OUTPUT_{trc}"] or v[f"OUTPUT_{cac}"]):
                continue
            stat = run_stat(v["FOLD_TYPE"])
            fold = plain_metrics(tsi, [stat], by=by)
            if by == "year":
                fold = fold.reindex(year=np.arange(d0.year, d1.year + 1))
            else:
                fold = fold.sel({by: run._covered(by, v["DOY_RANGE"])})
            if stat == "count":
                fold = fold.where(fold > 0)
            fold = i16(fold)
            if v[f"OUTPUT_{code}"]:
                save(fold, code, name, metric=stat)
            if v[f"OUTPUT_{trc}"]:
                save(zeit.linear_trend(fold, conf=float(v["TREND_CONF"]), tail=v["TREND_TAIL"].lower(), nodata=None), trc, name)
            if v[f"OUTPUT_{cac}"]:
                save(zeit.cat(fold, penalty=bool(v["CHANGE_PENALTY"]), conf=float(v["TREND_CONF"]), tail=v["TREND_TAIL"].lower(),
                              nodata=None), cac, name)
        if v["OUTPUT_POL"] or v["OUTPUT_TRO"] or v["OUTPUT_CAO"]:
            pol = zeit.polar_metrics(tsi, list(v["POL"]), start=float(v["POL_START_THRESHOLD"]), mid=float(v["POL_MID_THRESHOLD"]),
                                     end=float(v["POL_END_THRESHOLD"]), adaptive=bool(v["POL_ADAPTIVE"]), calendar="force", nodata=None)
            pol = i16(pol.reindex(year=np.arange(d0.year, d1.year + 1)))
            if v["OUTPUT_POL"]:
                save(pol, "POL", name)
            for flag, code, fn in (("OUTPUT_TRO", "TRO", zeit.linear_trend), ("OUTPUT_CAO", "CAO", zeit.cat)):
                if v[flag]:
                    kw = dict(conf=float(v["TREND_CONF"]), tail=v["TREND_TAIL"].lower(), nodata=None)
                    if code == "CAO":
                        kw["penalty"] = bool(v["CHANGE_PENALTY"])
                    src = run._polar_series(pol, prm, code.lower())       # FORCE's series: continuous days, DPV as -DPY
                    res = {m: fn(src.sel(metric=m), **kw) for m in src.metric.values}
                    save(res, code, name, **({"series": pol} if code == "TRO" else {}))
        if v["OUTPUT_PCT"]:
            save(zeit.polar_coordinates(tsi, calendar="force", nodata=None), "PCT", name)
    return written


def plain_metrics(tsi, metrics, **kw):
    """``zeit.temporal_metrics`` plus FORCE's rule: a moment (std, skew, kurtosis) of a period with one value is 0, not no data."""
    res = zeit.temporal_metrics(tsi, list(metrics) + ["count"], nodata=None, **kw)
    cnt = res.sel(metric="count")
    for m in ("std", "skew", "kurtosis"):
        if m in metrics:
            x = res.sel(metric=m)
            res = xr.where(res["metric"] == m, x.where(~(x.isnull() & (cnt > 0)), 0.0), res)
    return res.sel(metric=[m for m in res["metric"].values if m in metrics])


def run_stat(code):
    from zeit._force_prm import _stat

    return _stat(code)


def run_by_hand(plan, out_root):
    for tile in plan.tile_names():
        by_hand(plan, out_root, tile)
    return read_files(out_root)


# the .prm files the executor is compared with the plain calls on
RICH = """INTERPOLATE = RBF
OUTPUT_TSI = TRUE
OUTPUT_STM = TRUE
STM = Q25 Q50 Q75 AVG STD IQR RNG
OUTPUT_FBY = TRUE
OUTPUT_FBM = TRUE
OUTPUT_TRY = TRUE
OUTPUT_CAM = TRUE
DOY_RANGE = 50 300
ABOVE_NOISE = 3
BELOW_NOISE = 1
INDEX = NDVI EVI
"""
POLAR = """INTERPOLATE = MOVING
OUTPUT_TSI = TRUE
OUTPUT_POL = TRUE
OUTPUT_PCT = TRUE
OUTPUT_TRO = TRUE
OUTPUT_CAO = TRUE
POL = DSS DPS VSS VPS IGS VGM
INDEX = NDVI
"""
NONE_FBM = """INTERPOLATE = NONE
OUTPUT_TSI = TRUE
OUTPUT_FBM = TRUE
FOLD_TYPE = Q50
INDEX = NDVI TC-WET
SENSORS = SEN2A
"""


@pytest.mark.parametrize("name,extra,sensors", [("rich", RICH, "SEN2A SEN2B"), ("polar", POLAR, "SEN2A SEN2B"),
                                                ("none_fbm", NONE_FBM, "SEN2A")])
def test_executor_is_the_calls_one_by_one(ard, tmp_path, name, extra, sensors):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prm, out = write_prm(tmp_path, ard, extra, sensors)
        plan = zeit.plan_force_tsa(prm, n_jobs=2)
        report = zeit.force_tsa(prm, n_jobs=2, block_size=5)
        hand = run_by_hand(plan, tmp_path / "hand")
    assert report.ok and sorted(report.done) == sorted(TILE_NAMES)
    assert report.runs[TILE_NAMES[0]].blocks == 4
    same_files(read_files(out), hand)


@pytest.mark.parametrize("code", ["STD", "SKW", "KRT"])
def test_moment_of_one_value_is_0_and_of_none_is_no_data(ard, tmp_path, code):
    extra = f"INTERPOLATE = NONE\nOUTPUT_FBD = TRUE\nFOLD_TYPE = {code}\nINDEX = NDVI\nSENSORS = SEN2B\n"
    prm, out = write_prm(tmp_path, ard, extra, "SEN2B")
    zeit.force_tsa(prm, n_jobs=2, tiles=[TILE_NAMES[0]])
    f = read_files(out)
    data = next(v for k, v in f.items() if k[1].endswith("_FBD.tif"))[0]
    assert data.shape[0] == 365
    seen = [b for b in range(365) if (data[b] != -9999).any()]
    assert len(seen) == 4                                                       # the 4 days of SEN2B: one value each
    assert set(np.unique(data[seen])) == {-9999, 0} and (data[seen] == 0).any()
    empty = [b for b in range(365) if b not in seen]
    assert (data[empty] == -9999).all()


# ---- blocks ------------------------------------------------------------------------------------------------------------------

SMALL = """INTERPOLATE = RBF
OUTPUT_TSI = TRUE
OUTPUT_FBM = TRUE
OUTPUT_TRM = TRUE
OUTPUT_POL = TRUE
OUTPUT_PCT = TRUE
INDEX = NDVI
"""


def test_small_blocks_are_the_one_block(ard, tmp_path):
    prm, out1 = write_prm(tmp_path, ard, SMALL, out=tmp_path / "one")
    zeit.force_tsa(prm, n_jobs=2, tiles=[TILE_NAMES[0]])
    prm2, out2 = write_prm(tmp_path, ard, SMALL, name="b.prm", out=tmp_path / "many")
    rep = zeit.force_tsa(prm2, n_jobs=2, tiles=[TILE_NAMES[0]], block_size=(3, 5))
    assert rep.runs[TILE_NAMES[0]].blocks == 6                                  # 3 x 2 windows of the 8 x 8 tile
    a, b = read_files(out1), read_files(out2)
    assert a and sorted(a) == sorted(b)
    for k in a:
        np.testing.assert_array_equal(a[k][0], b[k][0], err_msg=str(k))
    assert not list(out2.rglob("*.part"))


def test_the_files_are_written_whole_or_not_at_all(ard, tmp_path):
    prm, out = write_prm(tmp_path, ard, SMALL)
    zeit.force_tsa(prm, n_jobs=2, tiles=[TILE_NAMES[1]])
    folder = out / TILE_NAMES[1]
    assert sorted(p.suffix for p in folder.iterdir() if p.is_file()).count(".tif") == 12
    assert len(list(folder.glob(".zeit-force-tsa-*.json"))) == 1
    info = json.loads(next(folder.glob(".zeit-force-tsa-*.json")).read_text())
    assert info["files"] and all((folder / f).is_file() for f in info["files"])


def test_tsi_of_interpolate_none_is_the_series(ard, tmp_path):
    prm, out = write_prm(tmp_path, ard, "INTERPOLATE = NONE\nOUTPUT_TSI = TRUE\nINDEX = NDVI\n")
    zeit.force_tsa(prm, n_jobs=2, tiles=[TILE_NAMES[0]])
    f = read_files(out)
    tss = next(v for k, v in f.items() if k[1].endswith("_TSS.tif"))
    tsi = next(v for k, v in f.items() if k[1].endswith("_TSI.tif"))
    np.testing.assert_array_equal(tss[0], tsi[0])
    assert all(len(d) == 8 and "_" not in d for d in tsi[1])                    # the compact date, no sensor: FORCE's name of a TSI band
    assert all("_SEN2" in d for d in tss[1])


# ---- what is refused ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("extra,key", [
    ("OUTPUT_EXPLODE = TRUE\n", "OUTPUT_EXPLODE"),
    ("REDUCE_PSF = TRUE\n", "REDUCE_PSF"),
    ("OUTPUT_FORMAT = ENVI\n", "OUTPUT_FORMAT"),
    ("INDEX = kNDVI\n", "INDEX"),
    ("FILE_PYTHON = /p.py\nOUTPUT_PYP = TRUE\n", "OUTPUT_PYP"),
    ("ADAPTIVE_RANGE = TRUE\n", "ADAPTIVE_RANGE"),
])
def test_unsupported_is_refused_by_name_before_any_write(ard, tmp_path, extra, key):
    prm, out = write_prm(tmp_path, ard, extra)
    with pytest.raises(ForcePrmUnsupported, match=key):
        zeit.force_tsa(prm, n_jobs=2)
    with pytest.raises(ForcePrmUnsupported, match=key):
        zeit.force_tsa(prm, n_jobs=2, dry_run=True)
    assert not out.exists() or not any(out.rglob("*"))


def test_unknown_tile_is_refused(ard, tmp_path):
    prm, out = write_prm(tmp_path, ard, SMALL)
    with pytest.raises(ValueError, match="X0099_Y0099"):
        zeit.force_tsa(prm, n_jobs=2, tiles=["X0099_Y0099"])
    assert not out.exists() or not any(out.rglob("*"))


def test_resolution_other_than_the_ard_is_refused_per_tile(ard, tmp_path):
    prm, out = write_prm(tmp_path, ard, SMALL + "RESOLUTION = 10\n")
    rep = zeit.force_tsa(prm, n_jobs=2, tiles=[TILE_NAMES[0]])
    assert rep.failed == [TILE_NAMES[0]] and "RESOLUTION" in rep.runs[TILE_NAMES[0]].error
    assert not rep.ok
    assert not list(out.rglob("*.tif")) and not list(out.rglob("*.part"))


# ---- dry run, files in the way, resume ----------------------------------------------------------------------------------------

def test_dry_run_writes_nothing_and_says_what_it_would(ard, tmp_path, capsys):
    prm, out = write_prm(tmp_path, ard, SMALL)
    rep = zeit.force_tsa(prm, n_jobs=2, dry_run=True)
    text = capsys.readouterr().out
    assert rep.dry_run and sorted(rep.planned) == sorted(TILE_NAMES)
    assert "zeit.interpolate" in text and "_NDVI_TSI.tif" in text and TILE_NAMES[0] in text
    assert not out.exists() or not any(out.rglob("*"))
    assert "dry run" in str(rep)


def test_files_that_are_not_ours_are_not_replaced(ard, tmp_path):
    prm, out = write_prm(tmp_path, ard, SMALL)
    plan = zeit.plan_force_tsa(prm)
    victim = run._targets(plan, TILE_NAMES[2])[0]
    victim.parent.mkdir(parents=True)
    victim.write_bytes(b"mine")
    with pytest.raises(FileExistsError):
        zeit.force_tsa(prm, n_jobs=2)
    assert victim.read_bytes() == b"mine" and len(list(out.rglob("*.tif"))) == 1     # nothing else was written
    rep = zeit.force_tsa(prm, n_jobs=2, tiles=[TILE_NAMES[0]], overwrite=True)
    assert rep.ok and rep.done == [TILE_NAMES[0]]


def test_a_failed_tile_does_not_stop_the_batch_and_a_rerun_does_only_it(ard, tmp_path, monkeypatch):
    prm, out = write_prm(tmp_path, ard, SMALL)
    real = run._write_product
    bad = TILE_NAMES[1]

    def boom(sink, *a, **k):
        if sink.tile == bad:
            raise RuntimeError("the disk is full")
        return real(sink, *a, **k)

    monkeypatch.setattr(run, "_write_product", boom)
    rep = zeit.force_tsa(prm, n_jobs=2, block_size=4)
    assert rep.failed == [bad] and sorted(rep.done) == sorted(set(TILE_NAMES) - {bad}) and not rep.ok
    assert "disk is full" in rep.runs[bad].error
    folder = out / bad
    assert not list(folder.glob("*.tif")) and not list(folder.glob("*.part")) and not list(folder.glob(".zeit-force-tsa-*"))
    marks = {t: (out / t).glob(".zeit-force-tsa-*.json") for t in TILE_NAMES if t != bad}
    assert all(len(list(m)) == 1 for m in marks.values())
    monkeypatch.setattr(run, "_write_product", real)
    stamp = {t: [p.stat().st_mtime_ns for p in sorted((out / t).glob("*.tif"))] for t in TILE_NAMES if t != bad}
    rep2 = zeit.force_tsa(prm, n_jobs=2, block_size=4)
    assert rep2.ok and rep2.done == [bad] and sorted(rep2.skipped) == sorted(set(TILE_NAMES) - {bad})
    assert {t: [p.stat().st_mtime_ns for p in sorted((out / t).glob("*.tif"))] for t in stamp} == stamp   # the done tiles were not touched
    assert len(list((out / bad).glob("*.tif"))) == 12


def test_another_prm_in_the_same_folder_is_not_skipped_by_the_marker(ard, tmp_path):
    prm, out = write_prm(tmp_path, ard, SMALL)
    zeit.force_tsa(prm, n_jobs=2, tiles=[TILE_NAMES[0]])
    prm2, _ = write_prm(tmp_path, ard, SMALL.replace("RBF", "MOVING"), name="b.prm")
    with pytest.raises(FileExistsError):                                       # the files are there, but of another run
        zeit.force_tsa(prm2, n_jobs=2, tiles=[TILE_NAMES[0]])
    rep = zeit.force_tsa(prm2, n_jobs=2, tiles=[TILE_NAMES[0]], overwrite=True)
    assert rep.done == [TILE_NAMES[0]]


def test_empty_tile_and_fail_if_empty(ard, tmp_path):
    late = SMALL.replace("INDEX = NDVI", "INDEX = NDVI\nSENSORS = LND09\n")
    prm, out = write_prm(tmp_path, ard, late + "FAIL_IF_EMPTY = FALSE\n")
    rep = zeit.force_tsa(prm, n_jobs=2, tiles=[TILE_NAMES[0]])
    assert rep.empty == [TILE_NAMES[0]] and rep.ok and not list(out.rglob("*.tif"))
    prm2, _ = write_prm(tmp_path, ard, late + "FAIL_IF_EMPTY = TRUE\n", name="b.prm")
    rep2 = zeit.force_tsa(prm2, n_jobs=2, tiles=[TILE_NAMES[0]])
    assert rep2.failed == [TILE_NAMES[0]] and not rep2.ok


def test_on_error_stop_raises_with_the_report(ard, tmp_path):
    prm, out = write_prm(tmp_path, ard, SMALL + "RESOLUTION = 10\nREAD_ERROR_PRIMARY = STOP\n")
    with pytest.raises(run.ForceTsaFailed) as e:
        zeit.force_tsa(prm, n_jobs=2)
    assert e.value.report.stopped and len(e.value.report.failed) == 1             # the first tile stopped the batch


# ---- the command line --------------------------------------------------------------------------------------------------------

def _cli(monkeypatch, *argv):
    from zeit import cli

    monkeypatch.setattr(sys, "argv", ["zeit", "force-tsa", *argv])
    cli.main()


def test_cli_runs_a_file(ard, tmp_path, monkeypatch, capsys):
    prm, out = write_prm(tmp_path, ard, SMALL)
    _cli(monkeypatch, str(prm), "--jobs", "2", "--tiles", TILE_NAMES[0])
    assert "1 done" in capsys.readouterr().out and len(list((out / TILE_NAMES[0]).glob("*.tif"))) == 12
    _cli(monkeypatch, str(prm), "--jobs", "2", "--tiles", TILE_NAMES[0])         # again: skipped, still success
    assert "1 skipped" in capsys.readouterr().out
    _cli(monkeypatch, str(prm), "--dry-run")
    assert "would be written" in capsys.readouterr().out


def test_cli_exits_with_1_when_a_tile_failed_or_the_file_is_refused(ard, tmp_path, monkeypatch, capsys):
    prm, out = write_prm(tmp_path, ard, SMALL + "RESOLUTION = 10\n")
    with pytest.raises(SystemExit) as e:
        _cli(monkeypatch, str(prm), "--jobs", "2", "--tiles", TILE_NAMES[0])
    assert e.value.code == 1 and "failed" in capsys.readouterr().out
    prm2, _ = write_prm(tmp_path, ard, "OUTPUT_EXPLODE = TRUE\n", name="b.prm")
    with pytest.raises(SystemExit) as e:
        _cli(monkeypatch, str(prm2))
    assert e.value.code == 1 and "OUTPUT_EXPLODE" in capsys.readouterr().out
