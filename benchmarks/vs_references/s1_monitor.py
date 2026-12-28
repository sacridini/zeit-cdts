"""zeit.monitor (EWMACD) on real Sentinel-1 series, one image at a time, against the forest loss of Hansen et al. (2013) and the
RADD alerts of Reiche et al. (2021). Phase 34h of IDEAS.md and the Sentinel-1 section of docs/tutorials/monitoring.md.

    python benchmarks/vs_references/s1_monitor.py download --project MY_PROJECT     # once: free, the project is for Earth Engine
    python benchmarks/vs_references/s1_monitor.py                                   # the table
    python benchmarks/vs_references/s1_monitor.py run --sites new3 new5             # some areas

Two areas of docs/tutorials/sentinel1.md, on which the settings were chosen, and six drawn at random (``draw``) in the Amazon.
Planetary Computer's ``sentinel-1-rtc`` (gamma0, linear power), one relative orbit and pass, July 2019 to June 2022: trained up
to 2020, then each image of 2021 and 2022 alone, on cells of 50 m, with Lee's filter, which sees one date at a time.

Four more squares (``dry1`` to ``dry4``) are in the dry Chaco (RESOLVE's ecoregion), drawn in the same way (seed 20261229, tree
cover of 25% or more in 2000 as the forest). RADD does not cover them, and their orbit stops with Sentinel-1B in December 2021.

- found: cells that Hansen's map has as lost in 2021, confirmed by the end of 2021;
- false: cells lost in neither map, confirmed at any time in the 18 months. RADD has none by definition;
- false_hansen: the same, for the cells never lost in Hansen's map alone;
- lag: the median of the days from the date of RADD's alert to the confirmation, where both have one in 2021.

Hansen's map comes from Landsat and gives the year only: this is a comparison, not an accuracy. ``bayes`` is a prototype on the
idea of RADD and of the R package bayts (Reiche et al. 2015, 2018), not a port of either; ``cusum`` is a prototype too.
"""
import pyexpat  # noqa: F401  (on Windows, load the environment's libexpat before rasterio can find another one)
import argparse
import io
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DATA = Path(os.environ.get("ZEIT_S1_MONITOR", ROOT / "build" / "s1_monitor"))
CELL = 5                    # pixels of 10 m on a side
ENL = 4.1                   # measured on the intact forest of the first area
FOREST_DB = -14.5           # mean VH of the training period: forest above, pasture below
START = np.datetime64("2021-01-01")
# lon and lat of the centre of each square of 0.05 degrees
SITES = {"tutorial_para": (-55.175, -8.375), "tutorial_rondonia": (-62.875, -8.775),
         "new1": (-53.5592, -9.6559), "new2": (-62.9496, -8.3751), "new3": (-60.0561, -11.7239),
         "new4": (-53.2252, -6.0112), "new5": (-53.8224, -3.3112), "new6": (-60.2323, -5.4635),
         "dry1": (-59.3469, -19.5314), "dry2": (-60.0452, -18.7317), "dry3": (-59.1371, -19.7522), "dry4": (-59.6096, -21.0599)}


# -- data ------------------------------------------------------------------------------------------------------------------

def _maps(ee):
    hansen = ee.Image("UMD/hansen/global_forest_change_2025_v1_13")
    radd = ee.ImageCollection("projects/radar-wur/raddalert/v1").filterMetadata("geography", "equals", "sa")
    return hansen, radd


def draw(ee, n=6):
    """The new areas: the first ``n`` of 3000 random squares of the Amazon with 10 to 40% of RADD's primary forest lost in
    2021 and at least 40% of it still there."""
    hansen, radd = _maps(ee)
    base = ee.Image(radd.filterMetadata("layer", "equals", "forest_baseline_2019").first()).select(0).unmask(0).gt(0)
    loss = hansen.select("lossyear").unmask(0)
    kept = loss.eq(0).And(hansen.select("treecover2000").gte(70)).And(base)
    image = ee.Image.cat(loss.eq(21).And(base).rename("lost"), kept.rename("kept"))
    rng = np.random.default_rng(20261228)
    lon, lat = rng.uniform(-72, -48, 3000), rng.uniform(-12.5, -1, 3000)
    rows = []
    for s in range(0, 3000, 500):
        squares = [ee.Feature(ee.Geometry.Rectangle([a - .025, b - .025, a + .025, b + .025]), {"i": i})
                   for i, (a, b) in enumerate(zip(lon[s:s + 500].tolist(), lat[s:s + 500].tolist()), s)]
        out = image.reduceRegions(collection=ee.FeatureCollection(squares), reducer=ee.Reducer.mean(), scale=60, tileScale=4)
        rows += out.reduceColumns(ee.Reducer.toList(3), ["i", "lost", "kept"]).get("list").getInfo()
    fit = [int(i) for i, lost, stay in sorted(rows) if 0.10 <= lost <= 0.40 and stay >= 0.4]
    return [(round(float(lon[i]), 4), round(float(lat[i]), 4)) for i in fit[:n]]


def download(ee, name, workers=8):
    """The cube of an area and, on its grid, the year of loss and the RADD alerts. What is there is kept."""
    import dask
    import requests

    import zeit
    lon, lat = SITES[name]
    epsg, path, reference = 32700 + int((lon + 180) // 6) + 1, DATA / f"{name}.zarr", DATA / f"{name}_reference.npz"
    if not path.exists():
        cube = zeit.build_time_series(
            source="planetary_computer", collection="sentinel-1-rtc", bands=["vv", "vh"],
            bbox=[round(v, 4) for v in (lon - .025, lat - .025, lon + .025, lat + .025)], start_date="2019-07-01",
            end_date="2022-06-30", epsg=epsg, resolution=10, relative_orbit="auto")
        with dask.config.set(scheduler="threads", num_workers=workers):
            cube = cube.load()
        zeit.save_raster(cube, path)
    if not reference.exists():
        cube = zeit.load_raster(path)
        x, y = cube.x.values, cube.y.values
        hansen, radd = _maps(ee)
        radd = radd.filterMetadata("layer", "equals", "alerts").sort("system:time_end", False).first()
        image = ee.Image.cat(hansen.select("lossyear").unmask(0).toInt32().rename("loss"),
                             radd.select("Date").unmask(0).toInt32().rename("radd"),
                             hansen.select("treecover2000").unmask(0).toInt32().rename("tree"))
        url = image.getDownloadURL({"format": "NPY", "crs": f"EPSG:{epsg}", "dimensions": [len(x), len(y)],
                                    "crs_transform": [10, 0, float(x[0]) - 5, 0, -10, float(y[0]) + 5]})
        answer = requests.get(url, timeout=120)
        answer.raise_for_status()
        a = np.load(io.BytesIO(answer.content))
        np.savez_compressed(reference, **{n: a[n] for n in a.dtype.names})
    print(name, "ready", flush=True)


# -- the reference on the cells --------------------------------------------------------------------------------------------

def whole(mask, k=CELL):
    """The cells that ``mask`` covers completely."""
    ny, nx = (n // k * k for n in mask.shape)
    return mask[:ny, :nx].reshape(ny // k, k, nx // k, k).all((1, 3))


def references(cube, loss, radd, tree=None):
    """The forest at the end of 2020, the cells lost in 2021, those intact (both maps; Hansen alone) and the day of RADD's
    alert, from 1 January 2021. The forest is told by its mean VH, or by ``tree``, the tree cover in 2000 (%)."""
    import zeit
    vh = cube.sel(time=slice(None, "2020-12-31"), band="vh").coarsen(y=CELL, x=CELL, boundary="trim").mean()
    forest = zeit.to_db(vh.mean("time")).values > FOREST_DB if tree is None else whole(tree >= 25)
    forest &= whole(~((loss > 0) & (loss < 21)))
    year = (2000 + radd // 1000 - 1970).astype("datetime64[Y]").astype("datetime64[D]")
    day = np.where(radd > 0, (year - START).astype(int) + radd % 1000 - 1, np.nan)
    ny, nx = forest.shape
    day = day[CELL // 2::CELL, CELL // 2::CELL][:ny, :nx]
    return forest, whole(loss == 21) & forest, whole((loss == 0) & (radd == 0)) & forest, whole(loss == 0) & forest, day


def score(first, lost, intact, intact_hansen, radd):
    lag = (first - radd)[lost & np.isfinite(first) & (radd >= 0) & (radd < 365)]
    return dict(found=100 * float((first[lost] < 365).mean()), false=100 * float(np.isfinite(first[intact]).mean()),
                false_hansen=100 * float(np.isfinite(first[intact_hansen]).mean()),
                lag=float(np.median(lag)) if lag.size else np.nan)


# -- the detectors ---------------------------------------------------------------------------------------------------------

def decibels(s, jobs):
    import zeit
    return zeit.to_db(zeit.speckle_filter(s, "lee", enl=ENL, n_jobs=jobs).coarsen(y=CELL, x=CELL, boundary="trim").mean())


def vh_alone(s, forest, jobs):
    return decibels(s, jobs).sel(band="vh", drop=True)


def recipe(s, forest, jobs):
    """The mean of VV and VH in decibels, less the median of the forest of the image on the date."""
    import zeit
    return zeit.spatial_normalize(decibels(s, jobs).mean("band"), region=max(forest.shape), percentile=50, mask=forest, n_jobs=jobs)


def monitored(cube, forest, prepare, jobs, **options):
    """The day each cell was first confirmed. Every image is prepared and given alone, as if it had just come."""
    import zeit
    mon = zeit.monitor(prepare(cube.sel(time=slice(None, "2020-12-31")), forest, jobs), train_end=2021, mask=forest,
                       n_jobs=jobs, **options)
    first = np.full(forest.shape, np.nan)
    for t in cube.time.sel(time=slice("2021-01-01", None)).values:
        alert = mon.update(prepare(cube.sel(time=[t]), forest, jobs)).alert.values
        first[(alert == 2) & np.isnan(first)] = (t.astype("datetime64[D]") - START).astype(int)
    return first


def bayes(cube, forest, jobs, drop=2.0, confirm=0.975, days=90):
    """The prototype. Each date says how likely the cell is to be cleared: its VH and VV under a normal distribution with the
    mean and deviation of its training, against the same distribution ``drop`` dB lower. A probability above 0.5 opens an
    alert; the next dates update it by Bayes' rule until it passes ``confirm``, falls below 0.5, or ``days`` go by."""
    x = decibels(cube, jobs).transpose("time", "band", "y", "x").values[:, :, forest].astype(np.float64)
    t = cube.time.values.astype("datetime64[D]")
    train = t < START
    middle = np.nanmedian(x, 2, keepdims=True)
    x -= middle - np.median(middle[train], 0, keepdims=True)
    mean, sd = np.nanmean(x[train], 0), np.nanstd(x[train], 0, ddof=1)
    z = (x[~train] - mean) / sd
    ratio = (0.5 * (z**2 - (z + drop / sd) ** 2)).sum(1)
    chance = np.clip(1 / (1 + np.exp(-np.clip(ratio, -30, 30))), 0.1, 0.9)
    n = chance.shape[1]
    p, opened, since, first = np.zeros(n), np.zeros(n, bool), np.zeros(n), np.full(n, np.nan)
    for q, day in zip(chance, (t[~train] - START).astype(int)):
        begins = ~opened & (q > 0.5)
        p = np.where(opened, p * q / (p * q + (1 - p) * (1 - q)), np.where(begins, q, 0))
        since[begins] = day
        opened |= begins
        first[opened & (p >= confirm) & np.isnan(first)] = day
        closes = opened & np.isnan(first) & ((p < 0.5) | (day - since > days))
        opened &= ~closes
        p[closes] = 0
    out = np.full(forest.shape, np.nan)
    out[forest] = first
    return out


def cusum(cube, forest, jobs, slack=1.0, limit=8.0):
    """The one-sided CUSUM of Page (1954) on the same recipe: the residuals from a harmonic model of the training, in its
    standard deviations, add up while they are losses of more than ``slack``; an alert when the sum passes ``limit``."""
    x = recipe(cube, forest, jobs).values[:, forest].astype(np.float64)
    t = cube.time.values.astype("datetime64[D]")
    train = t < START
    angle = 2 * np.pi * (t - t.astype("datetime64[Y]")).astype(int) / 365.25
    a = np.stack([np.ones(len(t)), np.sin(angle), np.cos(angle)], 1)
    r = x - a @ np.linalg.lstsq(a[train], x[train], rcond=None)[0]
    loss = -r / np.sqrt((r[train] ** 2).sum(0) / (train.sum() - 3))
    total, first = np.zeros(x.shape[1]), np.full(x.shape[1], np.nan)
    for q, day in zip(loss[~train], (t[~train] - START).astype(int)):
        total = np.maximum(0, total + q - slack)
        first[(total > limit) & np.isnan(first)] = day
    out = np.full(forest.shape, np.nan)
    out[forest] = first
    return out


DETECTORS = {
    "EWMACD, VH, order=2, sigmas=3": lambda c, f, j: monitored(c, f, vh_alone, j, order=2, sigmas=3),
    "EWMACD, VH, order=1, sigmas=6": lambda c, f, j: monitored(c, f, vh_alone, j, order=1, sigmas=6),
    "EWMACD, the recipe, order=1, sigmas=6": lambda c, f, j: monitored(c, f, recipe, j, order=1, sigmas=6),
    "Bayesian prototype": bayes,
    "CUSUM prototype": cusum,
}


def run(names, jobs):
    import pandas as pd

    import zeit
    rows = []
    for name in names:
        cube = zeit.load_raster(DATA / f"{name}.zarr").load()
        with np.load(DATA / f"{name}_reference.npz") as r:
            forest, *truth, day = references(cube, r["loss"], r["radd"], r["tree"] if name.startswith("dry") else None)
        radd = np.where((day >= 0) & (day <= 545), day, np.nan)          # up to 30 June 2022
        if not name.startswith("dry"):
            rows.append(dict(site=name, detector="RADD", **score(radd, *truth, day)))
        for label, detect in DETECTORS.items():
            rows.append(dict(site=name, detector=label, **score(detect(cube, forest, jobs), *truth, day)))
        print(f"{name}: {int(truth[0].sum())} cells lost, {int(truth[1].sum())} intact", flush=True)
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n", table.pivot(index="site", columns="detector", values="found").round(1).T.to_string())
    print("\n", table.pivot(index="site", columns="detector", values="false").round(2).T.to_string())
    for kind, label in (("new", "Amazon"), ("dry", "dry Chaco")):
        new = table[table.site.str.startswith(kind)]
        if new.empty:
            continue
        print(f"\nmean of the areas drawn in the {label}\n", new.groupby("detector")[["found", "false", "false_hansen", "lag"]].mean().round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", nargs="?", choices=("run", "download", "draw"), default="run")
    ap.add_argument("--sites", nargs="+", choices=list(SITES), default=list(SITES))
    ap.add_argument("--project", help="the Earth Engine project (download and draw)")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    if a.what == "run":
        run(a.sites, a.jobs)
    else:
        import ee
        ee.Initialize(project=a.project)
        if a.what == "draw":
            print(draw(ee))
        else:
            DATA.mkdir(parents=True, exist_ok=True)
            for site in a.sites:
                download(ee, site, a.jobs)
