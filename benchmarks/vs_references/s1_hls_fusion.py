"""Phase 36a: Sentinel-1 and HLS in one alert, against each alone, on the areas of s1_monitor.py (its cubes first).

    python s1_hls_fusion.py download [site ...]   # free HLS of 2020 and 2021, Planetary Computer
    python s1_hls_fusion.py measure [site ...]    # every setting, one JSON per area
    python s1_hls_fusion.py table                 # the setting of each area chosen on the others of its region

A loss is in standard errors of the prediction of the pixel's own model (HLS: one year of training, 2020), and each
sensor has a CUSUM, S = max(0, S + min(z, cap) - k). "sum": one CUSUM over the dates of both. "either": the first of the two
to pass its own limit. 2021 is monitored. Result in IDEAS.md: the two together do not beat the better one in each place.
"""
import itertools
import json
import sys
import time

import pyexpat  # noqa: F401 - before rasterio's own DLLs on Windows
import dask
import numpy as np
import xarray as xr
from scipy import special

import s1_monitor as b
import zeit

J = 4
LIM = (4, 6, 8, 10, 12, 16, 20, 25, 30, 40, 60, 90, 130, 200, 300)
D0 = b.START
END = np.datetime64("2022-01-01")


def losses(x, t, order=1):
    """(dates, cells) of the losses in standard deviations after the training, NaN where there is no observation or model."""
    train = t < D0
    w = 2 * np.pi * (t - t.astype("datetime64[Y]")).astype(int) / 365.25
    a = np.stack([np.ones(len(t))] + [f(k * w) for k in range(1, order + 1) for f in (np.sin, np.cos)], 1)
    y, ok = x[train], np.isfinite(x[train])
    at = a[train]
    m = np.einsum("tc,ti,tj->cij", ok, at, at, optimize=True)
    v = np.einsum("tc,ti->ci", np.where(ok, y, 0), at, optimize=True)
    n, p = ok.sum(0), a.shape[1]
    good = n >= p + 5
    beta = np.zeros((x.shape[1], p))
    beta[good] = np.linalg.solve(m[good] + 1e-9 * np.eye(p), v[good][..., None])[..., 0]
    r = x - a @ beta.T
    sd = np.sqrt(np.nansum(r[train] ** 2, 0) / np.maximum(n - p, 1))
    inv = np.zeros_like(m)
    inv[good] = np.linalg.inv(m[good] + 1e-9 * np.eye(p))
    lev = np.einsum("ti,cij,tj->tc", a[~train], inv, a[~train], optimize=True)
    z = np.where(good & (sd > 0), -r[~train] / np.where(sd > 0, sd * np.sqrt(1 + lev), 1), np.nan)
    df = np.maximum(n - p, 1).astype(float)
    out = -special.ndtri(np.clip(special.stdtr(df, -np.abs(z)), 1e-300, 1)) * np.sign(z)
    return out, t[~train], good


def firsts(z, t, k, cap, limits):
    """(limits, cells) of the day of 2021 on which the sum passes each limit, 999 where it does not."""
    s, S = np.zeros(z.shape[1]), np.empty(z.shape, "f4")
    for i, q in enumerate(z):
        s = np.where(np.isfinite(q), np.maximum(0, s + np.minimum(q, cap) - k), s)
        S[i] = s
    day = (t - D0).astype(int)
    return np.stack([np.where((S > h).any(0), day[(S > h).argmax(0)], 999) for h in limits])


def optical(name, like, forest):
    """NDVI and NBR less the median of the forest on the date, one observation a day, on the cells of the radar."""
    z = np.load(b.DATA / "hls" / f"{name}.npz")
    v = z["v"].astype("f4")
    v[v == -32768] = np.nan
    v = np.where((v > 0).all(1, keepdims=True), v, np.nan)
    day, inv = np.unique(z["t"].astype("datetime64[D]"), return_inverse=True)
    out = {}
    for label, other in (("NDVI", 0), ("NBR", 2)):
        i = (v[:, 1] - v[:, other]) / (v[:, 1] + v[:, other])
        with np.errstate(all="ignore"):
            i = np.stack([np.nanmean(i[inv == d], 0) for d in range(len(day))])
        da = xr.DataArray(i.astype("f4"), dims=("time", "y", "x"), coords={"time": day.astype("datetime64[ns]"), "y": z["y"], "x": z["x"]})
        da = zeit.load_raster(da.rio.write_crs(int(z["epsg"])).rio.write_nodata(np.nan), like=like, resampling="average").values
        clear = np.isfinite(da[:, forest])
        med = np.array([np.nanmedian(d[c]) if c.mean() > .02 else np.nan for d, c in zip(da[:, forest], clear)])
        out[label] = da[:, forest] - med[:, None]
    return out, day


def download(sites):
    dask.config.set(scheduler="threads", num_workers=J)
    bands = ["red", "nir", "swir2"]
    (b.DATA / "hls").mkdir(parents=True, exist_ok=True)
    for name in sites:
        path = b.DATA / "hls" / f"{name}.npz"
        if path.exists():
            continue
        lon, lat = b.SITES[name]
        cubes, start = [], time.time()
        for year in (2020, 2021):
            c = zeit.build_time_series(
                source="planetary_computer", collection=["hls2-l30", "hls2-s30"], start_date=f"{year}-01-01", end_date=f"{year}-12-31",
                bbox=[round(v, 4) for v in (lon - .025, lat - .025, lon + .025, lat + .025)], bands=bands, cloud_cover_max=80,
                resolution=30, epsg=32700 + int((lon + 180) // 6) + 1, chunksize=512).sel(band=bands)
            cubes.append(c.compute())
        x, y = cubes[0].x.values, cubes[0].y.values
        assert np.array_equal(x, cubes[1].x) and np.array_equal(y, cubes[1].y), "the two years are on different grids"
        v = np.concatenate([c.values for c in cubes])
        v = np.where(np.isfinite(v), np.clip(np.round(v * 1e4), -32000, 32000), -32768).astype("i2")
        np.savez_compressed(path, v=v, t=np.concatenate([c.time.values for c in cubes]), x=x, y=y, epsg=c.rio.crs.to_epsg())
        print(name, v.shape, f"{time.time() - start:.0f} s", flush=True)


def measure(sites):
    for name in sites:
        cube = zeit.load_raster(b.DATA / f"{name}.zarr").load()
        with np.load(b.DATA / f"{name}_reference.npz") as r:
            forest, lost, intact, _, _ = b.references(cube, r["loss"], r["radd"], r["tree"] if name.startswith("dry") else None)
        radar = b.recipe(cube, forest, J)
        t = radar.time.values.astype("datetime64[D]")
        keep = t < END
        zr, tr, _ = losses(radar.values[keep][:, forest].astype("f8"), t[keep])
        like = radar.isel(time=0, drop=True)
        like = like.rio.write_transform(like.rio.transform(recalc=True))
        idx, to = optical(name, like, forest)
        zo = {n: losses(v.astype("f8"), to) for n, v in idx.items()}
        L, F = lost[forest], intact[forest]
        rows = []

        def add(what, setting, first):
            hit = first < 999
            rows.append(dict(site=name, what=what, p=setting, found=100 * float(hit[L].mean()), false=100 * float(hit[F].mean()),
                             day=float(np.minimum(first[L], 365).mean())))

        for k, cap in itertools.product((1, 1.5, 2, 3), (3, 6, 99)):
            R = firsts(zr, tr, k, cap, LIM)
            for h, f in zip(LIM, R):
                add("radar", (k, cap, h), f)
            for n, (z, tz, _) in zo.items():
                O = firsts(z, tz, k, cap, LIM)
                order = np.argsort(np.concatenate([tr, tz]), kind="stable")
                B = firsts(np.concatenate([zr, z])[order], np.concatenate([tr, tz])[order], k, cap, LIM)
                for h, f, g in zip(LIM, O, B):
                    add(n, (k, cap, h), f)
                    add("sum " + n, (k, cap, h), g)
                for (i, h), (j, g) in itertools.product(enumerate(LIM), enumerate(LIM)):
                    add("either " + n, (k, cap, h, g), np.minimum(R[i], O[j]))
        json.dump(rows, open(b.DATA / "hls" / f"fusion_{name}.json", "w"))
        print(name, "radar dates", len(tr), "optical dates", len(zo["NDVI"][1]), "clear in 2021, median",
              int(np.median(np.isfinite(zo["NDVI"][0]).sum(0))), "cells with an optical model %.2f" % zo["NDVI"][2].mean(),
              "NDVI loss of the cleared, last quarter (sd) %.1f" % np.nanmedian(zo["NDVI"][0][zo["NDVI"][1] >= np.datetime64("2021-10-01")][:, L]), flush=True)


def table():
    found = {}
    for path in (b.DATA / "hls").glob("fusion_*.json"):
        for r in json.loads(path.read_text()):
            found.setdefault(r["what"], {}).setdefault(r["site"], {})[tuple(r["p"])] = (r["found"], r["false"], r["day"])
    sites = sorted(found["radar"])
    for region, dry in (("Amazon", False), ("dry Chaco", True)):
        own = [s for s in sites if s.startswith("dry") == dry]
        print(region, *own)
        for limit in (.3, 1, 3):
            for what, by in sorted(found.items()):
                settings = sorted(by[own[0]])
                a = np.array([[by[s][p] for p in settings] for s in own])
                held = []
                for i in range(len(own)):
                    m = np.delete(a, i, 0).mean(0)
                    held.append(a[i, np.argmax(np.where(m[:, 1] <= limit, m[:, 0], -1))])
                held = np.array(held)
                print(f"  <= {limit}% {what:12s} found {held[:, 0].mean():5.1f} false {held[:, 1].mean():4.2f} day {held[:, 2].mean():4.0f} |",
                      " ".join(f"{p:.0f}/{q:.1f}" for p, q in held[:, :2]))


if __name__ == "__main__":
    what, sites = sys.argv[1], sys.argv[2:] or list(b.SITES)
    table() if what == "table" else {"download": download, "measure": measure}[what](sites)
