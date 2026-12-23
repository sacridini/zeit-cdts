"""Generate the numbers and figures of the Sentinel-1 tutorial (docs/tutorials/sentinel1.md).

Every figure is produced by running Zeit on real Sentinel-1 data, with the calls the tutorial shows, so the numbers
quoted there can be checked by running this script. From the repository root:

    python docs/scripts/make_sentinel1_figures.py download              # the cubes, once (free, no account)
    python docs/scripts/make_sentinel1_figures.py download flood        # one of them
    python docs/scripts/make_sentinel1_figures.py                       # every figure
    python docs/scripts/make_sentinel1_figures.py s1_flood              # a subset

The cubes are written to ``build/docs_sentinel1/``, or the folder ``ZEIT_DOCS_S1`` points at. They are Planetary
Computer's ``sentinel-1-rtc`` (gamma0, linear power) over a clearing in the southwest of Para, another in
Rondonia that the radar hardly sees, crops in Mato Grosso and the
flood of May 2024 around Porto Alegre, and the clear observations of Sentinel-2 over the first. The dates of the
clearings are compared with two independent maps read from Earth Engine (``download reference``, with your project in
``ZEIT_DOCS_GEE_PROJECT``; the comparison is skipped without it): the year of forest loss of Hansen et al. (2013), from
Landsat, and the RADD alerts of Reiche et al. (2021), from Sentinel-1.

The style, the ``save`` helper and the thumbnails follow ``make_figures.py``.
"""

import pyexpat  # noqa: F401  (on Windows, load the environment's libexpat before rasterio can find another one)
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT)]
DATA = Path(os.environ.get("ZEIT_DOCS_S1", ROOT / "build" / "docs_sentinel1"))

CUBES = {
    "forest": dict(collection="sentinel-1-rtc", bands=["vv", "vh"], bbox=[-55.20, -8.40, -55.15, -8.35],
                   start_date="2019-07-01", end_date="2022-06-30", epsg=32721, resolution=10, relative_orbit="auto"),
    "slash": dict(collection="sentinel-1-rtc", bands=["vv", "vh"], bbox=[-62.90, -8.80, -62.85, -8.75],
                  start_date="2019-07-01", end_date="2022-06-30", epsg=32720, resolution=10, relative_orbit="auto"),
    "crops": dict(collection="sentinel-1-rtc", bands=["vv", "vh"], bbox=[-55.86, -12.80, -55.80, -12.74],
                  start_date="2020-09-01", end_date="2021-08-31", epsg=32721, resolution=10, relative_orbit="auto"),
    "flood": dict(collection="sentinel-1-rtc", bands=["vv", "vh"], bbox=[-51.40, -30.08, -51.20, -29.90],
                  start_date="2023-09-01", end_date="2024-06-30", epsg=32722, resolution=20, relative_orbit="auto"),
    "optical": dict(collection="sentinel-2-l2a", bands=["red"], bbox=[-55.20, -8.40, -55.15, -8.35],
                    start_date="2021-01-01", end_date="2021-12-31", epsg=32721, resolution=60, cloud_cover_max=100),
}


def download_reference(name):
    """The year of forest loss (Hansen et al.) and the date of the RADD alert on the grid of a cube."""
    import io

    import ee
    import numpy as np
    import requests

    import zeit
    ee.Initialize(project=os.environ["ZEIT_DOCS_GEE_PROJECT"])
    c = zeit.load_raster(DATA / f"{name}.zarr")
    x, y, epsg = c.x.values, c.y.values, CUBES[name]["epsg"]
    loss = ee.Image("UMD/hansen/global_forest_change_2025_v1_13").select("lossyear").unmask(0).toInt32()
    radd = (ee.ImageCollection("projects/radar-wur/raddalert/v1").filterMetadata("layer", "equals", "alerts")
            .filterMetadata("geography", "equals", "sa").sort("system:time_end", False).first())
    image = ee.Image.cat(loss.rename("loss"), radd.select("Date").unmask(0).toInt32().rename("radd"),
                         radd.select("Alert").unmask(0).toInt32().rename("radd_confidence"))
    url = image.getDownloadURL({
        "format": "NPY", "crs": f"EPSG:{epsg}", "dimensions": [len(x), len(y)],
        "crs_transform": [10, 0, float(x[0]) - 5, 0, -10, float(y[0]) + 5]})
    a = np.load(io.BytesIO(requests.get(url, timeout=120).content))
    np.savez_compressed(DATA / f"{name}_reference.npz", **{n: a[n] for n in a.dtype.names})


def download(names):
    import dask

    import zeit
    DATA.mkdir(parents=True, exist_ok=True)
    if "reference" in names:
        for name in ("forest", "slash"):
            download_reference(name)
    for name in [n for n in names if n != "reference"] or ([] if names else CUBES):
        path = DATA / f"{name}.zarr"
        if path.exists():
            continue
        t = time.perf_counter()
        cube = zeit.build_time_series(source="planetary_computer", **CUBES[name])
        print(name, dict(cube.sizes), cube.attrs.get("orbit"), flush=True)
        with dask.config.set(scheduler="threads", num_workers=int(os.environ.get("ZEIT_DOCS_WORKERS", 4))):
            cube = cube.load()
        zeit.save_raster(cube, path)
        print(name, f"{time.perf_counter() - t:.0f} s", flush=True)


# ---------------------------------------------------------------------------
N_JOBS = 8
NUMBERS, _C = {}, {}
# rows and columns of intact forest, for the number of looks
FOREST_BLOCK = {"forest": (285, 345, 210, 270), "slash": (60, 90, 140, 170)}
CELL = (128, 160)                        # the 30 m cell whose series is plotted: row, column
WATER_DB = -14
FOREST_DB = -14.5                        # VH, mean of 2020: forest above, pasture below


def note(key, value):
    NUMBERS[key] = value
    print(f"  {key} = {value}")


def cube(name):
    if name not in _C:
        import zeit
        _C[name] = zeit.load_raster(DATA / f"{name}.zarr").load()
    return _C[name]


def share(mask, k):
    """The cells of ``k`` x ``k`` pixels that ``mask`` covers completely."""
    import numpy as np
    ny, nx = (n // k * k for n in mask.shape)
    return mask[:ny, :nx].reshape(ny // k, k, nx // k, k).all((1, 3)) if k > 1 else np.asarray(mask)


def omnibus_2021(name="forest", k=3, per_date=False):
    """The change test of 2021 on cells of ``k`` pixels, as the tutorial calls it."""
    import zeit
    if (name, k, per_date) not in _C:
        year = cube(name).sel(time="2021")
        if k > 1:
            year = year.coarsen(y=k, x=k, boundary="trim").mean()
        enl = zeit.estimate_enl(year, region=tuple(v // k for v in FOREST_BLOCK[name]))["enl"]["vv"]
        note(f"{name}_enl_{k}", round(enl, 1))
        t = time.perf_counter()
        _C[name, k, per_date] = zeit.omnibus(year, enl=enl, alpha=0.01, per_date=per_date, n_jobs=N_JOBS)
        note(f"{name}_omnibus_s_{k}", round(time.perf_counter() - t, 2))
    return _C[name, k, per_date]


def reference(name="forest", k=3):
    """Cells lost in 2021 (Hansen), cells never lost in either map, and the day of the RADD alert (NaN: none in 2021)."""
    import numpy as np
    ref = np.load(DATA / f"{name}_reference.npz")
    loss, radd = ref["loss"], ref["radd"]
    cleared, never = share(loss == 21, k), share((loss == 0) & (radd == 0), k)
    day = np.where((radd > 21000) & (radd < 21366), radd % 1000, np.nan)
    ny, nx = cleared.shape
    return cleared, never, day[k // 2::k, k // 2::k][:ny, :nx]


def annual_db(name, period, band="vh"):
    """The mean power of a period in decibels."""
    import zeit
    return zeit.to_db(cube(name).sel(time=period, band=band).mean("time")).values


def fig_s1_change():
    import numpy as np
    import zeit
    ch = omnibus_2021()
    cleared, never, radd = reference()
    dark = ch.sel(band="first_direction").values == 2
    was_forest = zeit.to_db(cube("forest").sel(time="2020", band="vh").coarsen(y=3, x=3, boundary="trim").mean().mean("time")).values > FOREST_DB
    note("forest_mask", [round(float(was_forest[m].mean()), 3) for m in (cleared, never)])
    note("dark_ha_before_mask", round(float(dark.sum() * 0.09)))
    dark &= was_forest
    month = (ch.sel(band="first_change").values - 2021) * 12 + 1
    dark = np.asarray(zeit.mmu_sieve(dark.astype(np.uint8), min_size=11, nodata=None)) == 1
    dark &= np.isfinite(month)                # the sieve also fills the holes, which have no date
    note("sieved_detected", round(float(dark[cleared].mean()), 3))
    note("sieved_false", round(float(dark[never].mean()), 5))
    first = (ch.sel(band="first_change").values - 2021) * 365 + 1
    lag = (first - radd)[dark & np.isfinite(radd)]
    note("sieved_days_after_radd", [round(float(v)) for v in np.percentile(lag, [10, 25, 50, 75, 90])])
    note("sieved_month_share", np.bincount(np.floor(month[dark]).astype(int), minlength=13)[1:].tolist())
    note("area_ha", [round(float(dark.sum() * 0.09)), round(float(cleared.sum() * 0.09))])
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 12.4), gridspec_kw={"wspace": 0.06, "hspace": 0.22})
    for ax, (period, title) in zip(axes[0], [("2020", "VH, mean of 2020"), (slice("2022-01-01", None), "VH, mean of January to June 2022")]):
        im = ax.imshow(annual_db("forest", period), cmap="gray", vmin=-18, vmax=-10, interpolation="nearest")
        mf.map_axes(ax, title)
        mf.colorbar(fig, im, ax, "gamma0 (dB)", ticks=[-18, -14, -10])
    for ax, data, title in [(axes[1, 0], np.where(dark, month, np.nan), "Zeit: month of the first change"),
                            (axes[1, 1], radd / 365 * 12 + 1, "RADD alerts: month of the alert")]:
        ax.imshow(np.where(np.isfinite(data), np.nan, 1), cmap=ListedColormap(["#f1f0ec"]), interpolation="nearest")
        im = ax.imshow(data, cmap=mf.YEARS, vmin=1, vmax=13, interpolation="nearest")
        mf.map_axes(ax, title)
        cb = mf.colorbar(fig, im, ax, "2021", ticks=[1.5, 4.5, 7.5, 10.5, 12.5])
        cb.ax.set_xticklabels(["Jan", "Apr", "Jul", "Oct", "Dec"])
    mf.save(fig, "s1_change", photo=True)


def fig_s1_clouds():
    import numpy as np
    optical = cube("optical").isel(band=0).notnull()
    clear = optical.groupby("time.month").sum("time").median(("y", "x")).reindex(month=range(1, 13), fill_value=0).values
    radar = cube("forest").sel(time="2021").time.dt.month
    radar = np.bincount(radar.values, minlength=13)[1:]
    note("clear_per_month", [int(v) for v in clear])
    note("radar_per_month", [int(v) for v in radar])
    x = np.arange(12)
    fig, ax = plt.subplots(figsize=(9.6, 3.4))
    ax.bar(x - 0.2, radar, 0.36, color=mf.BLUE, label="Sentinel-1, one orbit")
    ax.bar(x + 0.2, clear, 0.36, color=mf.ORANGE, label="Sentinel-2, clear observations (median pixel)")
    ax.set_xticks(x, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Observations in the month")
    mf.legend_above(ax, ncol=2)
    mf.save(fig, "s1_clouds")


def fig_s1_speckle():
    import zeit
    s = cube("forest")
    t = time.perf_counter()
    quegan = zeit.speckle_filter(s, n_jobs=N_JOBS)
    note("quegan_s", round(time.perf_counter() - t, 1))
    day = s.sel(time="2020-08-10", method="nearest").time.values
    one = s.sel(time=[day])
    images = [("One date", one), ("Refined Lee, that date alone", zeit.speckle_filter(one, "refined_lee")),
              ("Quegan and Yu, all the dates", quegan.sel(time=[day]))]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), gridspec_kw={"wspace": 0.04})
    for ax, (title, im) in zip(axes, images):
        enl = zeit.estimate_enl(im, region=FOREST_BLOCK["forest"])["enl"]["vh"]
        note("enl " + title, round(enl, 1))
        ax.imshow(zeit.to_db(im.isel(time=0).sel(band="vh"))[20:220, 40:240], cmap="gray", vmin=-22, vmax=-9, interpolation="nearest")
        mf.map_axes(ax, title)
        ax.set_xlabel(f"number of looks over forest: {enl:.1f}")
    mf.save(fig, "s1_speckle", photo=True)


def fig_s1_looks():
    import numpy as np
    sizes, found, false, days = (1, 2, 3, 5), [], [], []
    for k in sizes:
        ch = omnibus_2021(k=k)
        cleared, never, radd = reference(k=k)
        any_ = ch.sel(band="n_changes").values > 0
        first = (ch.sel(band="first_change").values - 2021) * 365 + 1 - radd
        first = first[cleared & np.isfinite(first)]
        found.append(100 * any_[cleared].mean())
        false.append(100 * any_[never].mean())
        days.append([round(float(v)) for v in np.percentile(first, [25, 50, 75])])
    note("found", [round(v, 1) for v in found])
    note("false", [round(v, 2) for v in false])
    note("days_after_radd", days)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3), gridspec_kw={"wspace": 0.25})
    for ax, v, title, color, top in [(axes[0], found, "Cleared cells found (%)", mf.BLUE, 100), (axes[1], false, "Intact forest flagged (%)", mf.ORANGE, 2)]:
        ax.bar(range(4), v, 0.55, color=color)
        for i, a in enumerate(v):
            ax.annotate(f"{a:.0f}" if top == 100 else f"{a:.1f}", (i, a), xytext=(0, 4), textcoords="offset points", ha="center", color=mf.INK, fontsize=10)
        ax.set_xticks(range(4), [f"{10 * k} m" for k in sizes])
        ax.set_ylim(0, top * 1.08)
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
    mf.save(fig, "s1_looks")


def fig_s1_pixel():
    import numpy as np
    import pandas as pd
    import zeit
    k = 3
    r, c = CELL
    cell = cube("forest").isel(y=slice(r * k, r * k + k), x=slice(c * k, c * k + k)).mean(("y", "x")).sel(time=slice("2020-07-01", "2022-06-30"))
    ch, per_date = omnibus_2021(k=k, per_date=True)
    pd_ = per_date.isel(y=r, x=c)
    dates = [(str(t)[:10], int(v)) for t, v in zip(pd_.time.values, pd_.values) if v > 0]
    note("cell_changes", dates)
    monthly = cell.resample(time="MS").mean()
    fig, ax = plt.subplots(figsize=(10.4, 3.9))
    for band, color, dy in (("vv", mf.BLUE, 0), ("vh", mf.ORANGE, 0)):
        ax.scatter(cell.time.values, zeit.to_db(cell.sel(band=band)), s=14, color=color, alpha=0.45, linewidth=0)
        m = zeit.to_db(monthly.sel(band=band))
        ax.plot(m.time.values + np.timedelta64(14, "D"), m, color=color, label=f"{band.upper()}: dates and monthly mean")
    names = {1: "brightening", 2: "darkening", 3: "indefinite"}
    for i, (d, kind) in enumerate(dates):
        ax.axvline(pd.Timestamp(d), color=mf.INK2, linewidth=1.3, linestyle=(0, (4, 3)), zorder=1, label="changes of the omnibus test" if i == 0 else None)
        note(f"cell_{d}", names[kind])
    ax.axvspan(pd.Timestamp("2021-01-01"), pd.Timestamp("2021-12-31"), color="#f5f4f0", zorder=0)
    ax.annotate("tested year", (pd.Timestamp("2021-01-08"), 1), xycoords=("data", "axes fraction"), xytext=(0, -12), textcoords="offset points", color=mf.INK2, fontsize=9)
    ax.set_ylabel("gamma0 (dB)")
    ax.set_ylim(-21.5, -2.5)
    mf.legend_above(ax, ncol=3)
    mf.save(fig, "s1_pixel")


def fig_s1_slash():
    import numpy as np
    ch = omnibus_2021("slash")
    cleared, never, radd = reference("slash")
    any_ = ch.sel(band="n_changes").values > 0
    note("slash_found", round(float(any_[cleared].mean()), 3))
    note("slash_radd", round(float(np.isfinite(radd)[cleared].mean()), 3))
    note("forest_radd", round(float(np.isfinite(reference()[2])[reference()[0]].mean()), 3))
    note("drop_db", {n: round(float((annual_db(n, slice("2021-10-01", "2021-12-31")) - annual_db(n, "2020"))[np.load(DATA / f"{n}_reference.npz")["loss"] == 21].mean()), 2) for n in ("forest", "slash")})
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 5), gridspec_kw={"wspace": 0.04})
    im = axes[0].imshow(annual_db("slash", slice("2021-10-01", "2021-12-31")), cmap="gray", vmin=-18, vmax=-10, interpolation="nearest")
    mf.map_axes(axes[0], "VH, October to December 2021")
    for ax, m, title, color in [(axes[1], cleared, "Lost in 2021: Landsat", mf.ORANGE), (axes[2], any_, "Changed in 2021: omnibus test", mf.BLUE)]:
        ax.imshow(m, cmap=ListedColormap(["#f1f0ec", color]), interpolation="nearest")
        mf.map_axes(ax, title)
    mf.save(fig, "s1_slash", photo=True)


def fig_s1_crops():
    import numpy as np
    import pandas as pd
    import zeit
    s = cube("crops").coarsen(y=2, x=2, boundary="trim").mean()
    monthly = zeit.regularize_time_series(zeit.speckle_filter(s, n_jobs=N_JOBS), "MS", method="mean", count=True)
    note("crops_n_obs", [float(monthly.n_obs.min()), float(monthly.n_obs.max())])
    db = zeit.to_db(monthly)
    classes = zeit.som(db, x=2, y=2, n_jobs=N_JOBS)
    label = classes.label.values
    vh = db.sel(band="vh")
    rvi = zeit.compute_indices(monthly, ["RVI"]).isel(band=0).values
    order = sorted(np.unique(label[label > 0]), key=lambda k: -float(np.nanstd(np.nanmean(vh.values[:, label == k], axis=1))))
    colors = [mf.BLUE, mf.ORANGE, mf.AQUA, mf.VIOLET]
    fig = plt.figure(figsize=(12.4, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15], wspace=0.1)
    ax = fig.add_subplot(gs[0])
    rgb = np.stack([np.clip((vh.sel(time=t).values + 23) / 12, 0, 1) for t in ("2020-10-01", "2021-01-01", "2021-05-01")], -1)
    ax.imshow(rgb, interpolation="nearest")
    mf.map_axes(ax, "VH: Oct, Jan, May as RGB")
    ax = fig.add_subplot(gs[1])
    lab = np.select([label == k for k in order], range(4), np.nan)
    ax.imshow(lab, cmap=ListedColormap(colors), vmin=-0.5, vmax=3.5, interpolation="nearest")
    mf.map_axes(ax, "Four clusters (zeit.som)")
    ax = fig.add_subplot(gs[2])
    x = pd.to_datetime(vh.time.values)
    for i, k in enumerate(order):
        y = 10 * np.log10(np.nanmean(monthly.sel(band="vh").values[:, label == k], axis=1))
        note(f"cluster_{i + 1}", {"share": round(float((label == k).mean()), 2), "vh": [round(float(v), 1) for v in y], "rvi": [round(float(v), 2) for v in np.nanmean(rvi[:, label == k], axis=1)]})
        ax.plot(range(12), y, color=colors[i], label=f"cluster {i + 1} ({100 * (label == k).mean():.0f}%)")
    ax.set_xticks(range(0, 12, 2), [d.strftime("%b") for d in x[::2]])
    ax.yaxis.tick_right()
    ax.set_title("Mean VH of each cluster (dB)")
    ax.legend(loc="lower center")
    ax.set_box_aspect(1)
    mf.save(fig, "s1_crops", photo=True)


def fig_s1_flood():
    import numpy as np
    import zeit
    s = cube("flood")
    db = zeit.to_db(zeit.speckle_filter(s, "refined_lee", n_jobs=N_JOBS)).sel(band="vv")
    before, during, after = (db.sel(time=t).squeeze().values for t in ("2023-11-25", "2024-05-11", "2024-06-04"))
    km2 = 400 / 1e6
    new = (during < WATER_DB) & ~(before < WATER_DB)
    note("water_km2", [round(float((a < WATER_DB).sum() * km2)) for a in (before, during, after)])
    note("new_water_km2", round(float(new.sum() * km2)))
    note("new_still_june_km2", round(float((new & (after < WATER_DB)).sum() * km2)))
    note("flood_scene_km2", round(before.size * km2))
    note("flood_wind", [round(float(np.median(db.sel(time=t).squeeze().values[(before < WATER_DB) & (during < WATER_DB)])), 1) for t in ("2023-09-14", "2023-09-26", "2023-11-25", "2024-05-11")])
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 11), gridspec_kw={"wspace": 0.05, "hspace": 0.12})
    for ax, a, title in [(axes[0, 0], before, "VV, 25 November 2023"), (axes[0, 1], during, "VV, 11 May 2024")]:
        ax.imshow(a, cmap="gray", vmin=-22, vmax=0, interpolation="nearest")
        mf.map_axes(ax, title)
    lab = np.where(before < WATER_DB, 1, np.where(new, 2, 0))
    axes[1, 0].imshow(lab, cmap=ListedColormap(["#eceae4", "#9dbbe0", mf.ORANGE]), interpolation="nearest")
    mf.map_axes(axes[1, 0], "Water before and new water in May 2024")
    axes[1, 0].legend(handles=[Patch(color="#9dbbe0", label="water on both or only before"), Patch(color=mf.ORANGE, label="new in May 2024")],
                      loc="upper center", bbox_to_anchor=(0.5, 0), ncol=2)
    ax = axes[1, 1]
    bins = np.arange(-25, 5.1, 0.25)
    for a, color, name in ((before, mf.BLUE, "November 2023"), (during, mf.ORANGE, "May 2024")):
        h, _ = np.histogram(a, bins)
        ax.plot(bins[:-1] + 0.125, 100 * h / a.size, color=color, label=name)
    ax.axvline(WATER_DB, color=mf.INK2, linewidth=1.3, linestyle=(0, (4, 3)))
    ax.annotate(f"threshold, {WATER_DB} dB", (WATER_DB, 0.97), xycoords=("data", "axes fraction"), xytext=(6, -4), textcoords="offset points", color=mf.INK2, fontsize=9.5)
    ax.set_xlabel("VV (dB)")
    ax.set_title("Pixels of each value (%)")
    ax.legend(loc="upper right", handlelength=1.2, bbox_to_anchor=(1.02, 0.9))
    ax.set_ylim(0, 3.6)
    ax.set_box_aspect(0.92)
    mf.save(fig, "s1_flood", photo=True)


def fig_s1_monitor():
    """No figure: how BFAST Monitor does on the monthly series of the 30 m cells, for the text."""
    import numpy as np
    import zeit
    s = cube("forest").coarsen(y=3, x=3, boundary="trim").mean()
    monthly = zeit.to_db(zeit.regularize_time_series(zeit.speckle_filter(s, n_jobs=N_JOBS), "MS", method="mean", count=True))
    note("months", monthly.sizes["time"])
    b = zeit.bfast_monitor(monthly, "2021-01-01", band="vh", order=1, n_jobs=N_JOBS)
    cleared, never, radd = reference()
    hit = np.isfinite(b.breakpoint.values) & (b.magnitude.values < -0.5)
    note("bfast", [round(float(hit[m].mean()), 3) for m in (cleared, never)])


FIGURES = [fig_s1_change, fig_s1_clouds, fig_s1_speckle, fig_s1_looks, fig_s1_pixel, fig_s1_slash, fig_s1_crops, fig_s1_flood, fig_s1_monitor]


def make_thumb():
    from PIL import Image
    im = Image.open(mf.OUT / "s1_flood.webp").convert("RGB")
    w, h = im.size
    left, right = (im.crop((int(x0 * w), int(0.045 * h), int(x1 * w), int(0.475 * h))) for x0, x1 in ((0.02, 0.485), (0.515, 0.98)))
    canvas = Image.new("RGB", (800, 450), "white")
    for i, part in enumerate((left, right)):
        part = part.resize((375, 410), Image.LANCZOS)
        canvas.paste(part, (20 + i * 385, 20))
    canvas.save(mf.OUT / "thumbs" / "sentinel1.webp", quality=85, method=6)


def main(names):
    mf.setup_style()
    for f in FIGURES:
        if not names or f.__name__[4:] in names:
            print(f.__name__[4:])
            f()
    make_thumb()
    (DATA / "numbers.json").write_text(json.dumps(NUMBERS, indent=1))


if __name__ == "__main__":
    if sys.argv[1:2] == ["download"]:
        download(sys.argv[2:])
    else:
        import json

        import make_figures as mf
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch
        main(sys.argv[1:])
