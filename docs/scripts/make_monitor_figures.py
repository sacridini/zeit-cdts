"""Generate the figures of the monitoring tutorial (docs/tutorials/monitoring.md).

Every figure is produced by running ``zeit.monitor``, and the script prints the numbers the
tutorial quotes. From the repository root:

    python docs/scripts/make_monitor_figures.py download            # fetch the data once
    python docs/scripts/make_monitor_figures.py                     # every figure and number
    python docs/scripts/make_monitor_figures.py monitor_pixel       # a subset

Input: a window of about 12 x 12 km of dry Chaco forest in Boqueron, Paraguay, from HLS (L30
and S30, 30 m) on the Planetary Computer, 2023-01-01 to 2026-12-24, and the tree class of ESA
WorldCover 2021. ``download`` writes them (about 150 MB, a few minutes) into the folder named
by ``ZEIT_DOCS_MONITOR``: one ``yYYYY.npz`` per year (red and nir, cloud-masked) and
``tree.npy``. Files already there are kept. The data are not in the repository.

The reference block used in the numbers is taken from the NDVI itself (see ``reference``), so
it is not an independent validation.

The style, the ``save`` helper and the thumbnails follow ``make_figures.py``.
"""

import json
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
from scipy import ndimage as nd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as mf  # noqa: E402  (style, colours, save)

import zeit  # noqa: E402

OUT = mf.OUT
NUMBERS = {}
THREADS = 8

BBOX = [-60.357737, -22.546262, -60.239102, -22.436020]      # west, south, east, north (degrees)
EPSG = 32720
YEARS = {2023: "2023-12-31", 2024: "2024-12-31", 2025: "2025-12-31", 2026: "2026-12-24"}
WORLDCOVER = ("/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
              "ESA_WorldCover_10m_2021_v200_S24W063_Map.tif")
ZOOM = (slice(110, 272), slice(125, 250))             # the cleared block: rows, columns
VARIANTS = {"default": {}, "sigmas=4": {"sigmas": 4.0}, "persistence=5": {"persistence": 5},
            "sigmas=4, persistence=5": {"sigmas": 4.0, "persistence": 5},
            "sigmas=5, persistence=5": {"sigmas": 5.0, "persistence": 5}}


def note(key, value):
    NUMBERS[key] = value
    print(f"  {key} = {value}", flush=True)


def pct(x):
    return round(float(100 * np.mean(x)), 1)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def download(folder):
    import dask
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    folder.mkdir(parents=True, exist_ok=True)
    dask.config.set(scheduler="threads", num_workers=THREADS)
    for year, end in YEARS.items():
        target = folder / f"y{year}.npz"
        if target.exists():
            continue
        cube = zeit.build_time_series(
            source="planetary_computer", collection=["hls2-l30", "hls2-s30"], bbox=BBOX,
            start_date=f"{year}-01-01", end_date=end, cloud_cover_max=80, bands=["red", "nir"],
            resolution=30, epsg=EPSG, chunksize=512)
        v = cube.sel(band=["red", "nir"]).compute()
        np.savez_compressed(target, v=v.values, t=cube.time.values, x=cube.x.values, y=cube.y.values)
    if not (folder / "tree.npy").exists():
        cube = load_ndvi(folder)
        with rasterio.open(WORLDCOVER) as src, WarpedVRT(
                src, crs=f"EPSG:{EPSG}", transform=cube.rio.transform(), width=cube.sizes["x"],
                height=cube.sizes["y"], resampling=Resampling.mode, nodata=0) as vrt:
            np.save(folder / "tree.npy", vrt.read(1))


def load_ndvi(folder):
    z = [np.load(folder / f"y{y}.npz") for y in YEARS]
    v = np.concatenate([a["v"] for a in z])
    t = np.concatenate([a["t"] for a in z])
    red, nir = v[:, 0], v[:, 1]
    values = np.where((red > 0) & (nir > 0), (nir - red) / (nir + red), np.nan)
    cube = xr.DataArray(values, dims=("time", "y", "x"), coords={"time": t, "y": z[0]["y"], "x": z[0]["x"]})
    return cube.rio.write_crs(f"EPSG:{EPSG}").sortby("time")


def reference(ndvi, forest):
    """The cleared block, taken from the NDVI itself: forest whose median NDVI of October to
    December fell by more than 0.3 (from more than 0.6) from 2025 to 2026, opened with a
    5 x 5 window, patches of at least 200 pixels. ``core`` is the block less its edge;
    ``intact`` is the forest more than 4 pixels away from it."""
    year, month = ndvi.time.dt.year.values, ndvi.time.dt.month.values
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = {y: np.nanmedian(ndvi.values[(year == y) & (month >= 10)], axis=0) for y in (2025, 2026)}
    lost = forest & (median[2025] > 0.6) & (median[2025] - median[2026] > 0.3)
    label, _ = nd.label(nd.binary_opening(lost, np.ones((5, 5))))
    size = np.bincount(label.ravel())
    size[0] = 0
    block = size[label] >= 200
    core = nd.binary_erosion(block, np.ones((3, 3)))
    intact = forest & ~nd.binary_dilation(block, np.ones((9, 9)))
    return median, block, core, intact


_D = {}


def data():
    if _D:
        return _D
    folder = os.environ.get("ZEIT_DOCS_MONITOR")
    if not folder or not (Path(folder) / "tree.npy").exists():
        return None
    folder = Path(folder)
    ndvi = load_ndvi(folder)
    forest = np.load(folder / "tree.npy") == 10
    median, block, core, intact = reference(ndvi, forest)
    _D.update(ndvi=ndvi, forest=forest, median=median, block=block, core=core, intact=intact)
    note("window_pixels", list(forest.shape))
    note("images", int(ndvi.sizes["time"]))
    note("days", int(len(np.unique(ndvi.time.values.astype("datetime64[D]")))))
    note("forest_share_pct", pct(forest))
    note("forest_pixels", int(forest.sum()))
    note("block_ha", round(float(block.sum() * 0.09)))
    note("intact_forest_pixels", int(intact.sum()))
    return _D


# ---------------------------------------------------------------------------
# Monitoring 2026, one day at a time
# ---------------------------------------------------------------------------
_RUNS = {}


def run(d, name):
    """Trains on 2023-2025 and gives each day of 2026 to ``update``. Returns the final alerts
    and, per pixel, the day of its first confirmed loss."""
    if name in _RUNS:
        return _RUNS[name]
    ndvi = d["ndvi"]
    mon = zeit.monitor(ndvi.sel(time=ndvi.time.dt.year < 2026), train_end=2026, mask=d["forest"],
                       n_jobs=THREADS, **VARIANTS[name])
    day = ndvi.time.values.astype("datetime64[D]")
    first = np.full(d["forest"].shape, np.datetime64("NaT", "D"))
    for when in np.unique(day[ndvi.time.dt.year.values == 2026]):
        alerts = mon.update(ndvi[day == when])
        first[alerts.new.values & np.isnat(first)] = when
    _RUNS[name] = (alerts, first)
    return _RUNS[name]


def table(d):
    core, intact = d["core"], d["intact"]
    for name in VARIANTS:
        alerts, first = run(d, name)
        confirmed = alerts.alert.values == 2
        note(f"table[{name}]", dict(block_confirmed_at_end=pct(confirmed[core]),
                                    intact_confirmed_at_end=pct(confirmed[intact]),
                                    intact_ever_confirmed=pct(~np.isnat(first[intact]))))
    alerts, first = run(d, "default")
    months = first[intact][~np.isnat(first[intact])].astype("datetime64[M]").astype(int) % 12 + 1
    note("intact_ever_first_confirmed_by_month_pct",
         {int(m): pct(months == m) for m in np.unique(months)})
    note("intact_ever_first_confirmed_april_to_september_pct", pct((months >= 4) & (months <= 9)))
    block_first = first[core][~np.isnat(first[core])]
    note("block_first_confirmed", [str(block_first.min()), str(np.sort(block_first)[len(block_first) // 2]),
                                   str(block_first.max())])
    start = alerts.alert_date.values[core & (alerts.alert.values == 2)]
    note("block_alert_date_median", str(np.sort(start)[len(start) // 2].astype("datetime64[D]")))
    note("end_of_2026_pixels", {n: int((alerts.alert.values == i).sum())
                                for i, n in enumerate(("none", "provisional", "confirmed", "recovered"))})


def short_training(d):
    """Only September to December 2025 to train, the defaults: what a short history does."""
    ndvi = d["ndvi"]
    mon = zeit.monitor(ndvi.sel(time=slice("2025-09-01", "2025-12-31")), train_end=2026, mask=d["forest"],
                       n_jobs=THREADS)
    day = ndvi.time.values.astype("datetime64[D]")
    ever = np.zeros(d["forest"].shape, bool)
    for when in np.unique(day[ndvi.time.dt.year.values == 2026]):
        ever |= mon.update(ndvi[day == when]).new.values
    note("short_training_intact_ever_confirmed_pct", pct(ever[d["intact"]]))


def timing(d):
    """The state in a folder, and each day of 2026 the way a scheduled run does it: open,
    update, read the maps."""
    ndvi = d["ndvi"]
    day = ndvi.time.values.astype("datetime64[D]")
    with tempfile.TemporaryDirectory() as tmp:
        t0 = time.perf_counter()
        zeit.monitor(ndvi.sel(time=ndvi.time.dt.year < 2026), train_end=2026, mask=d["forest"], path=tmp,
                     n_jobs=THREADS)
        note("training_seconds", round(time.perf_counter() - t0, 2))
        seconds = []
        for when in np.unique(day[ndvi.time.dt.year.values == 2026]):
            t0 = time.perf_counter()
            mon = zeit.open_monitor(tmp, n_jobs=THREADS)
            mon.update(ndvi[day == when]).compute(scheduler="threads", num_workers=THREADS)
            seconds.append(time.perf_counter() - t0)
        note("update_seconds_median_max", [round(float(np.median(seconds)), 3), round(max(seconds), 3)])
        size = sum(f.stat().st_size for f in Path(tmp).rglob("*") if f.is_file())
        note("state_folder_mb_keep2", round(size / 1e6, 1))


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
NOT_MONITORED = "#ffffff"
NO_ALERT = "#d9d8d1"
ALERT_COLOURS = [NO_ALERT, mf.BLUE, mf.ORANGE, mf.VIOLET]      # none, provisional, confirmed, recovered
ALERT_LABELS = ["No alert", "Provisional", "Confirmed", "Recovered"]


def fig_monitor_maps(d):
    alerts, _ = run(d, "default")
    alert = alerts.alert.values
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 11.8), gridspec_kw={"wspace": 0.05, "hspace": 0.2})
    for ax, year in zip(axes[0], (2025, 2026)):
        im = ax.imshow(d["median"][year], cmap=mf.GREENS, vmin=0.2, vmax=0.85, interpolation="nearest")
        mf.map_axes(ax, f"NDVI, October to December {year} (median)")
        mf.colorbar(fig, im, ax, "NDVI", ticks=[0.2, 0.4, 0.6, 0.8])

    ax = axes[1, 0]
    ax.imshow(np.where(alert == 255, np.nan, alert), cmap=ListedColormap(ALERT_COLOURS), vmin=-0.5, vmax=3.5,
              interpolation="nearest")
    mf.map_axes(ax, "Alert after the last image of 2026")
    handles = [Patch(color=c, label=n) for c, n in zip(ALERT_COLOURS, ALERT_LABELS)]
    handles.append(Patch(facecolor=NOT_MONITORED, edgecolor=mf.AXIS, label="Not forest (not monitored)"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.01), ncol=2, fontsize=9.5,
              handlelength=1.2, columnspacing=1.0)

    ax = axes[1, 1]
    when = alerts.alert_date.values.astype("datetime64[D]")
    shown = (alert == 2)
    number = np.where(shown, mdates.date2num(np.where(shown, when, np.datetime64("2026-01-01"))), np.nan)
    ax.imshow(np.where(alert == 255, np.nan, 0.0)[ZOOM], cmap=ListedColormap([NO_ALERT]), interpolation="nearest")
    lo, hi = mdates.date2num(np.datetime64("2026-03-01")), mdates.date2num(np.datetime64("2026-10-01"))
    im = ax.imshow(number[ZOOM], cmap=mf.YEARS, vmin=lo, vmax=hi, interpolation="nearest")
    mf.map_axes(ax, "First observation of the loss (inside the box)")
    ticks = [mdates.date2num(np.datetime64(f"2026-{m:02d}-01")) for m in range(3, 11)]
    cb = mf.colorbar(fig, im, ax, "2026, confirmed alerts only", ticks=ticks)
    cb.ax.set_xticklabels([pd.Timestamp(2026, m, 1).strftime("%b") for m in range(3, 11)])
    cb.ax.set_title("")

    rows, cols = ZOOM
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.add_patch(Rectangle((cols.start, rows.start), cols.stop - cols.start, rows.stop - rows.start,
                               fill=False, edgecolor=mf.INK, linewidth=1.3))
    ax = axes[0, 0]
    ax.plot([15, 15 + 2000 / 30], [398, 398], color=mf.INK, linewidth=3, solid_capstyle="butt")
    ax.text(15 + 1000 / 30, 390, "2 km", ha="center", va="bottom", fontsize=9.5,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
    mf.save(fig, "monitor_maps", photo=True)


def _pick_pixel(d):
    """A pixel of the block confirmed at the median date, the one of them with most clear days."""
    alerts, _ = run(d, "default")
    start = alerts.alert_date.values.astype("datetime64[D]")
    ok = d["core"] & (alerts.alert.values == 2)
    median = np.sort(start[ok])[ok.sum() // 2]
    ok &= start == median
    clear = np.where(ok, np.isfinite(d["ndvi"].values).sum(axis=0), -1)
    return tuple(int(i) for i in np.unravel_index(np.argmax(clear), clear.shape))


def fig_monitor_pixel(d):
    r, c = _pick_pixel(d)
    alerts, _ = run(d, "default")
    series = d["ndvi"][:, r, c].to_series()
    series = series.groupby(series.index.floor("D")).mean()
    px = zeit.ewmacd(series, train_end=2026, xbar_sustained=True)
    start = pd.Timestamp(alerts.alert_date.values[r, c])
    confirmed = pd.Timestamp(alerts.confirm_date.values[r, c])

    days = pd.date_range("2023-01-01", "2026-12-31", freq="D")
    w = 2 * np.pi * days.dayofyear.to_numpy() / 365.0
    coef = px.coefficients.to_series()
    model = np.full(len(days), coef["constant"])
    for k in range(1, int(px.attrs["order"]) + 1):
        model += coef[f"sin{k}"] * np.sin(k * w) + coef[f"cos{k}"] * np.cos(k * w)

    t = series.index
    kept = px.ewma.notnull().values
    used = np.isfinite(series.values)
    fig, (top, bot) = plt.subplots(2, 1, figsize=(12.0, 6.6), sharex=True,
                                   gridspec_kw={"height_ratios": [1.3, 1], "hspace": 0.1})
    for ax in (top, bot):
        ax.axvspan(pd.Timestamp("2023-01-01"), pd.Timestamp("2026-01-01"), color=mf.GRID, alpha=0.55,
                   linewidth=0, zorder=0)
        ax.axvline(start, color=mf.ORANGE, linewidth=1.6, linestyle=(0, (2, 2)), zorder=1,
                   label=f"First observation of the loss: {start:%d %b %Y} (alert 1, provisional)")
        ax.axvline(confirmed, color=mf.INK, linewidth=1.6, zorder=1,
                   label=f"Confirmed: {confirmed:%d %b %Y} (alert 2)")
    top.plot(days, model, color=mf.BLUE, linewidth=1.5, label="Model of the training years")
    mf.obs_scatter(top, t[kept], series.values[kept], s=24, label="Observations")
    screened = used & ~kept
    top.scatter(t[screened], series.values[screened], s=24, facecolor="white", edgecolor=mf.OBS, linewidth=1.1,
                zorder=3, label="Left out of the model or the chart")
    top.text(pd.Timestamp("2023-02-01"), 0.03, "Training years", transform=top.get_xaxis_transform(),
             color=mf.INK2, fontsize=9.5)
    z, lim, flags = px.ewma.values, px.limit.values, px.flags.values
    bot.fill_between(t[kept], -lim[kept], lim[kept], color=mf.BLUE, alpha=0.13, linewidth=0,
                     label="Control limits")
    bot.plot(t[kept], z[kept], color=mf.INK2, linewidth=1.2, zorder=2)
    bot.scatter(t[kept], z[kept], s=18, color=mf.INK2, edgecolor="white", linewidth=0.5, zorder=3,
                label="EWMA of the residuals")
    out = kept & (flags < 0)
    bot.scatter(t[out], z[out], s=30, marker="v", color=mf.ORANGE, edgecolor="white", linewidth=0.6, zorder=4,
                label="Flag below 0")
    top.set_ylabel("NDVI")
    bot.set_ylabel("EWMA of the residuals")
    bot.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    bot.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    top.set_xlim(pd.Timestamp("2023-01-01"), pd.Timestamp("2026-12-31"))
    top.set_title("One pixel of the cleared block")
    handles = {}
    for ax in (top, bot):
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    fig.legend(handles.values(), handles.keys(), loc="upper center", bbox_to_anchor=(0.5, 0.045), ncol=3,
               fontsize=9.5)
    note("pixel", dict(row=r, col=c, alert_date=str(start.date()), confirm_date=str(confirmed.date()),
                       magnitude=float(alerts.magnitude.values[r, c]), r2=round(float(px.r2), 2),
                       sigma=round(float(px.sigma), 3)))
    mf.save(fig, "monitor_pixel")


def make_thumbs():
    """The gallery tile: the alert date of the block, a 16:9 canvas as in make_figures.py."""
    from PIL import Image
    src = OUT / "monitor_maps.webp"
    if not src.exists():
        return
    im = Image.open(src).convert("RGB")
    w, h = im.size
    im = im.crop((0, int(0.535 * h), w, int(0.915 * h)))
    im.thumbnail((760, 410), Image.LANCZOS)
    canvas = Image.new("RGB", (800, 450), "white")
    canvas.paste(im, ((800 - im.width) // 2, (450 - im.height) // 2))
    (OUT / "thumbs").mkdir(exist_ok=True)
    canvas.save(OUT / "thumbs" / "monitoring.webp", quality=85, method=6)


FIGURES = {"monitor_maps": fig_monitor_maps, "monitor_pixel": fig_monitor_pixel, "table": table,
           "short_training": short_training, "timing": timing}


def main(names):
    if names == ["download"]:
        download(Path(os.environ["ZEIT_DOCS_MONITOR"]))
        return
    mf.setup_style()
    d = data()
    if d is None:
        print("skipped (set ZEIT_DOCS_MONITOR and run with 'download' first)")
        return
    for name in names or list(FIGURES):
        print(name)
        FIGURES[name](d)
    make_thumbs()
    print(json.dumps(NUMBERS, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1:])
