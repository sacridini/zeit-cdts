import argparse
import os
import sys
import tempfile
from pathlib import Path
from typing import Optional, List

from .spatial import apply_mmu_filter

def run_landtrendr(args: argparse.Namespace) -> None:
    import xarray as xr
    from ._load import load_raster
    from ._lt import landtrendr
    from ._save import save_raster
    from .metrics import extract_events

    try:
        # Lazy, block by block: the outputs are computed while they are written.
        cube = load_raster(args.input, start_year=args.start_year,
                           chunks={"time": -1, "y": args.chunk_size, "x": args.chunk_size})
        lt = landtrendr(
            cube,
            direction=args.event_type,
            max_segments=args.max_segments,
            recovery_threshold=args.recovery_threshold,
            prevent_fast_recovery=not args.allow_fast_recovery,
            spike_threshold=args.spike_threshold,
            best_model_proportion=args.best_model_proportion,
            vertex_count_overshoot=args.vertex_count_overshoot,
            min_observations_needed=args.min_observations_needed,
            nodata=args.no_data_value if args.no_data_value is not None else "auto",
            n_jobs=args.jobs,
        )
        events = extract_events(lt, event_type=args.event_type, sort_by=args.sort_by, min_magnitude=args.min_mag,
                                min_duration=args.min_dur, pre_val_threshold=args.pre_val_thresh)
        if args.output_scale != 1.0:
            for name in ("magnitude", "pre_val", "post_val", "rate"):
                events[name] = events[name] * args.output_scale
        layers = {f"{args.prefix}_{name}": events[name] for name in events.data_vars}
        if args.save_vertices:
            values = lt.vertex_value * args.output_scale if args.output_scale != 1.0 else lt.vertex_value
            layers["lt_vertices"] = xr.concat([lt.vertex_year.astype("float32"), values.fillna(0)], dim="vertex")
        # One call: every output is computed in the same pass over the image.
        save_raster(layers, args.output_dir, nodata=0)
        print(f"Successfully processed and saved layers to {args.output_dir}")
    except Exception as e:
        print(f"Error running LandTrendr: {e}")
        sys.exit(1)

def run_ccdc_cli(args: argparse.Namespace) -> None:
    import os
    from ._ccdc_api import ccdc
    from ._load import load_raster
    from ._save import save_raster

    try:
        dates = None
        if args.dates_file:
            # One date per line: an ISO date (2020-01-15) or a Python ordinal day (737439).
            with open(args.dates_file) as f:
                lines = [line.strip() for line in f if line.strip()]
            dates = [int(v) if v.isdigit() and len(v) > 4 else v for v in lines]
            dates = [_timestamp(v) for v in dates]
        cube = load_raster(args.input, chunks={"time": -1, "band": -1, "y": args.chunk_size, "x": args.chunk_size})
        bands, qa = None, None
        if "time" in cube.dims:          # dates in the band names (date_band)
            if args.qa_band >= 0:
                qa = str(cube.band.values[args.qa_band])
        else:                            # interleaved by date: --dates-file and --num-bands
            bands = [f"b{i + 1}" for i in range(args.num_bands)]
            if args.qa_band >= 0:
                qa = bands[args.qa_band]
        segments = ccdc(cube, qa=qa, dates=dates, bands=bands, max_segments=args.max_segments,
                        conseq_anom=6 if args.cold else args.conse, n_jobs=args.jobs)
        os.makedirs(args.output_dir, exist_ok=True)
        # One call: every output is computed in the same pass over the image.
        save_raster({f"{args.prefix}_{name}": segments[name] for name in segments.data_vars}, args.output_dir)
        print(f"Successfully processed and saved layers to {args.output_dir}")
    except Exception as e:
        print(f"Error running CCDC: {e}")
        sys.exit(1)


def _timestamp(value):
    import pandas as pd
    return pd.Timestamp.fromordinal(value) if isinstance(value, int) else pd.Timestamp(value)

def _run_series_cli(args: argparse.Namespace, name: str, **kwargs) -> None:
    """Shared body of the bfast-monitor, bfast-lite, bfast and mann-kendall commands: one
    multi-band GeoTIFF, <output_dir>/<prefix>.tif, one band per metric."""
    import os
    from . import _series_api
    from ._load import load_raster
    from ._save import save_raster

    try:
        cube = load_raster(args.input, chunks={"time": -1, "y": args.chunk_size, "x": args.chunk_size})
        result = getattr(_series_api, name)(cube, min_valid=args.min_valid, n_jobs=args.jobs, **kwargs)
        out = save_raster(result.astype("float32"), os.path.join(args.output_dir, f"{args.prefix}.tif"))
        print(f"Successfully processed and saved to {out}")
    except Exception as e:
        print(f"Error running {name}: {e}")
        sys.exit(1)


def _time_value(text: Optional[str]):
    """A decimal year (2019.5) or a date (2019-07-01)."""
    if text is None:
        return None
    try:
        return float(text)
    except ValueError:
        return text


def run_bfast_monitor_cli(args: argparse.Namespace) -> None:
    _run_series_cli(args, "bfast_monitor", monitor_start=_time_value(args.monitor_start_time),
                    start_time=args.start_time, frequency=args.frequency, order=args.order, h=args.h,
                    period=args.period, alpha=args.alpha)


def run_bfast_lite_cli(args: argparse.Namespace) -> None:
    _run_series_cli(args, "bfast_lite", start_time=args.start_time, frequency=args.frequency, order=args.order,
                    h=args.h, max_breaks=args.max_breaks_output)


def run_bfast_cli(args: argparse.Namespace) -> None:
    _run_series_cli(args, "bfast", start_time=args.start_time, frequency=args.frequency, order=args.order,
                    h=args.h, max_breaks_trend=args.max_breaks_trend, max_breaks_season=args.max_breaks_season,
                    max_iter=args.max_iter, level=args.level)


def run_mann_kendall_cli(args: argparse.Namespace) -> None:
    _run_series_cli(args, "mann_kendall", method=args.method, alpha=args.alpha, lag=args.lag, period=args.period)


def run_mmu_filter_cli(args: argparse.Namespace) -> None:
    try:
        from ._load import load_raster
        from ._save import save_raster

        save_raster(apply_mmu_filter(load_raster(args.input, chunks=False), mmu_pixels=args.mmu_pixels), args.output)
        print(f"MMU filtering applied. Saved to {args.output}")
    except Exception as e:
        print(f"Error running MMU filter: {e}")
        sys.exit(1)

def _run_cube_cli(args: argparse.Namespace, name: str, compute, *, lazy: bool = True, extras=None) -> None:
    """Shared body of the commands of the cube functions (phenology, smooth, tmask, twdtw,
    snic, fields, classify, som): read the input (lazily, in blocks of --chunk-size), compute, and
    write <output_dir>/<prefix>.tif in one pass, one band per map or date. ``extras(result,
    stem)`` writes what is not a raster (polygons, prototypes) next to it and returns the
    paths."""
    import os
    import xarray as xr
    from ._load import load_raster
    from ._save import save_raster

    try:
        chunks = {"time": -1, "band": -1, "y": args.chunk_size, "x": args.chunk_size} if lazy else False
        result = compute(load_raster(args.input, chunks=chunks))
        os.makedirs(args.output_dir, exist_ok=True)
        stem = os.path.join(args.output_dir, args.prefix)
        maps = result
        if isinstance(result, xr.Dataset):
            maps = result[[v for v in result.data_vars if {"y", "x"} <= set(result[v].dims)]]
        elif result.dtype == bool:
            maps = result.astype("uint8")
        out = save_raster(maps, stem + ".tif")
        print(f"Successfully processed and saved to {out}")
        for path in (extras(result, stem) if extras is not None else []):
            print(f"Saved {path}")
    except Exception as e:
        print(f"Error running {name}: {e}")
        sys.exit(1)


def _weights(path: Optional[str]):
    """--weights: a raster of observation weights in [0, 1] on the grid and dates of the input."""
    if path is None:
        return None
    from ._load import load_raster

    return load_raster(path, masked=True, chunks="auto")


def run_phenology_cli(args: argparse.Namespace) -> None:
    from ._series_api import phenology

    _run_cube_cli(args, "phenology", lambda cube: phenology(
        cube, curve=args.curve, method=args.method, weights=_weights(args.weights), annual=not args.not_annual,
        max_seasons=args.max_seasons, whittaker_lambda=args.whittaker_lambda, n_jobs=args.jobs))


def run_smooth_cli(args: argparse.Namespace) -> None:
    from ._smooth import smooth

    _run_cube_cli(args, "smooth", lambda cube: smooth(
        cube, method=args.method, lmbda=args.lmbda, weights=_weights(args.weights), window=args.window,
        polyorder=args.polyorder, n_jobs=args.jobs))


def run_tmask_cli(args: argparse.Namespace) -> None:
    from ._tmask_api import tmask

    _run_cube_cli(args, "tmask", lambda cube: tmask(cube, green=args.green, swir=args.swir, scale=args.scale))


def read_patterns(path: str) -> dict:
    """TWDTW patterns from a CSV: columns ``pattern``, ``date`` and one value column (one
    band) or one column per band, named as the bands of the input."""
    import pandas as pd

    table = pd.read_csv(path)
    missing = [c for c in ("pattern", "date") if c not in table.columns]
    if missing:
        raise ValueError(f"{path}: the patterns need the columns pattern and date (missing {missing})")
    values = [c for c in table.columns if c not in ("pattern", "date")]
    if not values:
        raise ValueError(f"{path}: no value column next to pattern and date")
    table["date"] = pd.to_datetime(table["date"])
    patterns = {}
    for name, rows in table.groupby("pattern", sort=False):
        rows = rows.set_index("date").sort_index()[values]
        patterns[str(name)] = rows[values[0]] if len(values) == 1 else rows
    return patterns


def run_twdtw_cli(args: argparse.Namespace) -> None:
    from ._twdtw_api import twdtw

    patterns = read_patterns(args.patterns)
    _run_cube_cli(args, "twdtw", lambda cube: twdtw(
        cube, patterns, band=args.band, steepness=args.steepness, midpoint=args.midpoint,
        cycle=None if args.no_cycle else "year", max_elapsed=args.max_elapsed, n_jobs=args.jobs))


def run_snic_cli(args: argparse.Namespace) -> None:
    from ._snic_api import snic
    from .segmentation import snic_to_polygons

    def polygons(result, stem):
        if not args.polygons:
            return []
        snic_to_polygons(result, include_means=True).to_file(stem + ".gpkg")
        return [stem + ".gpkg"]

    _run_cube_cli(args, "snic", lambda cube: snic(
        cube, spacing=args.spacing, compactness=args.compactness, grid=args.grid, n_jobs=args.jobs),
        lazy=False, extras=polygons)


def run_fields_cli(args: argparse.Namespace) -> None:
    from ._fields import fields, fields_to_polygons

    band = args.band
    if band is not None and band.lstrip("-").isdigit():
        band = int(band)

    if args.tile is not None:  # a raster too large for one call: overlapping tiles, stitched
        from ._fields_tiled import fields_tiled

        try:
            res = fields_tiled(
                args.input, args.output_dir, tile=args.tile, overlap=args.overlap, polygons=args.polygons,
                n_jobs=args.jobs, random_state=args.random_state, gradient=args.gradient, method=args.method,
                realizations=args.realizations, marker_density=args.marker_density, min_distance=args.min_distance,
                marker_radius=args.marker_radius, low=args.low, high=args.high, min_size=args.min_size,
                final=args.final, mask_threshold=args.mask_threshold, band=band, combine=args.combine,
                **({"markers": args.markers} if args.markers is not None else {}),
                **({"mask_quantile": args.mask_quantile} if args.mask_quantile is not None else {}),
                **({"preset": args.preset} if args.preset is not None else {}))
        except Exception as e:
            print(f"Error running fields: {e}")
            sys.exit(1)
        print(f"Successfully processed {res['tiles'][0]} x {res['tiles'][1]} tiles (overlap {res['overlap']}): "
              f"{res['n_fields']} fields")
        for key in ("labels", "boundary", "polygons"):
            if res[key]:
                print(f"Saved {res[key]}")
        return

    def polygons(result, stem):
        if not args.polygons:
            return []
        fields_to_polygons(result).to_file(stem + ".gpkg")
        return [stem + ".gpkg"]

    _run_cube_cli(args, "fields", lambda cube: fields(
        cube, gradient=args.gradient, method=args.method, realizations=args.realizations, markers=args.markers,
        min_distance=args.min_distance, marker_radius=args.marker_radius, low=args.low, high=args.high,
        min_size=args.min_size, final=args.final, mask_threshold=args.mask_threshold, band=band,
        marker_density=args.marker_density, mask_quantile=args.mask_quantile, combine=args.combine,
        preset=args.preset,
        random_state=args.random_state, n_jobs=args.jobs),
        lazy=False, extras=polygons)


def run_classify_cli(args: argparse.Namespace) -> None:
    from ._classify_api import classify, train_classifier

    def compute(cube):
        import joblib

        if args.model is not None and args.samples is None:
            model = joblib.load(args.model)
        elif args.samples is not None:
            model = train_classifier(cube, args.samples, label=args.label)
            if args.model is not None:
                joblib.dump(model, args.model)
                print(f"Saved the model to {args.model}")
        else:
            raise ValueError("give --samples (to train) or --model (a model saved by an earlier run)")
        return classify(cube, model, probability=args.probability)

    _run_cube_cli(args, "classify", compute)


def run_som_cli(args: argparse.Namespace) -> None:
    from ._som_api import som

    def prototypes(result, stem):
        import pandas as pd
        from ._snic_api import _feature_names

        protos = result.prototypes
        dims = [d for d in protos.dims if d != "neuron"]
        names = _feature_names(protos, dims) if dims != ["feature"] else [str(f) for f in protos.feature.values]
        table = pd.DataFrame(protos.values.reshape(protos.sizes["neuron"], -1), columns=names)
        table.insert(0, "n_pixels", result.n_pixels.values)
        table.insert(0, "j", result.j.values)
        table.insert(0, "i", result.i.values)
        table.insert(0, "neuron", result.neuron.values)
        table.to_csv(stem + "_prototypes.csv", index=False)
        return [stem + "_prototypes.csv"]

    _run_cube_cli(args, "som", lambda cube: som(
        cube, x=args.x, y=args.y, sample=args.sample if args.sample > 0 else None, algorithm=args.algorithm,
        sigma=args.sigma, learning_rate=args.learning_rate, seed=args.seed, n_jobs=args.jobs),
        extras=prototypes)


def run_coded_cli(args: argparse.Namespace) -> None:
    from ._coded import coded

    start = args.start
    if start is not None:
        try:
            start = float(start)
        except ValueError:
            pass   # a date
    forest_label = args.forest_label
    if forest_label is not None and forest_label.lstrip("-").isdigit():
        forest_label = int(forest_label)
    _run_cube_cli(args, "coded", lambda cube: coded(
        cube, start=start, train_years=args.train_years, consec=args.consec, thresh=args.thresh,
        min_years=args.min_years, max_events=args.max_events, training=args.training, label=args.label,
        forest_label=forest_label, forest_ndfi=args.forest_ndfi, n_jobs=args.jobs))


def run_bandpass_cli(args: argparse.Namespace) -> None:
    from ._bandpass import bandpass_adjust

    sensor = args.sensor if len(args.sensor) > 1 else args.sensor[0]
    scale = args.scale if args.scale is not None else "auto"
    _run_cube_cli(args, "bandpass-adjust", lambda cube: bandpass_adjust(cube, sensor=sensor, etm=args.etm, scale=scale))


def _monitor_cube(path: str, chunk_size: int):
    """The input of ``zeit monitor``, lazy: the dates are in the band names."""
    from ._load import load_raster

    return load_raster(path, chunks={"time": -1, "band": -1, "y": chunk_size, "x": chunk_size})


def _monitor_band(band: Optional[str]):
    return int(band) if band is not None and band.lstrip("-").isdigit() else band


def _monitor_report(mon, args: argparse.Namespace) -> None:
    """The alerts of a monitor, computed once, written with --alerts and summed up."""
    import numpy as np
    from rasterio.crs import CRS

    from ._save import save_raster

    alerts = mon.alerts.compute()
    if args.alerts is not None:
        save_raster(alerts, args.alerts)
    area = None  # hectares of one pixel, known when the CRS is projected in metres
    grid = mon._grid
    if grid.crs is not None and grid.transform is not None:
        crs = CRS.from_user_input(grid.crs)
        if crs.is_projected and crs.linear_units_factor[1] == 1.0:
            t = grid.transform
            area = abs(t.a * t.e - t.b * t.d) / 10_000
    print(f"Last date: {mon.last_date.date()}")
    alert = alerts.alert.values
    counted = [("New alerts", alerts.new.values), ("Provisional", alert == 1), ("Confirmed", alert == 2),
               ("Recovered", alert == 3)]
    if "mode" in alerts:  # S-CCD: the pixels of the mask not watched now
        counted.append(("Waiting", alerts["mode"].values == 0))
    for label, pixels in counted:
        count = int(np.count_nonzero(pixels))
        hectares = "" if area is None else f" ({count * area:,.2f} ha)"
        print(f"  {label + ':':13}{count} pixels{hectares}")
    if args.alerts is not None:
        print(f"Saved the alerts to {args.alerts}")


#: The options of ``zeit monitor start`` that not every method takes, as their names in the arguments.
_MONITOR_OF = {
    "ewmacd": ("train_start", "order", "lmbda", "sigmas", "persistence", "xbar_train", "xbar_monitor",
               "xbar_sustained", "low", "band"),
    "sccd": ("qa", "bands", "scale", "conse", "prob_threshold", "outlier_prob", "max_angle", "detection_bands",
             "tmask_bands", "valid_range", "max_queue"),
    "cusum": ("train_start", "order", "low", "band", "slack", "limit", "clip"),
}


def _monitor_options(args: argparse.Namespace) -> dict:
    """The options of ``zeit monitor start`` as those of ``zeit.monitor``: the ones given, so that
    its defaults hold for the rest and one of another method is refused."""
    wrong: dict = {}  # the methods an option is of -> the options given here
    for name in dict.fromkeys(name for names in _MONITOR_OF.values() for name in names):
        if name not in _MONITOR_OF[args.method] and getattr(args, name) is not None:
            methods = " or ".join(method for method, names in _MONITOR_OF.items() if name in names)
            wrong.setdefault(methods, []).append("--" + name.replace("_", "-"))
    if wrong:
        raise ValueError("; ".join(f"{', '.join(names)}: only with --method {methods}, not with --method {args.method}"
                                   for methods, names in wrong.items()))
    options = dict(method=args.method, train_end=args.train_end, direction=args.direction, keep=args.keep,
                   compression=None if args.compression == "none" else args.compression, overwrite=args.overwrite,
                   precision=args.precision)
    for name in _MONITOR_OF[args.method]:
        value = getattr(args, name)
        if value is not None:
            options[name] = value
    if "band" in options:
        options["band"] = _monitor_band(options["band"])
    for name in ("bands", "detection_bands", "tmask_bands"):
        if name in options:
            options[name] = [_monitor_band(b) for b in options[name]]
    if "valid_range" in options:
        options["valid_range"] = tuple(options["valid_range"])
    return options


def _monitor_sccd_input(args: argparse.Namespace) -> dict:
    """``--qa``, ``--bands`` and ``--scale`` of ``zeit monitor update``."""
    bands = None if args.bands is None else [_monitor_band(b) for b in args.bands]
    return dict(qa=args.qa, bands=bands, scale=args.scale)


def _monitor_scale(text: str):
    """``--scale``: a number, or auto."""
    return text if text == "auto" else float(text)


def _monitor_tiles_start_cli(args: argparse.Namespace) -> None:
    from ._monitor_tiles import _start

    result = _start(args.input, args.folder, mask=args.mask, alerts=args.alerts, shard=args.shard, n_jobs=args.jobs,
                    verbose=True, chunk=args.chunk_size, options=_monitor_options(args))
    if not result.ok:
        sys.exit(1)


def _monitor_start_cli(args: argparse.Namespace) -> None:
    from ._load import load_raster
    from ._monitor import monitor

    if args.tiles or args.shard is not None:
        _monitor_tiles_start_cli(args)
        return
    mask = None
    if args.mask is not None:  # NoData in the mask: not monitored
        mask = load_raster(args.mask, masked=True, chunks=False).fillna(0)
    mon = monitor(_monitor_cube(args.input, args.chunk_size), path=args.folder, mask=mask, n_jobs=args.jobs,
                  **_monitor_options(args))
    print(f"Created the monitor in {mon.path} with {len(mon.dates)} dates")
    _monitor_report(mon, args)


def _monitor_update_cli(args: argparse.Namespace) -> None:
    import warnings

    from ._alert_events import AlertLog
    from ._monitor import open_monitor

    if args.tiles or args.shard is not None:
        if args.at is not None:
            raise ValueError("--at opens one monitor; it is not taken with --tiles")
        from ._monitor_tiles import _update

        result = _update(args.folder, args.input, alerts=args.alerts, log=args.log, late=args.late,
                         band=_monitor_band(args.band), shard=args.shard, n_jobs=args.jobs, verbose=True,
                         chunk=args.chunk_size,
                         **_monitor_sccd_input(args))
        if not result.ok:
            sys.exit(1)
        return
    log = None
    if args.log is not None:
        if os.path.isdir(args.log):
            raise ValueError(f"--log {args.log} is a folder: give a .parquet file (a folder is for --tiles)")
        log = AlertLog(args.log)
    mon = open_monitor(args.folder, at=args.at, n_jobs=args.jobs)
    before = len(mon.dates)
    since = mon.last_date
    if log is not None:
        logged, removed = len(log), 0
        # The previous update again (idempotent): a run may have stopped between the state and the log.
        # Before the update, so that a log of another grid fails before the state advances. With --at
        # it is that of the generation gone back to, which the current line has too.
        log.add(mon.alerts)
    cube = _monitor_cube(args.input, args.chunk_size)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        mon.update(cube, late=args.late, band=_monitor_band(args.band), **_monitor_sccd_input(args))
    for warning in caught:
        if issubclass(warning.category, UserWarning):
            print(f"Warning: {warning.message}")
    print(f"Updated the monitor in {mon.path}: {len(mon.dates) - before} new dates used, of "
          f"{cube.sizes.get('time', 1)} given")
    if log is not None:
        # Only once the update has made a new generation: if it fails, or takes no date, the current
        # one is still of the abandoned line, and its losses stay.
        if args.at is not None and len(mon.dates) > before:
            removed = log.rewind(since)
        log.add(mon.alerts)
        back = f", {removed} taken out by --at" if args.at is not None else ""
        print(f"Alert log {args.log}: {len(log) - logged + removed} new losses, {len(log)} in all{back}")
    _monitor_report(mon, args)


#: The drivers of ``zeit monitor events`` by the extension of its output; None: to_parquet.
_EVENT_DRIVERS = {".gpkg": "GPKG", ".geojson": "GeoJSON", ".shp": "ESRI Shapefile", ".parquet": None}


def _event_logs(paths: list, output: Path) -> list:
    """The log files of ``zeit monitor events``: the files given, and the .parquet of the folders."""
    files = []
    for path in map(Path, paths):
        if not path.is_dir():
            files.append(path)
            continue
        found = sorted(path.glob("*.parquet"))
        if not found:
            raise ValueError(f"no .parquet log in the folder {path}")
        if output.suffix.lower() == ".parquet" and output.resolve().parent == path.resolve():
            raise ValueError(f"the output {output} would be read as a log of {path}: write it elsewhere")
        files += found
    return files


def _refuse_log_as_output(output: Path) -> None:
    """With the output forgotten, the last log would be taken for it and lost."""
    if output.suffix.lower() != ".parquet" or not output.is_file():
        return
    import pyarrow.parquet as pq

    from ._alert_events import _META

    try:
        meta = pq.read_schema(output).metadata or {}
    except (OSError, ValueError):  # not a Parquet file: replaced
        return
    if _META in meta:
        raise ValueError(f"the output {output} is a log of alerts: give the output after the logs")


def _write_events(events, output: Path) -> None:
    """Writes ``events`` beside ``output`` first: a failure keeps the old one, and a GeoPackage that
    is there does not get a second layer."""
    driver = _EVENT_DRIVERS[output.suffix.lower()]
    if driver == "GeoJSON" and events.crs is not None:
        events = events.to_crs("EPSG:4326")  # RFC 7946
    if driver == "ESRI Shapefile":  # it has no date with time, and would warn: the days as text
        events = events.assign(**{name: events[name].dt.strftime("%Y-%m-%d")
                                  for name in ("first_date", "last_date", "confirmed", "updated")})
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".events-") as folder:
        part = Path(folder) / output.name
        if driver is None:
            events.to_parquet(part)
        else:
            events.to_file(part, driver=driver)
        written = sorted(Path(folder).iterdir())
        if driver == "ESRI Shapefile":  # the old indexes would not be of the new shapes
            for suffix in (".shp", ".shx", ".dbf", ".prj", ".cpg", ".qix", ".sbn", ".sbx"):
                if not (Path(folder) / (output.stem + suffix)).exists():
                    output.with_suffix(suffix).unlink(missing_ok=True)
        for file in written:
            os.replace(file, output.parent / file.name)


def _monitor_events_cli(args: argparse.Namespace) -> None:
    from ._alert_events import alert_events

    output = Path(args.output)
    if output.suffix.lower() not in _EVENT_DRIVERS:
        raise ValueError(f"the output {output} must end in {', '.join(_EVENT_DRIVERS)}")
    _refuse_log_as_output(output)
    events = alert_events(_event_logs(args.logs, output), days=args.days, min_area_ha=args.min_area)
    if not len(events):
        print("0 events")
        if output.suffix.lower() == ".geojson":  # an empty one has no columns
            print(f"Warning: GeoJSON cannot hold the columns of no event: {output} was not written")
            return
    else:
        print(f"{len(events)} events, {events.area_ha.sum():,.2f} ha, confirmed from "
              f"{events.confirmed.min().date()} to {events.updated.max().date()}")
    _write_events(events, output)
    print(f"Saved the events to {output}")


def _monitor_status_cli(args: argparse.Namespace) -> None:
    import os

    from rasterio.crs import CRS

    from ._monitor import open_monitor

    if not os.path.exists(os.path.join(args.folder, "current.json")):
        from ._monitor_tiles import describe, monitors_status

        if os.path.isdir(args.folder):
            table = monitors_status(args.folder)
            if len(table):
                print(describe(args.folder, table))
                sys.exit(3 if table["error"].notna().any() else 0)
    mon = open_monitor(args.folder)
    p, grid = mon.params, mon._grid
    print(f"Monitor in {mon.path}")
    print(f"  Method:     {mon.method}, direction {p['direction']}, {p['precision']}")
    if mon.method == "sccd":
        year = "" if p["train_end"] is None else f", alerts from {p['train_end']}"
        # 12 figures: a probability such as 0.999999 must not come out as 1
        print(f"  Parameters: conse {p['conse']}, prob_threshold {p['prob_threshold']:.12g}, outlier_prob "
              f"{p['outlier_prob']:.12g}, max_angle {p['max_angle']:g}, max_queue {p['max_queue']}{year}")
        names = mon._names[0]
        listed = f"{p['n_bands']} without names" if names is None else ", ".join(names)
        print(f"  Bands:      {listed}{', masked by qa' if p['masked_by_qa'] else ''}")
    elif mon.method == "cusum":
        low = "" if p["low"] is None else f", low {p['low']:g}"
        print(f"  Parameters: training {p['train_start']}-{p['train_end'] - 1}, order {p['order']}, slack {p['slack']:g}, "
              f"limit {p['limit']:g}, clip {p['clip']:g}{low}")
    else:
        low = "" if p["low"] is None else f", low {p['low']:g}"
        print(f"  Parameters: training {p['train_start']}-{p['train_end'] - 1}, order {p['order']}, lmbda {p['lmbda']:g}, sigmas {p['sigmas']:g}, "
              f"persistence {p['persistence']}{low}")
        screen = "enter the chart if they last" if p["xbar_sustained"] else "are left out"
        print(f"  Screens:    xbar_train {p['xbar_train']:g}, xbar_monitor {p['xbar_monitor']:g}; "
              f"anomalies beyond it {screen}")
    crs = "no CRS" if grid.crs is None else CRS.from_user_input(grid.crs).to_string()
    cell = "" if grid.transform is None else f", cells of {abs(grid.transform.a):g} x {abs(grid.transform.e):g}"
    print(f"  Grid:       {grid.shape[0]} x {grid.shape[1]} pixels, {crs}{cell}")
    print(f"  Monitored:  {sum(b['modelled'] for b in mon._blocks.values())} pixels with a model, of "
          f"{int(mon._mask.sum())} in the mask")
    if mon.method == "sccd":
        waiting = _monitor_waiting(mon)
        if waiting is not None:
            print(f"  Waiting:    {waiting} pixels for the observations to start a model (not watched now)")
    print(f"  Last date:  {mon.last_date.date()} ({len(mon.dates)} dates)")
    print("  Generations kept:")
    for generation, last, count in mon._generations():
        current = " (current)" if generation == mon._current else ""
        print(f"    {generation}: to {last.date()}, {count} dates{current}")


def _monitor_waiting(mon, seconds: float = 1.0) -> Optional[int]:
    """The pixels of an S-CCD monitor with mode 0, from the states of its blocks; None when
    reading them takes longer than ``seconds``."""
    import time

    began, waiting = time.perf_counter(), 0
    for entry in mon._blocks.values():
        waiting += int((mon._store.load(entry["state"])["mode"] == 0).sum())
        if time.perf_counter() - began > seconds:
            return None
    return waiting


def run_monitor_cli(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    import dask

    from ._threads import resolve

    command = {"start": _monitor_start_cli, "update": _monitor_update_cli,
               "status": _monitor_status_cli, "events": _monitor_events_cli}.get(args.monitor_command)
    if command is None:
        parser.zeit_commands["monitor"].print_help()
        return
    try:
        # dask's own default is every processor: the alerts and the inputs stay within --jobs
        with dask.config.set(scheduler="threads", num_workers=resolve(getattr(args, "jobs", 1))):
            command(args)
    except Exception as e:
        print(f"Error running monitor {args.monitor_command}: {e}")
        sys.exit(1)


def _add_monitor_sccd_input(group) -> None:
    """How ``zeit monitor start`` and ``update`` read the input of S-CCD."""
    group.add_argument("--qa", default=None, help="The name of the Fmask band of the input, such as fmask (without "
                       "it every date is clear; an update needs it when the start had it)")
    group.add_argument("--bands", nargs="+", default=None, metavar="BAND", help="The spectral bands to use, by name "
                       "or 0-based position, in the same order at every update (default: all but --qa)")
    group.add_argument("--scale", type=_monitor_scale, default=None, help="Units of the values: a number (10000 or 1) "
                       "or auto (default: already reflectance x 10000)")


def _add_monitor_args(subparsers) -> None:
    mo_parser = subparsers.add_parser("monitor", help="Continuous monitoring from a saved state (experimental): "
                                                      "train once, then give each new image")
    mo_sub = mo_parser.add_subparsers(dest="monitor_command")
    dates = "(dates in the band names, as save_raster writes them)"
    start = mo_sub.add_parser("start", help="Train on the history and write the state into a folder")
    start.add_argument("input", help=f"The history: one index (ewmacd, cusum) or the bands (sccd) {dates}")
    start.add_argument("folder", help="The folder of the state: new or empty")
    start.add_argument("--method", choices=["ewmacd", "sccd", "cusum"], default="ewmacd", help="The monitoring method "
                       "(default: ewmacd)")
    start.add_argument("--train-end", type=int, default=None, help="ewmacd, cusum (required): first year after the "
                       "training period. sccd (optional): only breaks from this year on are alerts")
    start.add_argument("--direction", choices=["loss", "gain"], default="loss",
                       help="The changes watched: a loss of vegetation or a gain (default: loss)")
    start.add_argument("--mask", default=None, help="Raster of 0/1 on the input's grid: the pixels to monitor "
                       "(NoData counts as 0)")
    start.add_argument("--keep", type=int, default=2, help="Generations of the state kept (default: 2)")
    start.add_argument("--compression", choices=["lz4", "zstd", "none"], default="lz4",
                       help="Compression of the state (default: lz4)")
    start.add_argument("--overwrite", action="store_true", help="Replace the monitor already in the folder")
    start.add_argument("--precision", choices=["float32", "float64"], default="float32",
                       help="Numbers of the state (default: float32)")
    ew = start.add_argument_group("options of --method ewmacd (--train-start, --order, --low and --band: cusum too)")
    ew.add_argument("--train-start", type=int, default=None, help="First year of the training (default: the first)")
    ew.add_argument("--order", type=int, default=None, help="Sine and cosine pairs of the model (default: 2)")
    ew.add_argument("--lmbda", type=float, default=None, help="Weight of each new residual in the EWMA (default: 0.3)")
    ew.add_argument("--sigmas", type=float, default=None, help="Control limits, in standard deviations (default: 3, or "
                    "11 if the input comes from zeit.spatial_normalize)")
    ew.add_argument("--persistence", type=int, default=None, help="Dates a signal must last (default: 3)")
    ew.add_argument("--xbar-train", type=float, default=None, help="X-bar screen of the training (default: 1.5)")
    ew.add_argument("--xbar-monitor", type=float, default=None, help="X-bar screen of later dates (default: 20)")
    ew.add_argument("--xbar-sustained", action=argparse.BooleanOptionalAction, default=None,
                    help="An anomaly beyond --xbar-monitor that lasts --persistence observations is taken, "
                         "as a clearcut; an isolated one is still left out (default: on)")
    ew.add_argument("--low", type=float, default=None, help="Values not above it are missing")
    ew.add_argument("--band", default=None, help="The index in an input with several bands per date")
    cu = start.add_argument_group("options of --method cusum")
    cu.add_argument("--slack", type=float, default=None, help="Required: what each observation takes from the sum, in "
                    "standard deviations (measured: 1 for Sentinel-1 in dB, 2 for HLS NDVI, both normalized)")
    cu.add_argument("--limit", type=float, default=None, help="Required: the sum that confirms a loss (measured: 8 for "
                    "Sentinel-1 with --slack 1 --order 1, 13 for HLS NDVI with --slack 2)")
    cu.add_argument("--clip", type=float, default=None, help="The most one observation counts, in standard deviations "
                    "(default: 6)")
    sc = start.add_argument_group("options of --method sccd")
    _add_monitor_sccd_input(sc)
    sc.add_argument("--conse", type=int, default=None, help="Consecutive anomalous observations to flag a change "
                    "(default: 6)")
    sc.add_argument("--prob-threshold", type=float, default=None, help="Chi-square probability of an anomalous "
                    "observation (default: 0.999999)")
    sc.add_argument("--outlier-prob", type=float, default=None, help="Probability above which one observation is an "
                    "outlier (default: 1 - (1 - prob threshold) / 10, at least 0.99999)")
    sc.add_argument("--max-angle", type=float, default=None, help="Largest angle between the anomalies of a change, "
                    "in degrees (default: 30)")
    sc.add_argument("--detection-bands", nargs="+", default=None, metavar="BAND", help="The bands that find changes, "
                    "by name or 0-based position (default: as zeit.sccd)")
    sc.add_argument("--tmask-bands", nargs="+", default=None, metavar="BAND", help="The bands of the cloud screen, "
                    "by name or 0-based position (default: as zeit.sccd)")
    sc.add_argument("--valid-range", type=float, nargs=2, default=None, metavar=("MIN", "MAX"), help="Values outside "
                    "it are missing, in reflectance x 10000 (default: 0 10000)")
    sc.add_argument("--max-queue", type=int, default=None, help="Most observations a pixel keeps while it waits for "
                    "a model (default: 300; 0: no limit)")
    update = mo_sub.add_parser("update", help="Take new images and report the alerts")
    update.add_argument("folder", help="The folder of the state")
    update.add_argument("input", help=f"The new images {dates}")
    update.add_argument("--late", choices=["error", "skip"], default="error",
                        help="Images older than the last date used: stop (default) or leave them out")
    update.add_argument("--at", default=None, help="Go on from the latest generation kept that ends on this date "
                        "or before, to take a late image (give it with every date since)")
    update.add_argument("--band", default=None, help="ewmacd, cusum: the index in an input with several bands per date")
    update.add_argument("--log", default=None, metavar="FILE", help="Record the new losses in this .parquet "
                        "(zeit.AlertLog), for `zeit monitor events`; with --tiles, a folder of <tile>.parquet")
    _add_monitor_sccd_input(update.add_argument_group("options of a monitor of method sccd"))
    events = mo_sub.add_parser("events", help="The alerts of the logs of `update --log` as polygons")
    events.add_argument("logs", nargs="+", metavar="LOG", help="A log (.parquet), or a folder of them")
    events.add_argument("output", metavar="OUTPUT", help="The events: .gpkg, .geojson, .shp or .parquet")
    events.add_argument("--days", type=float, default=120, help="Most days between the alerts of neighbours of one "
                        "event (default: 120)")
    events.add_argument("--min-area", type=float, default=1.0, metavar="HA", help="Smallest event, in hectares "
                        "(default: 1)")
    status = mo_sub.add_parser("status", help="What a monitor folder holds: parameters, grid, dates, generations; "
                                              "or a table of a folder of monitors")
    status.add_argument("folder", help="The folder of the state, or of many (see --tiles)")
    for p in (start, update):
        p.add_argument("--tiles", action="store_true", help="Many tiles: the input is a folder of <tile>.tif files or "
                       "<tile>/ folders, the state folder holds one monitor per tile (--mask and --alerts are folders)")
        p.add_argument("--shard", default=None, metavar="I/N", help="Only part I (from 0) of N of the tiles (implies "
                       "--tiles; automatic in a Slurm job array)")
        p.add_argument("--alerts", default=None, help="Write the maps of alerts here: a folder of GeoTIFFs, one per "
                       "variable, or a .tif of all")
        p.add_argument("--chunk-size", type=int, default=512, help="Size of the image chunks read (default: 512)")
        p.add_argument("--jobs", type=int, default=-1, help="Threads to use (default: -1, every processor of a Slurm, PBS or LSF job and all but one elsewhere; see `zeit doctor`)")


def run_embeddings_cli(args: argparse.Namespace) -> None:
    import os

    from ._embeddings import load_embeddings
    from ._save import save_raster

    if (args.bbox is None) == (args.region is None):
        raise SystemExit("give the region with --bbox WEST SOUTH EAST NORTH (longitude and latitude) or --region FILE")
    years = None
    if args.years:
        years = []
        for part in args.years:
            first, _, last = part.partition("-")
            years.extend(range(int(first), int(last or first) + 1))
    emb = load_embeddings(tuple(args.bbox) if args.bbox else args.region, source=args.source, years=years,
                          crs=args.crs, res=args.res, version=args.version, variant=args.variant, depth=args.depth,
                          backend=args.backend, store=args.store, cache_dir=args.cache_dir)
    os.makedirs(args.output_dir, exist_ok=True)
    path = save_raster(emb, os.path.join(args.output_dir, f"{args.prefix or args.source}.tif"),
                       compact=getattr(args, "compact", False))
    print(f"Saved {emb.sizes['time']} years x {emb.sizes['band']} dimensions "
          f"({emb.sizes['y']} x {emb.sizes['x']} cells) to {path}")


def run_level2_cli(args: argparse.Namespace) -> None:
    """One Sentinel-2 or Landsat scene (``zeit.level2``) or a Sentinel-2 series of a tile (``run_series``), written to ``--out``."""
    import os

    if (args.input is None) == (args.tile is None):
        raise SystemExit("give one scene (a .SAFE folder or a product name) or a series with --tile TILE --start DATE --end DATE")
    if args.tile is not None and (args.start is None or args.end is None):
        raise SystemExit("--tile needs --start and --end (the dates of the search)")
    if args.input is not None and (args.start or args.end or args.keep_safe or args.max_cloud is not None):
        raise SystemExit("--start, --end, --max-cloud and --keep-safe are for a series (--tile); a scene has none")
    if args.tile is not None and args.water_vapor is not None:
        raise SystemExit("--water-vapor is for one Landsat scene; a series (--tile) is Sentinel-2")
    dem = None if str(args.dem).lower() == "none" else args.dem
    options = {"brdf": not args.no_brdf, "topography": not args.no_topography}
    if args.merge is not None:
        options["merge"] = args.merge
    if args.no_cirrus:
        options["cirrus"] = False
    if args.water_vapor is not None:
        try:
            options["water_vapor"] = float(args.water_vapor)
        except ValueError:
            options["water_vapor"] = args.water_vapor  # a folder of WVP tables
    try:
        if args.tile is not None:
            from ._level2_series import run_series

            table = run_series(args.tile, args.start, args.end, args.out,
                               max_cloud=100.0 if args.max_cloud is None else args.max_cloud, dem=dem,
                               level2_kw=options, keep_safe=args.keep_safe, n_jobs=args.threads)
        else:
            import zeit

            zeit.level2(args.input, dem=dem, n_jobs=args.threads, **options).zeit.save(args.out)
            print(f"Saved the surface reflectance of {args.input} to {args.out}")
            return
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError, TypeError, OSError, RuntimeError) as e:
        print(f"Error: {e}")
        sys.exit(1)
    from ._level2_series import JOURNAL

    counts = table["status"].value_counts() if len(table) else {}
    print(", ".join(f"{counts.get(s, 0)} {s}" for s in ("done", "skipped", "failed", "duplicate")) + f" ({len(table)} products)")
    failed = table.loc[table["status"] == "failed", "product"].tolist() if len(table) else []
    for name in failed:
        print(f"  failed: {name}")
    print(f"Journal: {os.path.join(args.out, JOURNAL)}")
    if failed or not (counts.get("done", 0) + counts.get("skipped", 0)):
        sys.exit(1)


def _add_tile_args(p: argparse.ArgumentParser) -> None:
    """Many tiles, on this computer and on helpers (see `zeit worker`)."""
    g = p.add_argument_group("many tiles, here and on other computers")
    g.add_argument("--tiles", action="store_true", help="The input is a folder of tiles (or a quoted glob such as "
                   "'tiles/*.tif'): run every tile, writing <output_dir>/<tile name>/. Finished tiles are kept: "
                   "running again continues where it stopped")
    g.add_argument("--helpers", action="store_true", help="With --tiles (implied): also send tiles to the computers "
                   "of this computer's group running `zeit worker`")
    g.add_argument("--no-local", action="store_true", help="With --helpers: process nothing here, only hand out "
                   "the tiles and collect the results")
    g.add_argument("--local-cores", type=int, default=None, help="Cores for the tiles processed here (default: "
                   "--jobs: every processor of a job, all but one elsewhere)")
    g.add_argument("--port", type=int, default=47801, help="TCP port the helpers connect to (default: 47801)")
    g.add_argument("--shard", default=None, metavar="I/N", help="With --tiles (implied): process part I (from 0) of N "
                   "of the tiles, tile k being part k mod N's (default: in a Slurm job array, the task's part)")
    g.add_argument("--requeue", action="store_true", help="With --tiles, in a Slurm job: when stopped by SIGTERM "
                   "(#SBATCH --signal=B:TERM@120, before the time limit), requeue the job to continue where it "
                   "stopped (#SBATCH --requeue)")


def run_tiles_cli(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    from ._tiles import Stopped, run_tiles
    from ._tiles._tasks import RUN_OPTIONS

    if args.no_local and not args.helpers:
        raise SystemExit("--no-local needs --helpers: something has to process the tiles")
    sub = parser.zeit_commands[args.command]
    options = {a.dest: getattr(args, a.dest) for a in sub._actions
               if a.option_strings and a.dest not in RUN_OPTIONS}
    cores = args.local_cores if args.local_cores is not None else (args.jobs if args.jobs > 0 else None)
    try:
        result = run_tiles(args.command, args.input, args.output_dir, helpers=args.helpers,
                           local=not args.no_local, local_cores=cores, port=args.port, shard=args.shard, **options)
    except Stopped as stopped:
        sys.exit(_after_sigterm(stopped, args.requeue))
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError, TypeError, OSError, RuntimeError) as e:
        print(f"Error: {e}")
        sys.exit(1)
    sys.exit(0 if result.ok else 1)


def _after_sigterm(stopped, requeue: bool) -> int:
    """A tile run stopped by SIGTERM: requeue the job when asked (and when it finished a tile,
    or the next run would stop in the same place). The exit code."""
    from ._tiles._slurm import requeue as requeue_job

    if not requeue:
        return 128 + 15
    if not stopped.done:
        print("Not requeued: no tile finished before the time limit, so the next run would stop in the same place. "
              "Give the job more time (--time), or more processors.", flush=True)
        return 128 + 15
    try:
        job = requeue_job()
    except (OSError, RuntimeError, ValueError) as e:
        print(f"Could not requeue the job: {e}", flush=True)
        return 128 + 15
    if job is None:
        print("Not requeued: this is not a Slurm job.", flush=True)
        return 128 + 15
    print(f"Requeued job {job}: it continues with the tiles left.", flush=True)
    return 0


def run_tiles_status_cli(args: argparse.Namespace) -> None:
    from ._tiles._journal import describe, read_status

    try:
        status = read_status(args.output_dir)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)
    script = args.script or (status.split or {}).get("script")
    print(describe(status, script=script, shown=args.show))
    sys.exit(0 if not status.failed and not status.missing else 3)


def run_fetch_cli(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.fetch_command == "weights":
        from ._weights import fetch_weights, published

        if not args.names:
            print("The published weights (zeit fetch weights NAME ..., or all):")
            for name, (url, _, what) in published().items():
                print(f"  {name:<16} {what}")
            return
        try:
            for path in fetch_weights(*args.names):
                print(f"{path}")
        except (ValueError, RuntimeError) as e:
            print(f"Error: {e}")
            sys.exit(1)
    elif args.fetch_command == "tiles":
        from ._tiles import fetch_tiles

        try:
            fetch_tiles(args.input, cache_dir=args.cache_dir, threads=args.threads)
        except (ValueError, RuntimeError, OSError) as e:
            print(f"Error: {e}")
            sys.exit(1)
    elif args.fetch_command == "embeddings":
        run_embeddings_cli(args)
    else:
        parser.zeit_commands["fetch"].print_help()


def run_slurm_cli(argv: List[str]) -> None:
    from ._tiles import _slurm
    from ._tiles._tasks import RUN_OPTIONS, check_args, command_name

    args, rest = _slurm.split_args(argv)
    try:
        command = command_name(args.command)
        check_args(command, rest)
    except ValueError as e:
        raise SystemExit(f"zeit slurm: {e}")
    ns = build_parser().parse_args([command, args.input, args.output_dir, *rest])
    sub = build_parser().zeit_commands[command]
    values = {a.dest: getattr(ns, a.dest) for a in sub._actions if a.option_strings and a.dest not in RUN_OPTIONS}
    try:
        job = _slurm.write_script(command, args.input, args.output_dir, values, cpus=args.cpus, mem=args.mem,
                                  time=args.time, partition=args.partition, account=args.account, tasks=args.tasks,
                                  max_running=args.max_running, sbatch=args.sbatch, setup=args.setup,
                                  script=args.script)
    except (ValueError, TypeError, OSError) as e:
        print(f"Error: {e}")
        sys.exit(1)
    print(job.text)
    print(f"Written to {job.path}: {job.tiles} tiles, {job.tasks} tasks.")
    if args.submit:
        try:
            print(_slurm.submit(job.path))
        except RuntimeError as e:
            print(f"Error: {e}")
            sys.exit(1)
    else:
        print(f"Submit it with: sbatch {job.path}")


def run_worker_cli(args: argparse.Namespace) -> None:
    from ._tiles._worker import run_worker

    try:
        run_worker(cores=args.cores, connect=args.connect, join=args.join, maps=args.map or (),
                   cache_dir=args.cache_dir, cache_gb=args.cache_gb)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"Error: {e}")
        sys.exit(1)


def run_helpers_cli(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    from ._tiles import _group

    if args.helpers_command == "invite":
        from ._tiles import invite_helpers

        try:
            joined = invite_helpers(args.minutes, port=args.port)
        except (OSError, RuntimeError) as e:
            print(f"Error: {e}")
            sys.exit(1)
        print(f"{len(joined)} computer(s) joined." if joined else "No computer joined.")
    elif args.helpers_command == "list":
        from ._tiles._pairing import list_helpers

        try:
            found = list_helpers(args.seconds)
        except (OSError, RuntimeError) as e:
            print(f"Error: {e}")
            sys.exit(1)
        if not found:
            print("No helper is waiting for work (busy helpers do not show).")
        for h in found:
            print(f"{h['name']}  {h['address']}  {h['cores']} cores  zeit {h['version']}")
    elif args.helpers_command == "firewall":
        from ._tiles._system import open_firewall

        print(open_firewall(args.port, _group.UDP_PORT))
    elif args.helpers_command == "leave":
        print("This computer left its group." if _group.forget_secret() else "This computer is not in a group.")
    else:
        parser.zeit_commands["helpers"].print_help()


def _add_embeddings_args(em_parser: argparse.ArgumentParser) -> None:
    em_parser.add_argument("output_dir", help="Directory to save the GeoTIFF")
    em_parser.add_argument("--source", choices=["tessera", "alphaearth"], required=True, help="Which embeddings")
    em_parser.add_argument("--bbox", type=float, nargs=4, metavar=("WEST", "SOUTH", "EAST", "NORTH"), default=None,
                           help="Region bounds in longitude and latitude")
    em_parser.add_argument("--region", default=None, help="Vector file of the region (cells outside its polygons are NoData)")
    em_parser.add_argument("--years", nargs="+", default=None, help="Years, e.g. 2018 2020 or 2018-2024 (default: all)")
    em_parser.add_argument("--crs", default=None, help="CRS of the output (default: the region's UTM zone, the native grid)")
    em_parser.add_argument("--res", type=float, default=None, help="Cell size, in units of --crs (default: 10 m)")
    em_parser.add_argument("--version", default=None, help="TESSERA: dataset version (default: v1.1)")
    em_parser.add_argument("--variant", default=None, help="TESSERA: dataset variant (default: the version's)")
    em_parser.add_argument("--depth", type=int, default=None, help="TESSERA v2: the first DEPTH dimensions only")
    em_parser.add_argument("--backend", choices=["source.coop", "gee"], default=None,
                           help="AlphaEarth: the open COGs (default) or Earth Engine")
    em_parser.add_argument("--store", default=None, help="A local copy of the product to read instead of the public one")
    em_parser.add_argument("--cache-dir", default=None, help="Where downloads are kept (default: the embeddings folder of ZEIT_CACHE_DIR, by default ~/.cache/zeit)")
    em_parser.add_argument("--prefix", default=None, help="Name of the output file (default: the source)")
    em_parser.add_argument("--compact", action="store_true",
                           help="Save as int8 (about 1/4 of the size of float32; zeit.load_raster reads it back as float32)")


def run_force_tsa_cli(args: argparse.Namespace) -> None:
    """``zeit.force_tsa`` of a FORCE TSA parameter file; the exit code is 1 when a tile failed."""
    import zeit
    from ._force_prm import ForcePrmError
    from ._force_tsa_run import ForceTsaFailed

    try:
        report = zeit.force_tsa(args.prm, n_jobs=args.jobs, tiles=args.tiles, overwrite=args.overwrite,
                                dry_run=args.dry_run, verbose=True)
    except KeyboardInterrupt:
        sys.exit(130)
    except ForceTsaFailed as e:
        print(e.report)
        sys.exit(1)
    except (ForcePrmError, ValueError, TypeError, OSError, RuntimeError) as e:
        print(f"Error: {e}")
        sys.exit(1)
    print(report)
    if not report.ok:
        sys.exit(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="zeit: Change Detection Python Library")
    subparsers = parser.add_subparsers(dest="command", help="Available algorithms")
    parser.zeit_commands = subparsers.choices
    
    # LandTrendr Subparser
    lt_parser = subparsers.add_parser("landtrendr", help="Run LandTrendr algorithm")
    lt_parser.add_argument("input", help="Path to input multi-band GeoTIFF")
    lt_parser.add_argument("output_dir", help="Directory to save the outputs")
    lt_parser.add_argument("--start-year", type=int, default=None, help="Year of the first band (default: read from the band descriptions, e.g. yr1985)")
    lt_parser.add_argument("--max-segments", type=int, default=6, help="Maximum number of segments (default: 6)")
    lt_parser.add_argument("--jobs", type=int, default=-1, help="Threads to use (default: -1, every processor of a Slurm, PBS or LSF job and all but one elsewhere; see `zeit doctor`)")
    lt_parser.add_argument("--save-vertices", action="store_true", help="Save the raw vertices stack")
    lt_parser.add_argument("--chunk-size", type=int, default=512, help="Size of the image chunks to process at once (default: 512)")
    
    # Event Extraction options
    lt_parser.add_argument("--event-type", choices=["loss", "gain"], default="loss", help="Event type to segment for and map (default: loss)")
    lt_parser.add_argument("--sort-by", choices=["greatest", "newest", "fastest", "longest", "dsnr"], default="greatest", help="How to select the event: dsnr is magnitude standardized by the fit's RMSE, LT-GEE's disturbance signal-to-noise ratio (default: greatest)")
    lt_parser.add_argument("--min-mag", type=float, default=0.0, help="Minimum magnitude filter")
    lt_parser.add_argument("--min-dur", type=int, default=1, help="Minimum duration filter")
    lt_parser.add_argument("--pre-val-thresh", type=float, default=0.0, help="Pre-value threshold filter")
    lt_parser.add_argument("--prefix", default="lt_event", help="Prefix for output metric files")
    lt_parser.add_argument("--output-scale", type=float, default=1.0, help="Scale factor to multiply output values (e.g. 0.0001 to convert back to float NDVI)")
    lt_parser.add_argument("--recovery-threshold", type=float, default=0.25, help="Max allowed recovery rate per year, LT-GEE's recoveryThreshold (default: 0.25)")
    lt_parser.add_argument("--allow-fast-recovery", action="store_true", help="Disable the fast-recovery rejection (LT-GEE's preventOneYearRecovery=false; default here is to reject, i.e. true)")
    lt_parser.add_argument("--spike-threshold", type=float, default=0.9, help="Desawtooth dampening factor, LT-GEE's spikeThreshold (1.0 = no dampening, default: 0.9)")
    lt_parser.add_argument("--best-model-proportion", type=float, default=0.75, help="Prefer the most-vertex candidate model whose p-value is at most (2 - this) times the lowest p-value found, as in the original LandTrendr (default: 0.75, i.e. within 1.25x of the best)")
    lt_parser.add_argument("--vertex-count-overshoot", type=int, default=3, help="LT-GEE's vertexCountOvershoot: extra vertices allowed in the initial candidate pool beyond max_segments + 1, pruned back down before model selection (default: 3)")
    lt_parser.add_argument("--min-observations-needed", type=int, default=6, help="LT-GEE's minObservationsNeeded: below this many observations, skip fitting entirely and pass the raw trajectory through unsegmented (default: 6)")
    lt_parser.add_argument("--no-data-value", type=float, default=None, help="Value marking a missing observation (default: the raster's NoData, or 0 for integer stacks without one)")
    _add_tile_args(lt_parser)
    
    # CCDC Subparser
    ccdc_parser = subparsers.add_parser("ccdc", help="Run CCDC algorithm")
    ccdc_parser.add_argument("input", help="Path to input stacked multi-band GeoTIFF (bands named date_band, as save_raster writes them, or interleaved by date with --dates-file and --num-bands)")
    ccdc_parser.add_argument("output_dir", help="Directory to save the outputs")
    ccdc_parser.add_argument("--num-bands", type=int, default=6, help="With --dates-file: number of bands per date in a stack interleaved by date (default: 6)")
    ccdc_parser.add_argument("--qa-band", type=int, default=-1, help="0-based index, among the bands of each date, of an Fmask QA band (default: -1 for none)")
    ccdc_parser.add_argument("--dates-file", help="Text file with one date per line (ISO date or Python ordinal day), for a stack without dates in its band names")
    ccdc_parser.add_argument("--max-segments", type=int, default=6, help="Maximum number of segments (default: 6)")
    ccdc_parser.add_argument("--chunk-size", type=int, default=512, help="Size of the image chunks to process at once (default: 512)")
    ccdc_parser.add_argument("--jobs", type=int, default=-1, help="Threads to use (default: -1, every processor of a Slurm, PBS or LSF job and all but one elsewhere; see `zeit doctor`)")
    ccdc_parser.add_argument("--conse", type=int, default=6, help="Consecutive anomalous observations to flag a change (default: 6, as in the original CCDC)")
    ccdc_parser.add_argument("--cold", action="store_true", help="Deprecated: same as --conse 6 (now the default)")
    ccdc_parser.add_argument("--prefix", default="ccdc", help="Prefix for output files (default: ccdc)")
    _add_tile_args(ccdc_parser)

    # Shared time-series arguments for the bfast family (bfastmonitor/bfastlite/bfast) and
    # Mann-Kendall: every band in the input is one equally-spaced observation
    # (`start_time + i/frequency`, matching R's `ts`/`time()` semantics), not a real per-band date.
    def _add_timeseries_args(p):
        p.add_argument("input", help="Path to input multi-band GeoTIFF (one band per equally-spaced time step; dates read from the band names)")
        p.add_argument("output_dir", help="Directory to save the output")
        p.add_argument("--chunk-size", type=int, default=512, help="Size of the image chunks to process at once (default: 512)")
        p.add_argument("--jobs", type=int, default=-1, help="Threads to use (default: -1, every processor of a Slurm, PBS or LSF job and all but one elsewhere; see `zeit doctor`)")
        _add_tile_args(p)

    # bfastmonitor Subparser
    bfm_parser = subparsers.add_parser("bfast-monitor", help="Run bfastmonitor (near-real-time disturbance monitoring)")
    _add_timeseries_args(bfm_parser)
    bfm_parser.add_argument("--start-time", type=float, default=None, help="Series start time (e.g. 2015.0; default: from the band dates)")
    bfm_parser.add_argument("--monitor-start-time", required=True, help="Time monitoring begins: a decimal year (2019.0) or a date (2019-01-01)")
    bfm_parser.add_argument("--frequency", type=int, default=None, help="Observations per year (e.g. 23 for 16-day composites; default: from the band dates)")
    bfm_parser.add_argument("--order", type=int, default=3, help="Harmonic order (default: 3)")
    bfm_parser.add_argument("--h", type=float, default=0.25, choices=[0.25, 0.5, 1.0], help="MOSUM window size, as a fraction of history length (default: 0.25)")
    bfm_parser.add_argument("--period", type=int, default=10, choices=[2, 4, 6, 8, 10], help="Monitoring period parameter (default: 10)")
    bfm_parser.add_argument("--alpha", type=float, default=0.05, help="Significance level (default: 0.05)")
    bfm_parser.add_argument("--min-valid", type=int, default=10, help="Minimum valid history observations per pixel (default: 10)")
    bfm_parser.add_argument("--prefix", default="bfast_monitor", help="Prefix for the output file (default: bfast_monitor)")

    # bfastlite Subparser
    bfl_parser = subparsers.add_parser("bfast-lite", help="Run bfastlite (single-pass multiple-breakpoint detection)")
    _add_timeseries_args(bfl_parser)
    bfl_parser.add_argument("--start-time", type=float, default=None, help="Series start time (e.g. 2010.0; default: from the band dates)")
    bfl_parser.add_argument("--frequency", type=int, default=None, help="Observations per year (e.g. 23 for 16-day composites; default: from the band dates)")
    bfl_parser.add_argument("--order", type=int, default=3, help="Harmonic order (default: 3)")
    bfl_parser.add_argument("--h", type=float, default=0.15, help="Minimum segment size, as a fraction of the series length (default: 0.15)")
    bfl_parser.add_argument("--max-breaks-output", type=int, default=5, help="Maximum number of breakpoints to report per pixel (default: 5)")
    bfl_parser.add_argument("--min-valid", type=int, default=20, help="Minimum valid observations per pixel (default: 20)")
    bfl_parser.add_argument("--prefix", default="bfast_lite", help="Prefix for the output file (default: bfast_lite)")

    # bfast (classic) Subparser
    bf_parser = subparsers.add_parser("bfast", help="Run the classic iterative bfast() (trend + season break detection)")
    _add_timeseries_args(bf_parser)
    bf_parser.add_argument("--start-time", type=float, default=None, help="Series start time (e.g. 2000.0; default: from the band dates)")
    bf_parser.add_argument("--frequency", type=int, default=None, help="Observations per year (e.g. 23 for 16-day composites; default: from the band dates)")
    bf_parser.add_argument("--order", type=int, default=3, help="Harmonic order (default: 3)")
    bf_parser.add_argument("--h", type=float, default=0.15, help="Minimum segment size, as a fraction of valid observations (default: 0.15)")
    bf_parser.add_argument("--max-breaks-trend", type=int, default=5, help="Maximum number of trend breakpoints to report per pixel (default: 5)")
    bf_parser.add_argument("--max-breaks-season", type=int, default=5, help="Maximum number of season breakpoints to report per pixel (default: 5)")
    bf_parser.add_argument("--max-iter", type=int, default=10, help="Maximum trend/season re-estimation iterations (default: 10)")
    bf_parser.add_argument("--level", type=float, default=0.05, help="Significance threshold for the preliminary structural-stability pre-check (default: 0.05)")
    bf_parser.add_argument("--min-valid", type=int, default=20, help="Minimum valid observations per pixel (default: 20)")
    bf_parser.add_argument("--prefix", default="bfast", help="Prefix for the output file (default: bfast)")

    # Mann-Kendall Subparser
    mk_parser = subparsers.add_parser("mann-kendall", help="Run the Mann-Kendall trend test + Theil-Sen slope estimator")
    _add_timeseries_args(mk_parser)
    mk_parser.add_argument("--method", choices=["original", "hamed_rao", "yue_wang", "seasonal"], default="hamed_rao", help="Trend test variant (default: hamed_rao)")
    mk_parser.add_argument("--alpha", type=float, default=0.05, help="Significance level (default: 0.05)")
    mk_parser.add_argument("--lag", type=int, default=None, help="First significant lags for the autocorrelation correction (hamed_rao/yue_wang only; default: full series)")
    mk_parser.add_argument("--period", type=int, default=1, help="Season slots for method=seasonal (e.g. 23 for MODIS 16-day cycles; default: 1)")
    mk_parser.add_argument("--min-valid", type=int, default=4, help="Minimum valid observations per pixel (default: 4)")
    mk_parser.add_argument("--prefix", default="mann_kendall", help="Prefix for the output file (default: mann_kendall)")

    # MMU (Minimum Mapping Unit) Filter Subparser
    mmu_parser = subparsers.add_parser("mmu-filter", help="Apply a Minimum Mapping Unit spatial filter to a single-band raster")
    mmu_parser.add_argument("input", help="Path to input single-band GeoTIFF (e.g. a LandTrendr year-of-detection map)")
    mmu_parser.add_argument("output", help="Path to save the filtered GeoTIFF")
    mmu_parser.add_argument("--mmu-pixels", type=int, default=11, help="Minimum patch size in pixels; smaller patches are removed (default: 11)")

    # The cube functions: any raster load_raster reads, <output_dir>/<prefix>.tif out
    def _add_cube_args(p, prefix, what="Path to the input raster (dates in the band names, as save_raster writes them)"):
        p.add_argument("input", help=what)
        p.add_argument("output_dir", help="Directory to save the outputs")
        p.add_argument("--chunk-size", type=int, default=512, help="Size of the image chunks to process at once (default: 512)")
        p.add_argument("--jobs", type=int, default=-1, help="Threads to use (default: -1, every processor of a Slurm, PBS or LSF job and all but one elsewhere; see `zeit doctor`)")
        p.add_argument("--prefix", default=prefix, help=f"Name of the output file (default: {prefix})")
        _add_tile_args(p)

    phen_parser = subparsers.add_parser("phenology", help="Land surface phenology: fit a seasonal curve, extract its metrics")
    _add_cube_args(phen_parser, "phenology")
    phen_parser.add_argument("--curve", default="beck", choices=["beck", "elmore", "gu", "klos", "zhang", "ag", "dl"], help="Curve fitted to each season (default: beck)")
    phen_parser.add_argument("--method", default="threshold", choices=["threshold", "derivative", "gu", "klosterman"], help="How transition dates are read from the curve (default: threshold)")
    phen_parser.add_argument("--weights", default=None, help="Raster of observation weights in [0, 1] on the input's grid and dates (e.g. from zeit.qc_sentinel2_scl)")
    phen_parser.add_argument("--not-annual", action="store_true", help="Metrics per season instead of per year")
    phen_parser.add_argument("--max-seasons", type=int, default=None, help="Seasons to report (default: the number of years)")
    phen_parser.add_argument("--whittaker-lambda", type=float, default=10.0, help="Whittaker smoothing before the fit (default: 10)")

    sm_parser = subparsers.add_parser("smooth", help="Smooth every pixel's series (Whittaker or Savitzky-Golay)")
    _add_cube_args(sm_parser, "smooth")
    sm_parser.add_argument("--method", choices=["whittaker", "savgol"], default="whittaker", help="Smoother (default: whittaker)")
    sm_parser.add_argument("--lmbda", type=float, default=10.0, help="Whittaker: smoothness (default: 10)")
    sm_parser.add_argument("--weights", default=None, help="Whittaker: raster of observation weights in [0, 1] on the input's grid and dates")
    sm_parser.add_argument("--window", type=int, default=5, help="Savitzky-Golay: window length (default: 5)")
    sm_parser.add_argument("--polyorder", type=int, default=2, help="Savitzky-Golay: polynomial order (default: 2)")

    tm_parser = subparsers.add_parser("tmask", help="Flag clouds and shadows from each pixel's series (Tmask): 1 clear, 0 not")
    _add_cube_args(tm_parser, "tmask", what="Path to a (time, band) stack with bands named date_band, as save_raster writes them")
    tm_parser.add_argument("--green", default="green", help="Name of the green band (default: green)")
    tm_parser.add_argument("--swir", default="swir1", help="Name of the SWIR-1 band (default: swir1)")
    tm_parser.add_argument("--scale", type=float, default=10000.0, help="Reflectance scale of the stack (default: 10000; 1 for 0-1 floats)")

    tw_parser = subparsers.add_parser("twdtw", help="Classify every pixel's series by TWDTW against patterns")
    _add_cube_args(tw_parser, "twdtw")
    tw_parser.add_argument("--patterns", required=True, help="CSV of the patterns: columns pattern, date and one value column (or one column per band)")
    tw_parser.add_argument("--band", default=None, help="With a multi-band input and one-band patterns: the band to classify")
    tw_parser.add_argument("--steepness", type=float, default=0.1, help="Steepness of the logistic time weight (default: 0.1)")
    tw_parser.add_argument("--midpoint", type=float, default=50.0, help="Midpoint of the logistic time weight, in days (default: 50)")
    tw_parser.add_argument("--max-elapsed", type=float, default=None, help="Never match observations farther apart than this many days")
    tw_parser.add_argument("--no-cycle", action="store_true", help="Measure elapsed time between dates, not days of the year")

    sn_parser = subparsers.add_parser("snic", help="Segment an image or a series into SNIC superpixels")
    _add_cube_args(sn_parser, "snic", what="Path to the input raster (an image, a stack or a series)")
    sn_parser.add_argument("--spacing", type=float, default=10, help="Pixels between seeds (default: 10)")
    sn_parser.add_argument("--compactness", type=float, default=0.5, help="Larger: more regular segments (default: 0.5, for 0-1 data)")
    sn_parser.add_argument("--grid", choices=["rectangular", "diamond", "hexagonal", "random"], default="rectangular", help="Seed grid (default: rectangular)")
    sn_parser.add_argument("--polygons", action="store_true", help="Also write the segments as polygons with their means (<prefix>.gpkg)")

    fi_parser = subparsers.add_parser("fields", help="Delineate fields by the stochastic watershed (labels, boundary probability)")
    _add_cube_args(fi_parser, "fields", what="Path to the input raster (one image, or a stack or series for --gradient multitemporal)")
    fi_parser.add_argument("--gradient", choices=["tophat", "sobel", "multitemporal"], default=None, help="Edge image to flood (default: sobel for one image, multitemporal for several layers; tophat is the notebook's)")
    fi_parser.add_argument("--combine", choices=["mean", "max"], default="mean", help="With the multitemporal gradient: how the layers' gradients are combined (default: mean)")
    fi_parser.add_argument("--method", choices=["montecarlo", "exact"], default="montecarlo", help="Boundary probability: Monte Carlo of watersheds, or the exact one (thresholds not yet calibrated; default: montecarlo)")
    fi_parser.add_argument("--realizations", type=int, default=None, help="Monte Carlo: number of watersheds (default: 200; 500 with --preset notebook)")
    fi_parser.add_argument("--markers", type=int, default=None, help="Random markers per watershed (default: a density of 1000 per million pixels; a count of 1000 with --preset notebook)")
    fi_parser.add_argument("--marker-density", type=float, default=None, help="Markers per million pixels of the image, instead of --markers (default 1000; F rises up to about 400-1000 and is flat above)")
    fi_parser.add_argument("--min-distance", type=float, default=20, help="Pixels between markers after thinning (default: 20)")
    fi_parser.add_argument("--marker-radius", type=int, default=3, help="Radius of the disk each marker is dilated to (default: 3)")
    fi_parser.add_argument("--low", type=float, default=None, help="Hysteresis, low threshold on the boundary probability (default: 0.1; 0.3 with --preset notebook)")
    fi_parser.add_argument("--high", type=float, default=0.6, help="Hysteresis, high threshold on the boundary probability (default: 0.6)")
    fi_parser.add_argument("--min-size", type=int, default=None, help="Drop objects of fewer pixels before the final watershed (default: 10; 50 with --preset notebook)")
    fi_parser.add_argument("--final", choices=["image", "gradient"], default=None, help="Surface of the final watershed (default: image for one image, else gradient)")
    fi_parser.add_argument("--mask-threshold", type=float, default=None, help="Keep only the pixels where the image is greater than this (e.g. 2000 for Landsat SWIR1 x 10000)")
    fi_parser.add_argument("--mask-quantile", type=float, default=None, help="Keep only the pixels where the image is above its own percentile (0-100), a mask that transfers between regions")
    fi_parser.add_argument("--band", default=None, help="With a stack: the band (name or number) to delineate")
    fi_parser.add_argument("--preset", choices=["notebook"], default=None, help="The MappingDemo notebook's values for every option not given (tophat gradient, 500 realizations, 1000 markers, low 0.3, min size 50, final image, mask threshold 2000)")
    fi_parser.add_argument("--random-state", type=int, default=None, help="Seed of the Monte Carlo")
    fi_parser.add_argument("--polygons", action="store_true", help="Also write the fields as polygons with their area (<prefix>.gpkg)")
    fi_parser.add_argument("--tile", type=int, default=None, help="A raster too large for one call: process tiles of this many pixels per side, each with an overlap, and stitch them; writes labels.tif, boundary.tif and (--polygons) fields.gpkg in the output directory (e.g. 512)")
    fi_parser.add_argument("--overlap", type=int, default=None, help="With --tile: pixels of window around each tile's core (default: max(64, 4 x --min-distance))")

    cl_parser = subparsers.add_parser("classify", help="Classify every pixel with a random forest trained on sample points")
    _add_cube_args(cl_parser, "classes", what="Path to the raster to classify (each band, or date and band, a feature)")
    cl_parser.add_argument("--samples", default=None, help="Vector file of sample points with their class")
    cl_parser.add_argument("--label", default="class", help="Column of the samples holding the class (default: class)")
    cl_parser.add_argument("--model", default=None, help="With --samples: where to save the trained model; without: a model to use (joblib)")
    cl_parser.add_argument("--probability", action="store_true", help="Also write each class's probability")

    som_parser = subparsers.add_parser("som", help="Cluster the pixels with a Self-Organizing Map")
    _add_cube_args(som_parser, "som")
    som_parser.add_argument("--x", type=int, default=3, help="Neurons along the first side of the grid (default: 3)")
    som_parser.add_argument("--y", type=int, default=3, help="Neurons along the second side of the grid (default: 3)")
    som_parser.add_argument("--sample", type=int, default=50000, help="Pixels to train on, at random (0 for all; default: 50000)")
    som_parser.add_argument("--algorithm", choices=["online", "batch"], default="online", help="Training algorithm (default: online)")
    som_parser.add_argument("--sigma", type=float, default=1.0, help="Initial neighbourhood radius (default: 1.0)")
    som_parser.add_argument("--learning-rate", type=float, default=0.5, help="Initial learning rate (default: 0.5)")
    som_parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    cd_parser = subparsers.add_parser("coded", help="Forest degradation and deforestation from the NDFI (CODED)")
    _add_cube_args(cd_parser, "coded", what="Path to a Landsat reflectance series (date_band bands: blue, green, red, "
                                            "nir, swir1, swir2), as save_raster writes it")
    cd_parser.add_argument("--start", default=None, help="Start of the monitoring, a year or a date (default: after the "
                                                         "first training period)")
    cd_parser.add_argument("--train-years", type=float, default=3.0, help="Years of the training period (default: 3)")
    cd_parser.add_argument("--consec", type=int, default=3, help="Consecutive observations that make a change (default: 3)")
    cd_parser.add_argument("--thresh", type=float, default=3.0, help="Change threshold, in RMSEs of the model (default: 3)")
    cd_parser.add_argument("--min-years", type=float, default=3.0, help="Years modelled after a change (default: 3)")
    cd_parser.add_argument("--max-events", type=int, default=3, help="Changes kept per pixel (default: 3)")
    cd_parser.add_argument("--training", default=None, help="Vector file of land cover points for the random forest")
    cd_parser.add_argument("--label", default="label", help="Column of the training points with the class (default: label)")
    cd_parser.add_argument("--forest-label", default=None, help="The class that is forest (default: forest or 1)")
    cd_parser.add_argument("--forest-ndfi", type=float, default=0.5, help="Without training points: forest where the "
                                                                          "model's mean NDFI is at least this (default: 0.5)")

    hz_parser = subparsers.add_parser("bandpass-adjust", help="Sentinel-2 (and optionally Landsat 5/7) reflectance on "
                                                        "Landsat 8's OLI scale (HLS bandpass adjustment)")
    _add_cube_args(hz_parser, "adjusted", what="Path to a reflectance series (date_band bands, as save_raster "
                                                 "writes them)")
    hz_parser.add_argument("--sensor", nargs="+", required=True, help="The sensor of every date (e.g. sentinel-2a), "
                                                                       "or one per date")
    hz_parser.add_argument("--etm", choices=["rma", "ols"], default=None, help="Also take Landsat 5/7 to OLI with "
                                                                              "Roy et al. (2016) (default: no)")
    hz_parser.add_argument("--scale", type=float, default=None, help="Reflectance scale of the stack (default: 10000 "
                                                                     "for integers or values above 2, else 1)")

    em_parser = subparsers.add_parser("embeddings", help="Download the yearly embeddings of a foundation model "
                                                         "(TESSERA, AlphaEarth) over a region, as one GeoTIFF")
    _add_embeddings_args(em_parser)

    wk_parser = subparsers.add_parser("worker", help="Lend this computer to the group: wait for tiles and process "
                                                      "them (see `zeit helpers invite`)")
    wk_parser.add_argument("--join", default=None, metavar="CODE", help="Join a group with the code shown by "
                           "`zeit helpers invite` on one of its computers (the first time only)")
    wk_parser.add_argument("--cores", type=int, default=None, help="Cores to lend (default: all but one; all of a job's)")
    wk_parser.add_argument("--connect", default=None, metavar="HOST[:PORT]", help="The coordinator's address, when "
                           "the broadcasts of the local network do not reach it")
    wk_parser.add_argument("--map", action="append", default=None, metavar="SRC=DST", help="A shared folder mounted "
                           "elsewhere here: tiles the coordinator sees under SRC are read under DST (repeatable), "
                           "e.g. --map Z:/=/mnt/nas")
    wk_parser.add_argument("--cache-dir", default=None, help="Where received tiles are kept (default: the user's "
                           "cache folder)")
    wk_parser.add_argument("--cache-gb", type=float, default=20.0, help="Space the kept tiles may take, in GB "
                           "(default: 20)")

    hp_parser = subparsers.add_parser("helpers", help="The group of computers that process tiles together")
    hp_sub = hp_parser.add_subparsers(dest="helpers_command")
    inv = hp_sub.add_parser("invite", help="Show a code with which other computers join this one's group")
    inv.add_argument("--minutes", type=float, default=10.0, help="How long the code is valid (default: 10)")
    inv.add_argument("--port", type=int, default=47801, help="TCP port (default: 47801)")
    ls = hp_sub.add_parser("list", help="The helpers of the group waiting for work on the local network")
    ls.add_argument("--seconds", type=float, default=5.0, help="How long to listen (default: 5)")
    fw = hp_sub.add_parser("firewall", help="Let helpers reach this computer (Windows: creates the firewall rules)")
    fw.add_argument("--port", type=int, default=47801, help="TCP port (default: 47801)")
    hp_sub.add_parser("leave", help="Take this computer out of its group")

    tl_parser = subparsers.add_parser("tiles", help="The tiles of an output folder: done, failed, still to do")
    tl_sub = tl_parser.add_subparsers(dest="tiles_command")
    st = tl_sub.add_parser("status", help="The tiles of an output folder, across the tasks of a job array: done, "
                                          "failed (with the error and the log), not done, and the --array to "
                                          "submit again (exit code 3 while some are left)")
    st.add_argument("output_dir", help="The output folder of a tile run")
    st.add_argument("--script", default=None, help="The job script to name in the line that submits the rest "
                    "(default: the one zeit slurm wrote)")
    st.add_argument("--show", type=int, default=10, help="Tiles listed per kind (default: 10)")

    from ._tiles._slurm import add_arguments as _slurm_arguments

    sl_parser = subparsers.add_parser("slurm", help="Write the Slurm job script that splits a folder of tiles among "
                                                    "the tasks of a job array (and submit it with --submit); "
                                                    "the options after the output folder that are not its own go "
                                                    "to the command")
    _slurm_arguments(sl_parser)

    fe_parser = subparsers.add_parser("fetch", help="Download beforehand, on a computer with internet access (a "
                                                    "cluster's login node), what zeit would download while "
                                                    "running: weights, tiles, embeddings")
    fe_sub = fe_parser.add_subparsers(dest="fetch_command")
    fw_parser = fe_sub.add_parser("weights", help="The pretrained weights of zeit.ai, into the cache")
    fw_parser.add_argument("names", nargs="*", help="presto, prithvi-tiny-tl, prithvi-100m-tl, prithvi-300m, "
                           "prithvi-300m-tl, prithvi-600m, prithvi-600m-tl, or all (default: list them)")
    ft_parser = fe_sub.add_parser("tiles", help="The tiles of a .txt file of URLs, into the tile cache, where a "
                                                "tile run looks for them first")
    ft_parser.add_argument("input", help="A .txt file of URLs, one per line")
    ft_parser.add_argument("--cache-dir", default=None, help="The tile cache (default: the tiles folder of "
                           "ZEIT_CACHE_DIR)")
    ft_parser.add_argument("--threads", type=int, default=4, help="Tiles downloaded at once (default: 4)")
    fm_parser = fe_sub.add_parser("embeddings", help="The embeddings of a region, as one GeoTIFF that "
                                                     "zeit.load_raster reads (the same as zeit embeddings)")
    _add_embeddings_args(fm_parser)

    l2_parser = subparsers.add_parser("level2", help="Sentinel-2 Level 1C or Landsat Level 1 to surface reflectance "
                                                     "(FORCE's force-l2ps): one scene, or every Sentinel-2 scene of a tile "
                                                     "and dates; one Sentinel-2 scene needs about 22 GiB of RAM (29 with "
                                                     "--merge)")
    l2_parser.add_argument("input", nargs="?", default=None, help="One scene: a .SAFE folder, the name of a Sentinel-2 "
                           "product (downloaded first) or the folder of a Landsat Level 1 product. Not with --tile")
    l2_parser.add_argument("--out", required=True, help="Output folder: the scene's products (boa.tif, qai.tif, ...), "
                           "or with --tile one folder per scene, dem/ and the journal level2_series.json")
    l2_parser.add_argument("--tile", default=None, help="A series: the MGRS tile to search (e.g. 23LKC); finished "
                           "scenes are skipped when run again")
    l2_parser.add_argument("--start", default=None, help="With --tile: first date of the search (e.g. 2023-07-01)")
    l2_parser.add_argument("--end", default=None, help="With --tile: last date of the search, included")
    l2_parser.add_argument("--max-cloud", type=float, default=None, help="With --tile: largest cloud cover, in percent "
                           "(default: 100)")
    l2_parser.add_argument("--dem", default="glo30", help="glo30 (Copernicus GLO-30, downloaded), a DEM raster in "
                           "metres, or none (needs --no-topography) (default: glo30)")
    l2_parser.add_argument("--merge", choices=["improphe", "regression"], default=None, help="Merge the 20 m bands to "
                           "10 m before the correction (default: no merge)")
    l2_parser.add_argument("--water-vapor", default=None, help="Landsat only, and required for it: the precipitable water "
                           "in cm (0: no water vapour correction) or the folder of FORCE's WVP_*.txt tables")
    l2_parser.add_argument("--no-brdf", action="store_true", help="Do not normalise the BRDF")
    l2_parser.add_argument("--no-topography", action="store_true", help="Do not correct the illumination of the terrain "
                           "(no DEM needed)")
    l2_parser.add_argument("--no-cirrus", action="store_true", help="Do not flag cirrus from the cirrus band (Sentinel-2 "
                           "and Landsat 8/9)")
    l2_parser.add_argument("--keep-safe", action="store_true", help="With --tile: keep the downloaded .SAFE folders "
                           "(default: deleted once the scene is done)")
    l2_parser.add_argument("--threads", type=int, default=8, help="Threads of each scene (default: 8)")

    ft_run = subparsers.add_parser("force-tsa", help="Run a FORCE time series analysis parameter file (++PARAM_TSA_START++) "
                                                     "with Zeit: the products of each tile under FORCE's file names")
    ft_run.add_argument("prm", help="The .prm file (DIR_LOWER holds the ARD datacube, DIR_HIGHER receives the products)")
    ft_run.add_argument("--jobs", type=int, default=8, help="Threads (default: 8; NTHREAD_COMPUTE of the file lowers it)")
    ft_run.add_argument("--tiles", nargs="+", default=None, help="Only these tiles (X0069_Y0042 ...) of those the file selects")
    ft_run.add_argument("--overwrite", action="store_true", help="Replace the files of the tiles that have them")
    ft_run.add_argument("--dry-run", action="store_true", help="Print the plan (the calls and the files) and write nothing")

    _add_monitor_args(subparsers)

    dr_parser = subparsers.add_parser("doctor", help="What zeit finds here: threads and where their number comes "
                                                     "from, the job, the caches, the network, the versions")
    dr_parser.add_argument("--no-network", action="store_true", help="Do not check the services zeit downloads from")

    cf_parser = subparsers.add_parser("config", help="The settings zeit keeps for this user (config.toml): "
                                                     "`zeit config threads 12`, `zeit config memory 16GB`, "
                                                     "`zeit config keep off`")
    cf_parser.add_argument("key", nargs="?", default=None, help="threads: the threads of n_jobs=-1 outside a "
                           "batch job (after ZEIT_NUM_THREADS); memory: the memory budget, of what is read into "
                           "memory and of the blocks (after ZEIT_MEMORY); keep: where results computed by blocks "
                           "are kept, a folder or off (after ZEIT_KEEP); without it, every setting")
    cf_parser.add_argument("value", nargs="?", default=None, help="A number of threads, an amount of memory (16GB, "
                           "40%%), off or a folder, or auto (zeit decides); without it, the current value")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["slurm"] and not {"-h", "--help"} & set(argv[1:2]):
        run_slurm_cli(argv[1:])      # its own options, and the command's after them
        return
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "tiles":
        if args.tiles_command == "status":
            run_tiles_status_cli(args)
        else:
            parser.zeit_commands["tiles"].print_help()
    elif args.command != "monitor" and (getattr(args, "tiles", False) is True or getattr(args, "helpers", False) is True
            or getattr(args, "no_local", False) or getattr(args, "shard", None)):  # monitor has its own --tiles
        run_tiles_cli(args, parser)
    elif args.command == "worker":
        run_worker_cli(args)
    elif args.command == "helpers":
        run_helpers_cli(args, parser)
    elif args.command == "landtrendr":
        run_landtrendr(args)
    elif args.command == "ccdc":
        run_ccdc_cli(args)
    elif args.command == "bfast-monitor":
        run_bfast_monitor_cli(args)
    elif args.command == "bfast-lite":
        run_bfast_lite_cli(args)
    elif args.command == "bfast":
        run_bfast_cli(args)
    elif args.command == "mann-kendall":
        run_mann_kendall_cli(args)
    elif args.command == "mmu-filter":
        run_mmu_filter_cli(args)
    elif args.command == "phenology":
        run_phenology_cli(args)
    elif args.command == "smooth":
        run_smooth_cli(args)
    elif args.command == "tmask":
        run_tmask_cli(args)
    elif args.command == "twdtw":
        run_twdtw_cli(args)
    elif args.command == "snic":
        run_snic_cli(args)
    elif args.command == "fields":
        run_fields_cli(args)
    elif args.command == "classify":
        run_classify_cli(args)
    elif args.command == "som":
        run_som_cli(args)
    elif args.command == "coded":
        run_coded_cli(args)
    elif args.command == "bandpass-adjust":
        run_bandpass_cli(args)
    elif args.command == "embeddings":
        run_embeddings_cli(args)
    elif args.command == "level2":
        run_level2_cli(args)
    elif args.command == "force-tsa":
        run_force_tsa_cli(args)
    elif args.command == "monitor":
        run_monitor_cli(args, parser)
    elif args.command == "fetch":
        run_fetch_cli(args, parser)
    elif args.command == "doctor":
        from ._doctor import doctor

        doctor(network=not args.no_network)
    elif args.command == "config":
        from ._config import run

        run(args.key, args.value)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
