import ee
import math
import os
import warnings
import concurrent.futures
from typing import Mapping, Optional, Sequence, Tuple, Union
from ..indices import DEFAULT_METRICS, INDICES, NORMALIZED_DIFFERENCES, canonical_index, parse_metrics
from .auth import initialize_gee
from .harmonization import (
    _CLEAR_BAND,
    _check_index_source,
    check_mask_harmonize,
    check_sensor_options,
    get_harmonized_collection,
    get_sensor_collection,
)
from .composites import create_annual_medoid
from .downloader import download_gee_image
from .roi import check_roi_for_sensor, resolve_roi, roi_bounds
from .drive_sync import submit_drive_export, wait_and_download_task

# Harmonized SR band (Sentinel-1: backscatter band) holding each band role (see zeit.indices) per sensor.
_GEE_BANDS = {
    "landsat": dict(blue="SR_B2", green="SR_B3", red="SR_B4", nir="SR_B5", swir1="SR_B6", swir2="SR_B7"),
    "sentinel2": dict(blue="blue", green="green", red="red", nir="nir", swir1="swir1", swir2="swir2"),
    "hls": dict(blue="blue", green="green", red="red", nir="nir", swir1="swir1", swir2="swir2"),
    "sentinel1": dict(vv="VV", vh="VH"),
}
_GEE_SCALE = {
    "landsat": (2.75e-05, -0.2),
    "sentinel2": (1e-4, 0.0),
    # Earth Engine already ingests NASA/HLS/HLSL30/v002 and HLSS30/v002 as float reflectance.
    "hls": (1.0, 0.0),
    # COPERNICUS/S1_GRD_FLOAT is already linear power.
    "sentinel1": (1.0, 0.0),
}
_SR_BANDS = list(_GEE_BANDS["landsat"].values())

# Earth Engine reducer output suffix of each temporal metric (zeit.indices.parse_metrics).
_EE_SUFFIX = {"median": "p50", "mean": "mean", "std": "stdDev", "min": "min", "max": "max",
              "count": "count"}


def _compute_indices(img: "ee.Image", indices: list, sensor: str = "landsat") -> "ee.Image":
    """Select SR bands and indices from a sensor image.

    Indices are computed on surface reflectance using the sensor's scale and offset
    (Landsat C2 L2: x 2.75e-05, - 0.2; Sentinel-2 harmonized: x 1e-4, + 0.0;
    HLS v2.0: already float surface reflectance, scale 1.0, offset 0.0).
    Sentinel-1 takes only its radar indices, on linear power (VHVV = VH / VV,
    RVI = 4 VH / (VV + VH)).
    Requested SR bands stay as they come. Image properties (system:time_start...) are kept.
    """
    sensor_norm = str(sensor).lower()
    _check_index_source(indices, sensor_norm)
    band_map = _GEE_BANDS[sensor_norm]
    band_list = list(band_map.values())
    scale, offset = _GEE_SCALE[sensor_norm]
    refl = img.select(band_list) if (scale, offset) == (1.0, 0.0) else img.select(band_list).multiply(scale).add(offset)
    band = lambda role: refl.select(band_map[role])
    out = img.select([])
    for b in indices:
        name = canonical_index(b)
        if name is None:
            src_name = band_map.get(str(b).lower(), b)
            out = out.addBands(img.select([src_name]))
            continue
        if name == "NDFI" and sensor_norm == "sentinel2":
            raise ValueError(
                "NDFI is not supported for sensor='sentinel2': Souza et al. (2005) endmembers are Landsat-specific."
            )
        if name in NORMALIZED_DIFFERENCES:
            index = refl.normalizedDifference([band_map[r] for r in INDICES[name]])
        elif name == "kNDVI":
            index = refl.normalizedDifference([band_map["nir"], band_map["red"]]).pow(2).tanh()
        elif name == "NDFI":
            from .._sma import SOUZA_2005
            fr = refl.select([band_map[r] for r in INDICES["NDFI"]]).unmix(
                [[v / 10000 for v in SOUZA_2005[k]] for k in ("gv", "shade", "npv", "soil", "cloud")], True, True)
            index = fr.expression("((GV / (1 - SHADE)) - (NPV + SOIL)) / ((GV / (1 - SHADE)) + NPV + SOIL)",
                                  {"GV": fr.select(0), "SHADE": fr.select(1), "NPV": fr.select(2),
                                   "SOIL": fr.select(3)})
        elif name in ("TCB", "TCG", "TCW", "TCD"):
            from .._tasseled import CRIST_1985

            def component(key):
                letters = ("B", "G", "R", "N", "S1", "S2")
                return refl.expression(
                    " + ".join(f"({c}) * {r}" for c, r in zip(CRIST_1985[key], letters)),
                    {r: band(role) for r, role in zip(letters, INDICES[name])})

            if name == "TCD":
                index = component("brightness").subtract(component("greenness")).subtract(component("wetness"))
            else:
                index = component({"TCB": "brightness", "TCG": "greenness", "TCW": "wetness"}[name])
        elif name == "VHVV":
            index = refl.expression("VH / VV", {"VH": band("vh"), "VV": band("vv")})
        elif name == "RVI":
            index = refl.expression("4 * VH / (VV + VH)", {"VH": band("vh"), "VV": band("vv")})
        elif name == "EVI":
            index = refl.expression(
                "2.5 * (NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1)",
                {"NIR": band("nir"), "RED": band("red"), "BLUE": band("blue")})
        else:  # SAVI
            index = refl.expression(
                "1.5 * (NIR - RED) / (NIR + RED + 0.5)", {"NIR": band("nir"), "RED": band("red")})
        out = out.addBands(index.rename(name).toFloat())
    return out


def _band_names(indices: Optional[list], sensor: str = "landsat") -> list:
    """Output names of `_compute_indices`: indices in their registered spelling."""
    band_map = _GEE_BANDS[str(sensor).lower()]
    default = list(band_map.values())
    return [canonical_index(b) or band_map.get(str(b).lower(), b) for b in (indices or default)]


def _warn_large_10m(roi, scale: float, n_bands: int, method: str) -> None:
    """Emit a warning when a 10 m download covers an area estimated above 1 GB per image."""
    if scale > 10 or method == "drive":
        return
    try:
        west, south, east, north = roi_bounds(roi)
    except (TypeError, ValueError):
        return
    lat_mid = math.radians((south + north) / 2.0)
    width_m = abs(east - west) * 111_320.0 * max(math.cos(lat_mid), 1e-6)
    height_m = abs(north - south) * 111_320.0
    n_px = (width_m / scale) * (height_m / scale)
    est_mb = (n_px * n_bands * 4) / (1024.0 * 1024.0)
    if est_mb > 1024.0:
        warnings.warn(
            f"Estimated single-image size at {scale:g} m is ~{est_mb:.0f} MB "
            f"({n_bands} float32 band(s)); large areas at 10 m may be routed to Google Drive.",
            UserWarning,
            stacklevel=3,
        )


def _resolve_indices(indices: Optional[list], bands: Optional[list]) -> Optional[list]:
    """`indices`, or the value of its deprecated alias `bands`."""
    if bands is None:
        return indices
    if indices is not None:
        raise TypeError("Pass indices only: bands is its deprecated name.")
    warnings.warn("`bands` is deprecated, use `indices` (it takes the same SR bands and "
                  "index names).", DeprecationWarning, stacklevel=3)
    return bands


def _stm_reducer_plan(metrics: list) -> Tuple[list, list]:
    """Percentiles and plain reducers (by metric name) one combined reducer needs."""
    pct = {int(m[1:]) for m in metrics if m.startswith("p")}
    if "median" in metrics:
        pct.add(50)
    if "iqr" in metrics:
        pct.update((25, 75))
    simple = [m for m in ("mean", "std", "min", "max", "count") if m in metrics]
    return sorted(pct), simple


def _stm_output_sources(band: str, metric: str) -> list:
    """Reducer output band(s) a metric is read from: one, or (p75, p25) for the IQR."""
    if metric == "iqr":
        return [f"{band}_p75", f"{band}_p25"]
    return [f"{band}_{_EE_SUFFIX.get(metric, metric)}"]


def compute_stm(col: "ee.ImageCollection", indices: Optional[list] = None,
                metrics: Sequence[str] = DEFAULT_METRICS, sensor: str = "landsat") -> "ee.Image":
    """Spectral temporal metrics of a harmonized collection, computed by Earth Engine.

    indices: Indices and SR bands, as in `download_gee_timeseries` (default: the six SR
        bands).
    metrics: as in `zeit.indices.parse_metrics`.
    sensor: ``"landsat"`` (default), ``"sentinel2"``, ``"hls"`` or ``"sentinel1"`` (VV, VH,
        VHVV and RVI, in linear power; the default indices are VV and VH).

    Indices are computed on every image first, then each metric is taken over time with
    one combined reducer. Bands are named "<band>_<metric>" (e.g. "NDVI_p10"), ordered
    band by band, as in `zeit.cube.build_spectral_temporal_metrics`.
    """
    metrics = parse_metrics(metrics, extended=False)
    _check_index_source(indices, sensor)
    names = _band_names(indices, sensor=sensor)
    pct, simple = _stm_reducer_plan(metrics)
    reducers = ([ee.Reducer.percentile(pct)] if pct else []) + [
        {"mean": ee.Reducer.mean, "std": ee.Reducer.stdDev, "min": ee.Reducer.min,
         "max": ee.Reducer.max, "count": ee.Reducer.count}[m]() for m in simple]
    reducer = reducers[0]
    for r in reducers[1:]:
        reducer = reducer.combine(r, sharedInputs=True)

    stats = col.map(lambda img: _compute_indices(img, names, sensor=sensor)).reduce(reducer)
    out = []
    for b in names:
        for m in metrics:
            src = _stm_output_sources(b, m)
            img = stats.select(src[0])
            if len(src) == 2:
                img = img.subtract(stats.select(src[1]))
            out.append(img.toFloat().rename(f"{b}_{m}"))
    return ee.Image.cat(out)


def _s1_year(col: "ee.ImageCollection", year: int) -> Optional["ee.ImageCollection"]:
    """The Sentinel-1 passes of a year; None, with a warning, when there is none (no file is written for it)."""
    yearly = col.filterDate(f"{year}-01-01", f"{year + 1}-01-01")
    if yearly.size().getInfo():
        return yearly
    warnings.warn(f"No Sentinel-1 pass in {year}: no file is written for that year.", UserWarning, stacklevel=3)
    return None


def _filter_dense_stack_noise(
    raw_path: str,
    out_path: str,
    dates: Sequence[str],
    per_date_bands: Sequence[str],
    blue_band: str,
    keep_bands: Sequence[str],
    scale_offset: Tuple[float, float],
    noise_pair: Tuple[float, float],
) -> Tuple[int, int]:
    """Run FORCE's iterative noise filter locally on an unmasked dense GEE stack GeoTIFF.

    Expects ``raw_path`` to hold ``len(dates) * len(per_date_bands)`` bands ordered by date
    then band (the layout of ``ee.ImageCollection.toBands()``), including ``blue_band`` and
    ``"zeit_clear"``. Writes ``out_path`` containing only ``keep_bands`` per date, with
    rejected observations set to nodata and coherent masked observations restored.
    """
    import numpy as np
    import pandas as pd
    import rasterio

    from .._threads import resolve
    from .._tsa import _force_calendar, _noise_block_scaled_counts

    above, below = float(noise_pair[0]), float(noise_pair[1])
    n_dates = len(dates)
    n_per_date = len(per_date_bands)
    blue_idx = list(per_date_bands).index(blue_band)
    clear_idx = list(per_date_bands).index(_CLEAR_BAND)
    keep_indices = [list(per_date_bands).index(b) for b in keep_bands]
    n_keep = len(keep_bands)

    with rasterio.open(raw_path) as src:
        expected = n_dates * n_per_date
        if src.count != expected:
            raise ValueError(
                f"Expected {expected} bands ({n_dates} dates x {n_per_date} bands) in {raw_path}, "
                f"got {src.count}."
            )
        blue_raw = np.stack([src.read(t * n_per_date + blue_idx + 1) for t in range(n_dates)], axis=0)
        clear_raw = np.stack([src.read(t * n_per_date + clear_idx + 1) for t in range(n_dates)], axis=0)

        src_nodata = src.nodata
        if src_nodata is not None and np.isfinite(src_nodata):
            is_nodata = (~np.isfinite(blue_raw)) | (blue_raw == src_nodata)
        else:
            is_nodata = ~np.isfinite(blue_raw)

        valid = (clear_raw > 0.5) & (~is_nodata)
        scale, offset = scale_offset
        s_arr = np.full(n_dates, float(scale), dtype=np.float64)
        o_arr = np.full(n_dates, float(offset), dtype=np.float64)
        rn = src_nodata if (src_nodata is not None and np.isfinite(src_nodata)) else None

        ce = _force_calendar(pd.DatetimeIndex(dates))
        threads = resolve(-1)
        keep, n_removed, n_restored = _noise_block_scaled_counts(
            blue_raw, valid, ce, s_arr, o_arr, 10000.0, above, below, "force", threads, raw_nodata=rn
        )

        dtype = np.dtype(src.dtypes[0])
        if np.issubdtype(dtype, np.floating):
            out_nodata = float("nan")
        else:
            out_nodata = src_nodata if src_nodata is not None else 0

        profile = src.profile.copy()
        profile.update(count=n_dates * n_keep, nodata=out_nodata)
        descriptions = src.descriptions or (None,) * src.count

        with rasterio.open(out_path, "w", **profile) as dst:
            for t in range(n_dates):
                drop = ~keep[t]
                for k, b_idx in enumerate(keep_indices):
                    src_band_idx = t * n_per_date + b_idx + 1
                    dst_band_idx = t * n_keep + k + 1
                    arr = src.read(src_band_idx)
                    if drop.any():
                        arr = arr.copy()
                        arr[drop] = out_nodata
                    dst.write(arr, dst_band_idx)
                    desc = descriptions[src_band_idx - 1]
                    dst.set_band_description(dst_band_idx, desc or f"{dates[t]}_{keep_bands[k]}")
            dst.update_tags(
                ZEIT_NOISE=f"above={above:g},below={below:g}",
                ZEIT_NOISE_REMOVED=str(int(n_removed)),
                ZEIT_NOISE_RESTORED=str(int(n_restored)),
            )

    return int(n_removed), int(n_restored)


def download_gee_timeseries_drive(
    roi: Union[str, tuple, list, "ee.Geometry"],
    start_date: str,
    end_date: str,
    out_dir: str,
    tile_label: str,
    indices: Optional[list] = None,
    project: Optional[str] = None,
    drive_folder: str = "zeit_exports",
    max_concurrent_tasks: int = 10,
    delete_after: bool = True,
    poll_interval: int = 15,
    bands: Optional[list] = None,
    mask: Union[str, Sequence[str], None] = None,
    harmonize: Optional[str] = None,
    fit: str = "rma",
    sensor: str = "landsat",
    cloud: Optional[str] = None,
    cs_band: str = "cs_cdf",
    cs_threshold: float = 0.60,
    nir: Optional[str] = None,
    scale: Optional[float] = None,
    buffer: Optional[Union[float, Mapping[str, float]]] = None,
    relative_orbit: Optional[Union[int, str]] = None,
    orbit_state: Optional[str] = None,
) -> list:
    """
    Downloads an annual-medoid time series via GEE batch Export.image.toDrive
    instead of the synchronous getDownloadURL tiling in download_gee_timeseries.
    Submits one export task per year up front (so GEE computes them in
    parallel server-side), then polls/downloads finished files with bounded
    local concurrency -- avoiding the per-request compute overhead that makes
    method='direct' slow for a full multi-decade time series.

    Args:
        roi: Region of interest: a Landsat WRS-2 tile id ('217/076'), a
            (min_lon, min_lat, max_lon, max_lat) bbox, or an ee.Geometry.
        start_date, end_date (str): YYYY-MM-DD, both included.
        out_dir (str): Local directory to save the downloaded GeoTIFFs.
        tile_label (str): Identifier (e.g. "214_064") used to prefix filenames
            and the Drive export description, so concurrent tiles don't collide.
        indices (list, optional): Indices (e.g. ["NDVI"]) and SR bands to export, as
            in download_gee_timeseries. If None, keeps the raw harmonized SR_B2-SR_B7
            bands.
        project (str, optional): Google Cloud Project ID.
        drive_folder (str): Google Drive folder name used for every export
            in this batch (created automatically by GEE on first export).
        max_concurrent_tasks (int): How many years to have in flight
            (submitted-but-not-yet-downloaded) at once.
        delete_after (bool): Delete each file from Drive once downloaded
            locally, so a multi-tile batch doesn't fill up Drive quota.
        poll_interval (int): Seconds between task-status checks.
        bands (list, optional): Deprecated name of `indices`.
        mask (str or sequence, optional): Classes to mask, from "cloud", "shadow", "cirrus",
            "snow" and "water" (as in zeit.build_annual_composites), or "none" to remove only the
            pixels without data. Default None (changed in 3.13.0, it masked bits 3 and 4 only): cloud,
            shadow, cirrus and snow, not water, the convention of all of Zeit, with the STAC builders'
            QA_PIXEL bits (fill always, dilated cloud, cirrus and the clear bit). Add water with
            mask=("cloud", "shadow", "cirrus", "snow", "water"). LT-GEE's maskThese is
            ("cloud", "shadow", "snow").
        harmonize (str, optional): "oli_to_etm" adjusts Landsat 8/9 to ETM+ (Roy et al. 2016,
            what LT-GEE 0.1's harmonizationRoy does with fit="rma"), "etm_to_oli" adjusts
            Landsat 5/7 to OLI. None (default) leaves the sensors as they come, as
            LT-GEE 0.2.0 does on Collection 2.
        fit (str): "rma" (default) or "ols", the regression of Roy et al.'s lines.
        buffer (float or Mapping, optional): Buffer distance in metres around masked classes,
            applied server-side with ``focalMax``.
        sensor (str): "landsat" (default), "sentinel2", "hls" or "sentinel1". With "sentinel1"
            the yearly composite is the mean in linear power, not the medoid, and indices are
            computed from that mean; a year without a pass is skipped with a warning.
        relative_orbit (int or str, optional): Sentinel-1 only, as in `download_gee_timeseries`.
        orbit_state (str, optional): Sentinel-1 only, "ascending" or "descending".

    Returns:
        list[str]: Local file paths successfully downloaded.
    """
    indices = _resolve_indices(indices, bands)
    cfg = check_sensor_options(
        sensor,
        mask=mask,
        harmonize=harmonize,
        fit=fit,
        cloud=cloud,
        cs_band=cs_band,
        cs_threshold=cs_threshold,
        nir=nir,
        indices=indices,
        scale=scale,
        buffer=buffer,
        relative_orbit=relative_orbit,
        orbit_state=orbit_state,
    )
    check_roi_for_sensor(roi, cfg["sensor"])
    sensor_name = cfg["sensor"]
    initialize_gee(project=project)

    geom = resolve_roi(roi) if sensor_name == "landsat" else resolve_roi(roi, sensor=sensor_name)
    os.makedirs(out_dir, exist_ok=True)

    # Medoid selection runs on the raw spectral bands (matching LT-GEE's own
    # medoidMosaic: squared distance to the annual per-band median summed across
    # all SR bands); indices are derived only from the single per-year composite
    # pixel that selection picks.
    if sensor_name == "landsat":
        ls_kw = dict(mask=cfg["mask"], harmonize=cfg["harmonize"], fit=cfg["fit"])
        if buffer is not None:
            ls_kw.update(buffer=buffer, scale=cfg["scale"])
        col = get_harmonized_collection(geom, start_date, end_date, **ls_kw)
    elif sensor_name == "sentinel1":
        col = get_sensor_collection(geom, start_date, end_date, sensor=sensor_name,
                                    relative_orbit=cfg["relative_orbit"], orbit_state=cfg["orbit_state"])
    else:
        s_kw = dict(
            sensor=sensor_name, mask=mask,
            harmonize=harmonize, fit=fit, cloud=cloud,
            cs_band=cfg["cs_band"], cs_threshold=cfg["cs_threshold"], nir=cfg["nir"],
        )
        if buffer is not None:
            s_kw.update(buffer=buffer, scale=cfg["scale"])
        col = get_sensor_collection(geom, start_date, end_date, **s_kw)

    start_year = int(start_date.split('-')[0])
    end_year = int(end_date.split('-')[0])
    years = list(range(start_year, end_year + 1))

    downloaded = []

    def _submit(year):
        if sensor_name == "sentinel1":
            yearly = _s1_year(col, year)
            if yearly is None:
                return None
            medoid_raw = yearly.mean().toFloat()
        else:
            medoid_raw = create_annual_medoid(col, year)
        img_medoid = _compute_indices(medoid_raw, indices, sensor=sensor_name) if indices else medoid_raw
        prefix = f"{tile_label}_{year}"
        task = submit_drive_export(img_medoid, prefix, drive_folder, geom.bounds(), scale=cfg["scale"])
        return year, prefix, task

    def _wait(year_prefix_task):
        year, prefix, task = year_prefix_task
        out_path = os.path.join(out_dir, f"{prefix}.tif")
        print(f"[{tile_label}] Waiting on year {year} (task {task.id})...")
        result = wait_and_download_task(
            task, drive_folder, prefix, out_path,
            poll_interval=poll_interval, delete_after=delete_after,
        )
        if result:
            print(f"[{tile_label}] Downloaded year {year} -> {result}")
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrent_tasks) as executor:
        submitted = [s for s in map(_submit, years) if s is not None]
        for result in executor.map(_wait, submitted):
            if result:
                downloaded.append(result)

    print(f"[{tile_label}] Finished: {len(downloaded)}/{len(years)} years downloaded.")
    return downloaded


def download_gee_timeseries(
    roi: Union[str, tuple, list, "ee.Geometry"],
    start_date: str, 
    end_date: str, 
    out_dir: str, 
    method: str = 'auto',
    composite_type: str = 'annual',
    indices: Optional[list] = None,
    project: Optional[str] = None,
    metrics: Sequence[str] = DEFAULT_METRICS,
    bands: Optional[list] = None,
    mask: Union[str, Sequence[str], None] = None,
    harmonize: Optional[str] = None,
    fit: str = "rma",
    sensor: str = "landsat",
    cloud: Optional[str] = None,
    cs_band: str = "cs_cdf",
    cs_threshold: float = 0.60,
    nir: Optional[str] = None,
    scale: Optional[float] = None,
    buffer: Optional[Union[float, Mapping[str, float]]] = None,
    noise: Optional[Tuple[float, float]] = None,
    relative_orbit: Optional[Union[int, str]] = None,
    orbit_state: Optional[str] = None,
) -> None:
    """
    Downloads time series data from Google Earth Engine.
    
    Args:
        roi (str, tuple, list, or ee.Geometry): Region of interest: a Landsat
            WRS-2 tile id such as '217/076' (downloads that tile's footprint
            bounding box), a (min_lon, min_lat, max_lon, max_lat) bbox, or an
            ee.Geometry.
        start_date (str): Start date (YYYY-MM-DD).
        end_date (str): End date (YYYY-MM-DD), included.
        out_dir (str): Output directory to save the files.
        method (str): Download method passed to download_gee_image: 'auto' (default;
            tiled direct download, falling back to Drive export for very large or
            compute-heavy images), 'direct' or 'drive'.
        composite_type (str): 'annual' (one medoid composite per year, for LandTrendr),
            'dense' (every observation in one stack, for CCDC) or 'stm' (spectral
            temporal metrics: per-year statistics of each band or index over every clear
            observation, one file per year).
        indices (list, optional): Indices (NDVI, EVI, SAVI, kNDVI, NBR, NDMI, NDWI,
            MNDWI) and SR bands (SR_B2-SR_B7) to export. Default: the six SR bands.
        project (str, optional): Google Cloud Project ID for authentication.
        metrics (list): With composite_type='stm', the statistics to export: median,
            mean, std, min, max, iqr, count, or a percentile such as 'p10'.
        bands (list, optional): Deprecated name of `indices`.
        mask (str or sequence, optional): Classes to mask, from "cloud", "shadow", "cirrus",
            "snow" and "water" (as in zeit.build_annual_composites), or "none" to remove only the
            pixels without data. Default None (changed in 3.13.0, it masked bits 3 and 4 only): cloud,
            shadow, cirrus and snow, not water, the convention of all of Zeit, with the STAC builders'
            QA_PIXEL bits (fill always, dilated cloud, cirrus and the clear bit). Add water with
            mask=("cloud", "shadow", "cirrus", "snow", "water"). LT-GEE's maskThese is
            ("cloud", "shadow", "snow").
        harmonize (str, optional): "oli_to_etm" adjusts Landsat 8/9 to ETM+ (Roy et al. 2016,
            what LT-GEE 0.1's harmonizationRoy does with fit="rma"), "etm_to_oli" adjusts
            Landsat 5/7 to OLI. None (default) leaves the sensors as they come, as
            LT-GEE 0.2.0 does on Collection 2.
        fit (str): "rma" (default) or "ols", the regression of Roy et al.'s lines.
        buffer (float or Mapping, optional): Buffer distance in metres around masked classes,
            applied server-side with ``focalMax``.
        noise (tuple[float, float], optional): ``(above, below)`` thresholds for FORCE's noise
            filter (``zeit.screen_noise``). Supported for ``composite_type="dense"``: downloads
            unmasked bands with ``"zeit_clear"``, filters locally on blue reflectance x 10000,
            and drops temporary bands. Rejected for ``"annual"`` and ``"stm"``.
        sensor (str): "landsat" (default), "sentinel2", "hls" or "sentinel1". Sentinel-1
            (``COPERNICUS/S1_GRD_FLOAT``: IW, VV and VH, sigma0 in linear power, without
            radiometric terrain flattening; see `get_sentinel1_collection`) takes ``indices``
            among VV, VH, VHVV and RVI (default VV and VH), has a default scale of 10 m and
            refuses ``mask``, ``harmonize``, ``cloud``, ``nir``, ``buffer`` and ``noise``. Its
            ``'annual'`` composite is the mean in linear power (``sentinel1_mean_<year>.tif``),
            with the indices computed from that mean, and a year without a pass is skipped with
            a warning; ``'dense'`` writes one observation per pass and an ``Orbit`` column in
            ``sentinel1_dates.csv``.
        relative_orbit (int or str, optional): Sentinel-1 only. A relative orbit number (1 to
            175), or ``"auto"`` for the orbit and pass with the most passes. None keeps every
            orbit, with a warning when there is more than one.
        orbit_state (str, optional): Sentinel-1 only, "ascending" or "descending".
    """
    if composite_type not in ('annual', 'dense', 'stm'):
        raise NotImplementedError(f"Composite type '{composite_type}' is not currently supported.")
    indices = _resolve_indices(indices, bands)
    cfg = check_sensor_options(
        sensor,
        mask=mask,
        harmonize=harmonize,
        fit=fit,
        cloud=cloud,
        cs_band=cs_band,
        cs_threshold=cs_threshold,
        nir=nir,
        indices=indices,
        scale=scale,
        buffer=buffer,
        noise=noise,
        relative_orbit=relative_orbit,
        orbit_state=orbit_state,
    )
    if cfg["noise"] is not None and composite_type != 'dense':
        raise ValueError(
            f"noise={noise!r} is only supported for composite_type='dense', not {composite_type!r}: "
            "FORCE's iterative per-pixel noise filter does not run on Earth Engine's server. "
            "Use composite_type='dense' with noise=(above, below) to filter locally, or call "
            "zeit.screen_noise on a downloaded dense stack."
        )
    check_roi_for_sensor(roi, cfg["sensor"])
    sensor_name = cfg["sensor"]
    use_noise = cfg["noise"] is not None
    if composite_type == 'stm':
        metrics = parse_metrics(metrics, extended=False)
    n_bands = len(_band_names(indices, sensor=sensor_name)) * (len(metrics) if composite_type == 'stm' else 1)
    _warn_large_10m(roi, cfg["scale"], n_bands, method)
    initialize_gee(project=project)

    geom = resolve_roi(roi) if sensor_name == "landsat" else resolve_roi(roi, sensor=sensor_name)

    os.makedirs(out_dir, exist_ok=True)

    print(f"Preparing {sensor_name} collection...")
    if sensor_name == "landsat":
        ls_kw = dict(mask=cfg["mask"], harmonize=cfg["harmonize"], fit=cfg["fit"])
        if buffer is not None:
            ls_kw.update(buffer=buffer, scale=cfg["scale"])
        if use_noise:
            ls_kw["keep_clear_band"] = True
        col = get_harmonized_collection(geom, start_date, end_date, **ls_kw)
    elif sensor_name == "sentinel1":
        col = get_sensor_collection(geom, start_date, end_date, sensor=sensor_name,
                                    relative_orbit=cfg["relative_orbit"], orbit_state=cfg["orbit_state"])
    else:
        s_kw = dict(
            sensor=sensor_name, mask=mask,
            harmonize=harmonize, fit=fit, cloud=cloud,
            cs_band=cfg["cs_band"], cs_threshold=cfg["cs_threshold"], nir=cfg["nir"],
        )
        if buffer is not None:
            s_kw.update(buffer=buffer, scale=cfg["scale"])
        if use_noise:
            s_kw["keep_clear_band"] = True
        col = get_sensor_collection(geom, start_date, end_date, **s_kw)

    start_year = int(start_date.split('-')[0])
    end_year = int(end_date.split('-')[0])
    file_prefix = sensor_name
    dates_filename = "ccdc_dates.csv" if sensor_name == "landsat" else f"{sensor_name}_dates.csv"

    if composite_type == 'annual' and sensor_name == "sentinel1":
        # Radar: the mean in linear power (speckle averages out; a medoid would keep it), and the
        # indices from that mean.
        print(f"Computing annual means from {start_year} to {end_year}...")
        for year in range(start_year, end_year + 1):
            print(f"Processing year {year}...")
            yearly = _s1_year(col, year)
            if yearly is None:
                continue
            img_mean = yearly.mean().toFloat()
            if indices:
                img_mean = _compute_indices(img_mean, indices, sensor=sensor_name)
            filename = os.path.join(out_dir, f"{file_prefix}_mean_{year}.tif")
            download_gee_image(img_mean, geom, filename, method=method, scale=cfg["scale"])
    elif composite_type == 'annual':
        # Medoid selection runs on the raw spectral bands (matching LT-GEE's own
        # medoidMosaic); indices are derived only from the single per-year composite
        # pixel that selection picks.
        print(f"Extracting annual composites from {start_year} to {end_year}...")
        for year in range(start_year, end_year + 1):
            print(f"Processing year {year}...")
            medoid_raw = create_annual_medoid(col, year)
            img_medoid = _compute_indices(medoid_raw, indices, sensor=sensor_name) if indices else medoid_raw
            filename = os.path.join(out_dir, f"{file_prefix}_medoid_{year}.tif")
            download_gee_image(img_medoid, geom, filename, method=method, scale=cfg["scale"])
    elif composite_type == 'dense':
        keep_bands = _band_names(indices, sensor=sensor_name)
        blue_band = _GEE_BANDS[sensor_name]["blue"] if use_noise else None
        if use_noise:
            compute_list = list(keep_bands) + ([blue_band] if blue_band not in keep_bands else [])
            per_date_bands = list(compute_list) + [_CLEAR_BAND]
            if indices:
                col = col.map(
                    lambda img: _compute_indices(img, compute_list, sensor=sensor_name).addBands(
                        img.select([_CLEAR_BAND]), overwrite=True
                    )
                )
        elif indices:
            # Dense per-observation stack, not a medoid composite -- indices are
            # computed per image before flattening, same as any other band.
            col = col.map(lambda img: _compute_indices(img, indices, sensor=sensor_name))
        print("Extracting dense time series dates...")

        # Get dates in milliseconds from GEE
        dates_ms = col.aggregate_array('system:time_start').getInfo()

        if not dates_ms:
            print("No images found in the given date range.")
            return

        import pandas as pd
        from datetime import datetime, timezone

        dates_list = []
        ordinal_dates = []

        for ms in dates_ms:
            dt = datetime.fromtimestamp(ms / 1000.0, timezone.utc)
            dates_list.append(dt.strftime('%Y-%m-%d'))
            ordinal_dates.append(dt.toordinal())

        # Save to CSV
        csv_path = os.path.join(out_dir, dates_filename)
        csv_data = {
            'Date': dates_list,
            'Ordinal_Day': ordinal_dates
        }
        if sensor_name == "hls":
            csv_data['Sensor'] = col.aggregate_array('hls_sensor').getInfo()
        elif sensor_name == "sentinel1":
            csv_data['Orbit'] = [f"{orbit} {state}" for orbit, state in zip(
                col.aggregate_array('relative_orbit').getInfo(), col.aggregate_array('orbit_state').getInfo())]
        df = pd.DataFrame(csv_data)
        df.to_csv(csv_path, index=False)
        print(f"Saved dates to: {csv_path}")

        print("Flattening collection for dense stack download...")
        # Convert the ImageCollection to a single multi-band Image
        # The bands will be ordered chronologically, matching the dates array
        dense_image = col.toBands()

        filename = os.path.join(out_dir, f"{file_prefix}_dense_stack.tif")
        if use_noise:
            raw_filename = filename + ".unfiltered.tif"
            try:
                download_gee_image(dense_image, geom, raw_filename, method=method, scale=cfg["scale"])
                if os.path.exists(raw_filename):
                    n_removed, n_restored = _filter_dense_stack_noise(
                        raw_filename,
                        filename,
                        dates_list,
                        per_date_bands,
                        blue_band,
                        keep_bands,
                        _GEE_SCALE[sensor_name],
                        cfg["noise"],
                    )
                    print(
                        f"Applied FORCE noise filter (above={cfg['noise'][0]:g}, below={cfg['noise'][1]:g}): "
                        f"removed {n_removed}, restored {n_restored}."
                    )
            finally:
                if os.path.exists(raw_filename):
                    os.remove(raw_filename)
        else:
            download_gee_image(dense_image, geom, filename, method=method, scale=cfg["scale"])
    else:
        # Spectral temporal metrics: indices on every observation, then statistics
        # over the year, reduced server-side so only the metrics are downloaded.
        print(f"Computing spectral temporal metrics from {start_year} to {end_year}...")
        for year in range(start_year, end_year + 1):
            print(f"Processing year {year}...")
            if sensor_name == "sentinel1":
                yearly = _s1_year(col, year)
                if yearly is None:
                    continue
            else:
                yearly = col.filterDate(f"{year}-01-01", f"{year + 1}-01-01")
            img_stm = compute_stm(yearly, indices, metrics, sensor=sensor_name)
            filename = os.path.join(out_dir, f"{file_prefix}_stm_{year}.tif")
            download_gee_image(img_stm, geom, filename, method=method, scale=cfg["scale"])
        
    print("Process finished.")
