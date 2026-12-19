import ee
import math
import os
import warnings
import concurrent.futures
from typing import Optional, Sequence, Tuple, Union
from ..indices import DEFAULT_METRICS, INDICES, NORMALIZED_DIFFERENCES, canonical_index, parse_metrics
from .auth import initialize_gee
from .harmonization import (
    check_mask_harmonize,
    check_sensor_options,
    deduplicate_by_date_orbit,
    get_harmonized_collection,
    get_sensor_collection,
)
from .composites import create_annual_medoid
from .downloader import download_gee_image
from .roi import check_roi_for_sensor, resolve_roi, roi_bounds
from .drive_sync import submit_drive_export, wait_and_download_task

# Harmonized SR band holding each band role (see zeit.indices) per sensor.
_GEE_BANDS = {
    "landsat": dict(blue="SR_B2", green="SR_B3", red="SR_B4", nir="SR_B5", swir1="SR_B6", swir2="SR_B7"),
    "sentinel2": dict(blue="blue", green="green", red="red", nir="nir", swir1="swir1", swir2="swir2"),
    "hls": dict(blue="blue", green="green", red="red", nir="nir", swir1="swir1", swir2="swir2"),
}
_GEE_SCALE = {
    "landsat": (2.75e-05, -0.2),
    "sentinel2": (1e-4, 0.0),
    # Earth Engine already ingests NASA/HLS/HLSL30/v002 and HLSS30/v002 as float reflectance.
    "hls": (1.0, 0.0),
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
    Requested SR bands stay as they come. Image properties (system:time_start...) are kept.
    """
    sensor_norm = str(sensor).lower()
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
    sensor: ``"landsat"`` (default), ``"sentinel2"`` or ``"hls"``.

    Indices are computed on every image first, then each metric is taken over time with
    one combined reducer. Bands are named "<band>_<metric>" (e.g. "NDVI_p10"), ordered
    band by band, as in `zeit.cube.build_spectral_temporal_metrics`.
    """
    metrics = parse_metrics(metrics, extended=False)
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
        start_date, end_date (str): YYYY-MM-DD.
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
        col = get_harmonized_collection(geom, start_date, end_date, mask=cfg["mask"], harmonize=cfg["harmonize"], fit=cfg["fit"])
    else:
        col = get_sensor_collection(
            geom, start_date, end_date, sensor=sensor_name, mask=mask,
            harmonize=harmonize, fit=fit, cloud=cloud,
            cs_band=cfg["cs_band"], cs_threshold=cfg["cs_threshold"], nir=cfg["nir"],
        )

    start_year = int(start_date.split('-')[0])
    end_year = int(end_date.split('-')[0])
    years = list(range(start_year, end_year + 1))

    downloaded = []

    def _submit(year):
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
        submitted = [_submit(y) for y in years]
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
) -> None:
    """
    Downloads time series data from Google Earth Engine.
    
    Args:
        roi (str, tuple, list, or ee.Geometry): Region of interest: a Landsat
            WRS-2 tile id such as '217/076' (downloads that tile's footprint
            bounding box), a (min_lon, min_lat, max_lon, max_lat) bbox, or an
            ee.Geometry.
        start_date (str): Start date (YYYY-MM-DD).
        end_date (str): End date (YYYY-MM-DD).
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
    )
    check_roi_for_sensor(roi, cfg["sensor"])
    sensor_name = cfg["sensor"]
    if composite_type == 'stm':
        metrics = parse_metrics(metrics, extended=False)
    n_bands = len(_band_names(indices, sensor=sensor_name)) * (len(metrics) if composite_type == 'stm' else 1)
    _warn_large_10m(roi, cfg["scale"], n_bands, method)
    initialize_gee(project=project)

    geom = resolve_roi(roi) if sensor_name == "landsat" else resolve_roi(roi, sensor=sensor_name)

    os.makedirs(out_dir, exist_ok=True)

    print(f"Preparing {sensor_name} collection...")
    if sensor_name == "landsat":
        col = get_harmonized_collection(geom, start_date, end_date, mask=cfg["mask"], harmonize=cfg["harmonize"], fit=cfg["fit"])
    else:
        col = get_sensor_collection(
            geom, start_date, end_date, sensor=sensor_name, mask=mask,
            harmonize=harmonize, fit=fit, cloud=cloud,
            cs_band=cfg["cs_band"], cs_threshold=cfg["cs_threshold"], nir=cfg["nir"],
        )

    start_year = int(start_date.split('-')[0])
    end_year = int(end_date.split('-')[0])
    file_prefix = sensor_name
    dates_filename = "ccdc_dates.csv" if sensor_name == "landsat" else f"{sensor_name}_dates.csv"

    if composite_type == 'annual':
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
        # Collapse overlapping Sentinel-2 granules from the same UTC date and orbit
        # so each overpass produces one observation in the dense stack and dates CSV.
        if sensor_name == "sentinel2":
            col = deduplicate_by_date_orbit(col)
        # Dense per-observation stack, not a medoid composite -- indices are
        # computed per image before flattening, same as any other band.
        if indices:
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
        df = pd.DataFrame(csv_data)
        df.to_csv(csv_path, index=False)
        print(f"Saved dates to: {csv_path}")

        print("Flattening collection for dense stack download...")
        # Convert the ImageCollection to a single multi-band Image
        # The bands will be ordered chronologically, matching the dates array
        dense_image = col.toBands()

        filename = os.path.join(out_dir, f"{file_prefix}_dense_stack.tif")
        download_gee_image(dense_image, geom, filename, method=method, scale=cfg["scale"])
    else:
        # Spectral temporal metrics: indices on every observation, then statistics
        # over the year, reduced server-side so only the metrics are downloaded.
        print(f"Computing spectral temporal metrics from {start_year} to {end_year}...")
        for year in range(start_year, end_year + 1):
            print(f"Processing year {year}...")
            yearly = col.filterDate(f"{year}-01-01", f"{year + 1}-01-01")
            img_stm = compute_stm(yearly, indices, metrics, sensor=sensor_name)
            filename = os.path.join(out_dir, f"{file_prefix}_stm_{year}.tif")
            download_gee_image(img_stm, geom, filename, method=method, scale=cfg["scale"])
        
    print("Process finished.")
