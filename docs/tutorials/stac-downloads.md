# STAC Data Cubes

<p class="lead">Build an analysis-ready data cube straight from a cloud catalog. You give an area, dates and bands, and get back a lazy xarray cube: nothing is downloaded until you compute, and then only the pixels you need are read.</p>

<div class="glance" markdown>
<div><span class="k">Does</span><span class="v">Search a STAC catalog, mask clouds, and stack the images into a cube</span></div>
<div><span class="k">Sources</span><span class="v">Earth Search (AWS), Planetary Computer, Brazil Data Cube, any STAC API</span></div>
<div><span class="k">Output</span><span class="v">A Dask-backed <code>xarray.DataArray</code> shaped <code>(time, band, y, x)</code></span></div>
<div><span class="k">Next</span><span class="v">Composite, smooth, and feed any algorithm</span></div>
</div>

[STAC](https://stacspec.org) (SpatioTemporal Asset Catalog) is the standard way cloud providers publish satellite imagery. Zeit searches a catalog, keeps the images that match your query, and assembles them with `stackstac` into one aligned cube.

## 1. Query a catalog

Select the area with a bounding box, a vector file (`vector_path`), or tile IDs: MGRS for Sentinel-2, WRS-2 path/row for Landsat.

```python
import zeit

# Option A: Bounding Box
cube = zeit.build_time_series(
    source="earth_search",
    collection="sentinel-2-l2a",
    bbox=[-48.5, -22.5, -48.0, -22.0],
    start_date="2022-01-01",
    end_date="2022-12-31",
    bands=["red", "green", "blue", "nir"]
)

# Option B: MGRS Tiles (Sentinel-2)
cube_tiles_s2 = zeit.build_time_series(
    source="earth_search",
    collection="sentinel-2-l2a",
    tiles=["22JFQ", "22JGQ"], # Fetch specific Sentinel-2 MGRS tiles
    start_date="2022-01-01",
    end_date="2022-12-31",
    bands=["red", "green", "blue", "nir"]
)

# Option C: WRS-2 Path/Row Tiles (Landsat)
cube_tiles_l8 = zeit.build_time_series(
    source="earth_search",
    collection="landsat-c2-l2",
    tiles=["215065"], # 6-digit Path/Row string (Path 215, Row 065)
    start_date="2022-01-01",
    end_date="2022-12-31",
    bands=["red", "green", "blue", "nir"]
)
```

## 2. Mask clouds

Zeit can automatically identify the satellite platform (Sentinel-2, Landsat) and apply semantic cloud masking natively before returning the cube. Masking is on by default for these collections (`apply_cloud_mask=None`). 
Zeit downloads the respective Quality Assurance (QA) band (like `scl` for Sentinel) and masks clouds, shadows, cirrus and snow.

```python
cube_clean = zeit.build_time_series(
    source="earth_search",
    collection="sentinel-2-l2a",
    tiles=["22JFQ"],
    start_date="2022-01-01",
    end_date="2022-12-31",
    bands=["red", "green", "blue", "nir"],
    apply_cloud_mask=True # Optional: this is already the default for Sentinel-2
)
```

Water is not masked by default: Fmask and Sen2Cor call water some burned areas, reservoirs, floods, irrigated rice and moving rivers, and the water indices need it. `mask=` chooses the classes that are removed, from `"cloud"`, `"shadow"`, `"cirrus"`, `"snow"` and `"water"`; for example, `mask=("cloud", "shadow", "cirrus", "snow", "water")` also removes water. Opting out is explicit: `mask="none"` masks only the pixels without data, and `apply_cloud_mask=False` does not load the QA band. The QA bits of each class are listed in [`build_time_series`](../api/data.md#build_time_series). The same default holds in `build_annual_composites`, `build_spectral_temporal_metrics`, `stac_tiles`, `load_raster(qa=)`, `qa_mask` and the Earth Engine downloads.

### Buffer masked classes (`buffer=`)

To dilate cloud, shadow, cirrus or snow edges by a distance in metres, pass `buffer=` as a single number or a dict mapping class names to metres (each buffered class must be in `mask`). Distances convert to integer pixel radii using FORCE's midpoint-circle truncation formula (`int(np.float32(m) / np.float32(res))`), matching `zeit.buffer_mask`.

```python
cube_buf = zeit.build_time_series(
    source="planetary_computer",
    collection="landsat-c2-l2",
    bbox=[-48.5, -22.5, -48.0, -22.0],
    start_date="2022-01-01",
    end_date="2022-12-31",
    bands=["blue", "red", "nir08", "swir22"],
    buffer={"cloud": 90, "shadow": 60},   # or scalar buffer=90 for all classes in mask
    resolution=30,
    epsg=32722,
)
```

For Landsat `QA_PIXEL`, `"cloud"` dilates only bit 3 (not bit 1, which is already USGS's dilated cloud). For HLS `Fmask`, `"cloud"` dilates only bit 1 (bit 2, adjacent to cloud or shadow, stays masked and sums with `buffer=`). Halos are read across chunk boundaries in the composite and STM builders so results are identical regardless of `chunksize`.

### FORCE noise screening (`noise=`)

Pass `noise=(above, below)` to run FORCE's iterative per-pixel noise filter (`zeit.screen_noise`) after QA masking (and `buffer=`). It inspects the raw unmasked blue reflectance × 10000 (`arithmetic="force"`), restoring coherent observations that the QA band masked while dropping unmasked outliers. Nodata (`0` in `uint16`, `NaN` in float) is never restored.

```python
cube_clean = zeit.build_time_series(
    source="planetary_computer",
    collection="sentinel-2-l2a",
    tiles=["22JFQ"],
    start_date="2022-01-01",
    end_date="2022-12-31",
    bands=["red", "nir"],                 # blue asset is read automatically for screening if omitted
    noise=(3, 1),                         # (above, below) thresholds — FORCE's starting point
    resolution=20,
    epsg=32722,
)
```

`(3, 1)` are FORCE's starting-point thresholds, not separately validated for Sen2Cor or LaSRC. If no blue band is included in `bands`, the collection's blue asset is read over the network for screening and excluded from the returned cube.

## 3. Other sensors (MODIS and Sentinel-1)

`build_time_series` is not hardcoded to Sentinel-2/Landsat — it talks to any STAC API, so switching `source`/`collection`/`bands` is enough to pull other sensors from a catalog that hosts them. Microsoft Planetary Computer is the most complete public option for MODIS and Sentinel-1.

**Caveat:** the mask only knows how to decode Sentinel-2's `scl`, Landsat's `qa_pixel` and HLS's `Fmask` bands. For MODIS and Sentinel-1 the default leaves the cube as it is, without a warning (`apply_cloud_mask=True` there warns that nothing was masked); handle QA/no cloud-masking as shown below.

**MODIS (vegetation indices, 250m/16-day)**

```python
import zeit
from zeit.qc import qc_modis_summary

cube_modis = zeit.build_time_series(
    source="planetary_computer",
    collection="modis-13Q1-061",  # NDVI/EVI 250m, 16-day composites (modis-09A1-061 for 500m/8-day surface reflectance)
    bbox=[-52.10, -12.55, -51.95, -12.40],
    start_date="2010-01-01",
    end_date="2023-12-31",
    bands=["250m_16_days_NDVI", "250m_16_days_pixel_reliability"],
)  # no known QA band for MODIS: nothing is masked here, the weights below do it

ndvi = cube_modis.sel(band="250m_16_days_NDVI")  # -0.2 to 1: the scale factor is already applied
qa = cube_modis.sel(band="250m_16_days_pixel_reliability")

# 0=good, 1=marginal, 2=snow/ice, 3=cloudy -> [1.0, 0.5, 0.2, 0.2]
weights = qc_modis_summary(qa)
```

MODIS items have no cloud cover property, so `cloud_cover_max` does not apply to them.

For 500m 8-day surface reflectance (`modis-09A1-061`), decode the `sur_refl_state_500m` QA band with `zeit.qc.qc_modis_state` instead.

**Sentinel-1 SAR (radar, no clouds)**

```python
cube_s1 = zeit.build_time_series(
    source="planetary_computer",
    collection="sentinel-1-rtc",  # radiometrically terrain-corrected, analysis-ready (prefer this over the raw "sentinel-1-grd" unless you plan to do RTC yourself)
    bbox=[-52.10, -12.55, -51.95, -12.40],
    start_date="2020-01-01",
    end_date="2023-12-31",
    bands=["vv", "vh"],
    resolution=10,
    epsg=32722,              # metres: the scenes' own UTM zone
    relative_orbit="auto",   # one orbit and pass direction, the one with the most passes
)
cube_s1.attrs["orbit"]       # e.g. "83 descending"
cube_s1_db = zeit.to_db(cube_s1)   # decibels, for display
```

Radar backscatter is dense (Sentinel-1 revisits every 6-12 days regardless of cloud cover), which makes it a strong complement to optical CCDC/LandTrendr/Mann-Kendall runs in persistently cloudy regions.

Planetary Computer's `sentinel-1-rtc` is terrain-corrected gamma0 in **linear power**: filter, average and compare in linear power, and convert with [`zeit.to_db`](../api/change-detection.md#to_db) where decibels are wanted. Keep one relative orbit and pass in a series (`relative_orbit=`, `orbit_state=`), since the viewing geometry changes the backscatter. The slices of a pass become one date. The full workflow, from the download to the change map and monthly composites, is in [Sentinel-1 Time Series](sentinel1.md).

Earth Search has Sentinel-1 only as `sentinel-1-grd`, the raw GRD (digital numbers, not calibrated and not terrain corrected), and no MODIS; `brazil_data_cube` is not a source for either here. So `planetary_computer` is the practical default for both. `source` also accepts any custom STAC API URL (e.g. a national or provider-specific SAR catalog) if you need one outside the three built-in aliases.

**Landsat and Sentinel-2 in one series**

HLS (Harmonized Landsat Sentinel-2) has both sensors processed alike, on one 30 m grid, with Sentinel-2 adjusted to Landsat 8's bands. Planetary Computer serves its two products; asking for both, with the bands named by role, gives one series sorted by time, each band read from its own product's asset (the NIR is L30's `B05` and S30's `B8A`) and the `Fmask` band masking clouds, shadows, cirrus and snow:

```python
hls = zeit.build_time_series(
    source="planetary_computer",
    collection=["hls2-l30", "hls2-s30"],
    bbox=[-52.10, -12.55, -51.95, -12.40],
    start_date="2019-01-01",
    end_date="2024-12-31",
    bands=["blue", "green", "red", "nir", "swir1", "swir2"],
    apply_cloud_mask=True,
    resolution=30,
    epsg=32722,
)   # (time, band, y, x): the six bands, and Fmask
```

For dates or bands HLS does not have (before 2013, Sentinel-2's 10 m bands), [`zeit.bandpass_adjust`](../api/preprocessing.md#bandpass_adjust) applies HLS's bandpass step to Sentinel-2 L2A and joins it with Landsat Collection 2. It removes only part of the step between the sensors; the [reference](../api/preprocessing.md#landsat-and-sentinel-2-in-one-series) compares the two on a stable site.

## 4. Composite to a regular time step

Raw STAC data usually comes in irregular time steps (e.g., passing every 5, 8, or 12 days). For advanced Machine Learning and TWDTW, you must regularize the cube to fixed temporal steps.

You can use `zeit.regularize_time_series` to composite these observations into regular windows (e.g., 16-day composites) using multi-dimensional `medoid` or `median` strategies. Because it uses `xarray`, this computation remains fully lazy!

```python
from zeit import regularize_time_series

# Create a 16-day Medoid composite
cube_16d = regularize_time_series(cube_clean, freq="16D", method="medoid")

# The output has regular 16-day steps on the 'time' dimension
print(cube_16d.time)
```

### Annual composites for LandTrendr

LandTrendr needs one cloud-free value per pixel per year. `zeit.build_annual_composites` builds that stack directly: one masked median (or medoid) of a seasonal window per year, as reflectance, with the years without scenes left as NaN so the time axis has no gaps.

```python
comp = zeit.build_annual_composites(
    source="planetary_computer",
    collection="landsat-c2-l2",
    bbox=[9.63, 50.92, 12.06, 52.43],   # one 150 km tile
    start_year=1985,
    end_year=2024,
    season=("06-01", "09-30"),
    bands=["nir08", "swir22"],          # only what NBR needs
    epsg=3035,
)
nbr = (comp.sel(band="nir08") - comp.sel(band="swir22")) / (comp.sel(band="nir08") + comp.sel(band="swir22"))
zeit.save_raster(nbr, "nbr_1985_2024.tif")
```

!!! note "Matching LT-GEE"
    LT-GEE masks cloud, shadow and snow by default. Zeit masks the same classes and also cirrus,
    and water stays clear. In mountains, snow left in the composite reads as a disturbance or
    a recovery. Pass `mask=("cloud", "shadow", "snow")` to mask exactly what LT-GEE masks. The current LT-GEE (0.2.0, Collection 2) does not adjust reflectance
    between sensors, and neither does Zeit by default. To reproduce LT-GEE 0.1, which took
    Landsat 8 to ETM+ with Roy et al. (2016), add `harmonize="oli_to_etm"`. The adjustment is
    applied to each scene before the medoid is chosen.

It reads the scenes as raw integers and reduces each spatial chunk as soon as all of its scenes have arrived, so memory stays bounded however many scenes a year has (in our test, a lazy `cube.median("time")` over a 150 km tile with 100 scenes exhausted 68 GB of RAM). `buffer=` and `noise=` work here too: halos are read across chunks, `n_clear` reflects the post-buffer / post-noise mask, and `method="bap"` treats buffered sky classes as clouds for `cloud_distance`. See [STAC download throughput](../benchmarks/performance.md#stac-download-throughput-landsat-annual-composites) for timings.

!!! tip "Download speed"
    - **Read only what you need.** Download time grows with scenes × bands: each extra band adds about a third for an NBR stack (2 bands + QA).
    - **Pick the provider close to you.** The same Landsat Collection 2 files are on Planetary Computer (Azure West Europe, free) and on Earth Search (AWS us-west-2, requester-pays bucket: needs AWS credentials and the requester pays about US$ 0.09/GB leaving AWS). Latency matters as much as bandwidth for COG range reads.
    - **Run next to the data for many tiles.** From a VM in the provider's region, transfer is free and bandwidth is 10–100× a typical office link.
    - **Don't push the thread count.** The defaults (2048 px chunks, Dask's default threads) are already close to a 200 Mbit/s link's limit. Well beyond about 64 threads in one process, GDAL can deadlock inside its HTTP layer.

## 5. Compute spectral indices

STAC catalogs serve files, not computations, so the bands an index needs always travel over the network: NDVI needs `red` and `nir`. What `zeit` avoids is *storing* them. The cube is lazy, so the index is computed chunk by chunk as the bands arrive, and only the index is written to disk.

**The index is pre-calculated by the provider.** Some catalogs (such as Brazil Data Cube) serve an `ndvi` asset, or MODIS vegetation indices (`modis-13Q1-061` on Planetary Computer). Load it like any band:
```python
cube_ndvi = zeit.build_time_series(
    source="brazil_data_cube",
    collection="CBERS4A_WFI_L4_SR",
    tiles=["022024"],
    bands=["ndvi"],
)
```

**Compute it from reflectance.** `zeit.compute_indices` finds each band role by its usual asset names (`red` / `B04`, `nir08` / `nir` / `B08`...), so the same call works for Landsat and Sentinel-2 on every built-in catalog. Available: `NDVI`, `EVI`, `SAVI`, `kNDVI`, `NBR`, `NDMI`, `NDWI`, `MNDWI`, and `NDFI` (Landsat: it unmixes the six reflective bands).
```python
cube_raw = zeit.build_time_series(
    source="planetary_computer",
    collection="sentinel-2-l2a",
    tiles=["22JFQ"],
    bands=["B02", "B04", "B08", "B12"],   # only what the indices need
    apply_cloud_mask=True,
)
idx = zeit.compute_indices(cube_raw, ["NDVI", "EVI", "NBR"])   # (time, 3, y, x), still lazy
```

### Spectral temporal metrics

Spectral temporal metrics (STMs) summarize a season per pixel: the median, percentiles and spread of each index over every clear observation. They are a compact, gap-free input for land cover classification. `zeit.build_spectral_temporal_metrics` builds them per year without ever holding the observations: each spatial chunk is read once as raw integers, masked, turned into indices observation by observation, and reduced to the metrics.

```python
stm = zeit.build_spectral_temporal_metrics(
    source="planetary_computer",
    collection="landsat-c2-l2",
    bbox=[-47.95, -15.85, -47.90, -15.80],
    start_year=2015,
    end_year=2024,
    season=("05-01", "09-30"),                # dry season
    indices=["NDVI", "NBR", "swir1"],          # indices, band roles or asset names
    metrics=["median", "p10", "p90", "iqr", "count"],
    epsg=32723,
)
# (time=10, band=15, y, x): NDVI_median, NDVI_p10, ..., swir1_count
zeit.save_raster(stm.sel(year=2024), "stm_2024.tif")
```

The index is computed on every observation before the statistics, so `NDVI_median` is the median NDVI, not the NDVI of the median bands. Both `buffer=` and `noise=` are supported before index computation and reduction (with cross-chunk halos for `buffer=`, and automatic blue-band loading if omitted when `noise=` is set). Band names and order match the Earth Engine version (`download_gee_timeseries(composite_type="stm")`).

## 6. Smooth noisy series

Even after masking and compositing, some cloud-affected values remain. `zeit.smooth` smooths a cube along `time`, keeping its dates and georeferencing:

<figure markdown>
  ![A noisy NDVI series with cloud drops, smoothed with Savitzky-Golay and with a QA-weighted Whittaker smoother](../assets/figures/smoothing.png)
  <figcaption>Savitzky-Golay follows the cloud drops because it treats every point equally. The Whittaker smoother, given weights of 0 for the cloudy observations, ignores them and recovers the seasonal curve.</figcaption>
</figure>

```python
smooth_sg = zeit.smooth(ndvi, method="savgol", window=7, polyorder=2)

weights = clear.astype(float)             # 1 = clear, 0 = cloudy, or QA weights from zeit.qc
smooth_wh = zeit.smooth(ndvi, lmbda=10, weights=weights)
```

`lmbda` sets the smoothness of the Whittaker smoother: larger values give a stiffer curve. It takes unevenly spaced dates as they are, and observations that are NaN (masked clouds) weigh 0, so the curve fills them. For per-observation weights from a QA band, see `zeit.qc` (`qc_sentinel2_scl`, `qc_modis_summary`, `qc_modis_state`). `zeit.plot(ndvi, fit=smooth_wh)` draws the curve over any pixel you click.

## Local GeoTIFFs instead of a catalog

Already have the files on disk? `load_raster` builds the same kind of lazy cube from a folder, parsing dates and bands from the file names.

```python
import zeit

# Files like "SENTINEL_20220101_B02.tif": the regex captures (?P<date>...) and (?P<band>...)
cube_local = zeit.load_raster(
    "/path/to/my/tiffs",
    pattern=r"_(?P<date>\d{8})_(?P<band>B\d{2})\.tif$",
    date_format="%Y%m%d",
    recursive=True,
    chunks="auto",
)   # (time, band, y, x), lazy

# Scenes on different grids (two UTM zones, two orbits): put them on one as they are read
cube_local = zeit.load_raster("/path/to/my/tiffs", pattern=..., like="reference.tif", chunks="auto")
```

## Next steps

The cube is ready for any analysis. Common next steps:

- one value per year for [LandTrendr](landtrendr.md) or [Mann-Kendall](mann_kendall.md): [`build_annual_composites`](#annual-composites-for-landtrendr);
- regular 16-day composites for [BFAST](bfast_monitor.md), [phenology](phenology.md) and [TWDTW](twdtw.md);
- every clear image, multi-band, for [CCDC](ccdc.md).
