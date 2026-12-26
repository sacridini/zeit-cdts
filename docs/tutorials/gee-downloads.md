# Google Earth Engine

<p class="lead">Let Google's servers do the heavy preparation (cloud masking, mask buffering, compositing and, if asked, Landsat sensor harmonisation) and download ready-to-use Landsat 5/7/8/9, Sentinel-2 L2A (Cloud Score+/SCL), HLS v2.0 or Sentinel-1 radar time series as GeoTIFFs. This is the quickest way to get the annual stacks LandTrendr needs.</p>

<div class="glance" markdown>
<div><span class="k">Does</span><span class="v">Build Landsat 5/7/8/9, Sentinel-2 L2A (Cloud Score+/SCL), HLS v2.0 or Sentinel-1 composites, buffer masks, download</span></div>
<div><span class="k">Area</span><span class="v">WRS-2 path/row, Sentinel-2 tile, bbox, vector or raster file</span></div>
<div><span class="k">Output</span><span class="v">One GeoTIFF per composite, on a shared pixel grid</span></div>
<div><span class="k">Needs</span><span class="v">An Earth Engine account and a Google Cloud project</span></div>
</div>

## Authentication

Earth Engine requires the user to authenticate their machine with Google Cloud Project (GCP) credentials that have API access enabled. Every time you attempt a download, the `download_gee_timeseries` function handles this initialization. If your credentials expire or do not exist, a browser window will open prompting you to log in.

!!! note
    Make sure the Google account has access to Earth Engine, and pass your Google Cloud project with `project="your-project"`.

## Choosing the area (`roi`)

You never need to build Earth Engine objects yourself. The `roi` argument accepts local, offline inputs, and `zeit` converts them internally:

```python
roi = "217/076"                              # a Landsat WRS-2 path/row: the tile's footprint
roi = "23KPQ"                                # a Sentinel-2 (MGRS) tile id, computed offline ('T23KPQ' also works)
roi = [-43.6, -23.1, -43.1, -22.6]           # a bounding box [min_lon, min_lat, max_lon, max_lat]
roi = "data/study_area.shp"                  # a vector file: Shapefile, GeoPackage, GeoJSON, KML...
roi = "data/reference_image.tif"             # a raster file: its extent
roi = geopandas.read_file("area.gpkg")       # an in-memory GeoDataFrame (or a shapely geometry)
```

Files in any CRS are reprojected to lon/lat. For vector and raster inputs, the download covers their **bounding box**. To keep only the pixels inside a polygon, mask the result locally afterwards, for example with `rasterio.mask`.

**Sentinel-2 tiles** follow the MGRS grid: 109.8 km × 109.8 km squares in the tile's UTM zone, overlapping their neighbours by 9.8 km. `zeit` computes the footprint from the id alone, with no Earth Engine lookup. The calculation matches real Sentinel-2 scene footprints to within about 50 m. Tiles that straddle the 180° meridian can't be expressed as a lon/lat box and raise an error; pass a bbox for one side instead.

**Landsat WRS-2 path/rows** are looked up from a Landsat Collection 2 scene on that path/row, which takes one quick Earth Engine query.

!!! note "What about Sentinel-1?"
    Sentinel-1 has no fixed tiling grid equivalent to WRS-2 or MGRS. Its *relative orbit* (1–175) and pass direction (ascending/descending) identify a ground track, not an area. The GRD *slices* in Earth Engine are not cut at the same places from one acquisition to the next. ESA's stable *burst IDs* exist only for SLC products, which Earth Engine doesn't provide. For a Sentinel-1 area, use a Sentinel-2 tile id, a bounding box or a vector file, with [`sensor="sentinel1"`](#sentinel-1-sensorsentinel1).

## Downloading: `method="auto"` (default)

For most areas you don't need to choose a method. With the default `method='auto'`, `zeit` plans each image before downloading it and picks the fastest route that will work:

- **Direct tiled download** for images up to `max_direct_mb` (4 GB raw by default). `zeit` fixes a single pixel grid for the whole region, splits it into tiles sized in *bytes* rather than degrees, and fetches them concurrently with `ee.data.computePixels`. Each tile is written straight into its place in the output GeoTIFF, so tiles line up exactly with no seams and there is no mosaicking step. Tiles are split in space first; deep stacks such as a `'dense'` time series with hundreds of bands are also split by band, so they stay under Earth Engine's per-request limits (32 MB, 1024 bands).
- **Google Drive export** (see [Large areas](#large-areas-export-to-google-drive)) for images above that size, or when a tile hits an Earth Engine *interactive* compute limit (user memory limit, computation timeout), which retrying the same request cannot fix.

Concurrency adapts to your account. Earth Engine limits concurrent interactive requests per account (about 40 on a standard tier, only 2–3 for a project in noncommercial *Restricted Mode*). `zeit` starts with 4 concurrent requests, ramps up while requests succeed, and halves on every `HTTP 429`, so it settles just under whatever limit your account actually has.

```python
from zeit.gee import download_gee_timeseries

# Bounding box [min_lon, min_lat, max_lon, max_lat]
my_roi = [-47.95, -15.85, -47.85, -15.75]

download_gee_timeseries(
    roi=my_roi,
    start_date='2010-01-01',
    end_date='2020-12-31',
    out_dir='./gee_direct_data',
    method='auto',             # default: direct tiled download, Drive export when needed
    composite_type='annual',   # Generates LandTrendr-style Annual Medoid Composites
    project='my-gcp-project'   # Replace with your Google Cloud Project ID
)
```

To download a single `ee.Image` you built yourself, use `download_gee_image` directly. It accepts the same `method` and exposes the tuning knobs:

```python
from zeit.gee.downloader import download_gee_image

download_gee_image(
    image, roi, 'out.tif',
    scale=30,
    crs='EPSG:4326',           # or a projected CRS such as 'EPSG:32723'
    sub_tile_workers=16,       # upper bound on concurrent requests (adapts downward on 429)
    max_tile_mb=None,          # cap per tile request (default 32 MB); tiles are sized on the fly
)
```

Masked pixels are written with the GeoTIFF nodata value Earth Engine uses for the output type (`-inf` for float, the type minimum for signed integers, `0` for unsigned). You can force either route with `method='direct'` or `method='drive'`.

## Indices and spectral temporal metrics

Earth Engine computes whatever you ask on its own servers, so you can download indices instead of bands, and per-year statistics instead of every observation.

**Indices instead of bands.** Pass index names in `indices`: `NDVI`, `EVI`, `SAVI`, `kNDVI`, `NBR`, `NDMI`, `NDWI`, `MNDWI`, `TCB`, `TCG`, `TCW`, `TCD` and (Landsat only) `NDFI` (from Earth Engine's `unmix`), alone or mixed with SR bands. They are computed on surface reflectance (Collection 2 digital numbers scaled by 2.75e-05 and offset by −0.2 for Landsat; `1e-4` with offset `0.0` for Sentinel-2), on the medoid for `'annual'` and on every observation for `'dense'`. One index is one sixth of the six-band download.

**Spectral temporal metrics** (`composite_type='stm'`) summarize a whole year in a few bands per index: each index is computed on every clear observation, then reduced over the year on Earth Engine with one combined reducer. Choose the statistics with `metrics`: `median`, `mean`, `std`, `min`, `max`, `iqr` (p75 − p25), `count` (clear observations) or any percentile such as `p10`.

```python
from zeit.gee import download_gee_timeseries

download_gee_timeseries(
    roi="23KPQ",
    start_date="2015-01-01",
    end_date="2024-12-31",
    out_dir="./stm",
    composite_type="stm",
    indices=["NDVI", "NBR", "SR_B6"],           # indices and SR bands
    metrics=["median", "p10", "p90", "iqr"],
    project="my-gcp-project",
)
# -> ./stm/landsat_stm_2015.tif ... landsat_stm_2024.tif,
#    12 bands each: NDVI_median, NDVI_p10, NDVI_p90, NDVI_iqr, NBR_median, ...
```

Each year is the calendar year inside `start_date`–`end_date`. To summarize one season, run one call per year with that season's dates. The band names and order match `zeit.build_spectral_temporal_metrics` (the STAC version), so models trained on one source can be applied to the other. Both take what to summarize in `indices`. Earth Engine's percentile reducer is not guaranteed to interpolate exactly like NumPy, so percentiles can differ slightly from the STAC version.

To build metrics on a collection of your own, use `zeit.gee.compute_stm(collection, indices, metrics)`. It returns the `ee.Image` to pass to `download_gee_image`.

The `indices` argument was called `bands` up to zeit 0.25. `bands=` still works, with a deprecation warning.

!!! note "Indices from zeit 0.25 and earlier"
    zeit 0.25 and earlier computed indices on the raw Collection 2 digital numbers, which carry a large offset (reflectance 0 is DN 7273). That compressed normalized differences towards zero (an NDVI of 0.71 came out as 0.33) and made EVI meaningless. Download index composites made with those versions again.

## Sentinel-2 (`sensor="sentinel2"`)

Pass `sensor="sentinel2"` to `download_gee_timeseries` or `download_gee_timeseries_drive` to use the harmonized Sentinel-2 L2A collection (`COPERNICUS/S2_SR_HARMONIZED`). Earth Engine has already removed the Processing Baseline 04.00 `+1000` reflectance shift, so reflectance is simply scaled by `1e-4` across the entire archive. Selected bands are renamed to `blue`, `green`, `red`, `nir`, `swir1`, `swir2` (with `nir="B8A"` by default, matching FORCE and Crist's Tasseled Cap; pass `nir="B8"` for the 10 m broad NIR). `NDFI` is rejected for Sentinel-2 because the Souza et al. (2005) endmembers are Landsat-specific.

```python
from zeit.gee import download_gee_timeseries

download_gee_timeseries(
    roi="23KPQ",
    start_date="2020-01-01",
    end_date="2024-12-31",
    out_dir="./s2_stm",
    sensor="sentinel2",
    composite_type="stm",
    indices=["NDVI", "NBR", "TCW"],
    metrics=["median", "p10", "p90", "iqr"],
    cloud="cs_plus",          # default; "scl" or "both" also supported
    cs_band="cs_cdf",         # default; or "cs"
    cs_threshold=0.60,        # default (Pasquarella et al., 2023)
    nir="B8A",                # default; or "B8"
    scale=10,                 # default for Sentinel-2
    project="my-gcp-project",
)
# -> ./s2_stm/sentinel2_stm_2020.tif ... sentinel2_stm_2024.tif
```

- **Cloud masking (`cloud=`).**
  - `"cs_plus"` (default): links `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED` via `linkCollection` and keeps pixels with `cs_band >= cs_threshold` (default `cs_cdf >= 0.60`, Pasquarella et al. 2023). If you explicitly request `"snow"` or `"water"` in `mask=`, `zeit` automatically upgrades the effective mode to `"both"` and emits a warning because Cloud Score+ does not separate snow or water from clear sky.
  - `"scl"`: uses Sentinel-2 Scene Classification Layer (`SCL`) with Zeit's unified classes (`3..11` valid; `cloud`: 8, 9; `shadow`: 3; `cirrus`: 10; `snow`: 11; `water`: 6; `7` unclassified stays clear), matching the STAC builders.
  - `"both"`: keeps pixels clear under both Cloud Score+ and SCL.
  - `QA60` is **not** used because it is masked out in Earth Engine between `2022-01-25` and `2024-02-28` inclusive.
- **Which mask?** Measured on two areas of 2 × 2 km over 2023 (`benchmarks/vs_references/gee_sentinel2.py`):

    | Area | `cloud=` | Masked | Clear dates per pixel | NDVI `std` | Blue `p90` (× 10000) | Blue `std` (× 10000) |
    |:---|:---|---:|---:|---:|---:|---:|
    | Cerrado, Brazil | `"cs_plus"` | 28.5% | 52.2 | 0.109 | 707 | 171 |
    | | `"scl"` | 32.5% | 49.2 | 0.113 | 684 | 208 |
    | | `"both"` | 34.5% | 47.8 | 0.108 | 643 | 139 |
    | Eastern Germany | `"cs_plus"` | 68.2% | 46.1 | 0.130 | 869 | 398 |
    | | `"scl"` | 72.1% | 40.5 | 0.152 | 806 | 715 |
    | | `"both"` | 75.5% | 35.6 | 0.084 | 605 | 154 |

    `"cs_plus"` keeps more dates than `"scl"` with a less noisy blue band. `"both"` gives the lowest variation and costs 8% of the dates in the Cerrado and 23% in Germany. There is no reference mask here, so these numbers do not say which mask is right; part of the difference in Germany can be snow, which Cloud Score+ does not separate.
- **Overlapping granules & file naming.** Overlapping Sentinel-2 granules from the same UTC date and `SENSING_ORBIT_NUMBER` are mosaicked into a single image, before the cloud mask, in every `composite_type`, so each overpass is one observation with the mask of one granule. Without this, in overlap areas of the two sites, the mean NDVI `p10` changed by 0.003 (Cerrado) and 0.021 (Germany), and the medoid chose another observation in 71% and 80% of the pixels. Annual and STM outputs are named `sentinel2_medoid_<year>.tif` and `sentinel2_stm_<year>.tif` (Landsat keeps `landsat_*` and `ccdc_dates.csv`). Landsat scenes of neighbouring rows of one pass (same spacecraft, WRS path and solar day) and HLS tiles of one overpass (S30 and L30 each by itself) are joined in the same way; in your own code, `merge_granules=False` in `get_harmonized_collection` or `get_hls_collection` keeps them apart.
- **Resolution & size.** Default `scale=10` (m). At 10 m, large regions produce multi-gigabyte images per year and may automatically route to Google Drive under `method="auto"`. A warning is emitted when the estimated single-image uncompressed float32 size exceeds 1 GB.

## HLS (`sensor="hls"`)

Pass `sensor="hls"` to `download_gee_timeseries` or `download_gee_timeseries_drive` to merge NASA's Harmonized Landsat and Sentinel-2 v2.0 collections (`NASA/HLS/HLSL30/v002` and `NASA/HLS/HLSS30/v002`) into a single 30 m time series sorted chronologically. Earth Engine already applies the `0.0001` reflectance scale at ingestion, so the bands are stored directly as float surface reflectance (`scale=1.0, offset=0.0`) and are **not** multiplied by `1e-4`.

```python
from zeit.gee import download_gee_timeseries

download_gee_timeseries(
    roi="23KPQ",                # MGRS tile (WRS-2 path/row is rejected for HLS)
    start_date="2020-01-01",
    end_date="2024-12-31",
    out_dir="./hls_dense",
    sensor="hls",
    composite_type="dense",
    indices=["NDVI", "NBR", "NDFI"],
    scale=30,                   # default for HLS
    project="my-gcp-project",
)
# -> ./hls_dense/hls_dense_stack.tif, ./hls_dense/hls_dates.csv (Date,Ordinal_Day,Sensor)
```

- **Band mapping.** L30 maps `B2, B3, B4, B5, B6, B7` and S30 maps `B2, B3, B4, B8A, B11, B12` to `blue, green, red, nir, swir1, swir2`. Because HLS is harmonized to the Landsat OLI bandpass, `NDFI` is supported alongside all other indices.
- **Masking (`Fmask`).** Uses `Fmask` with Zeit's unified bits (`255` fill always removed; `cirrus`: bit 0, reserved in v2.0; `cloud`: bits 1 and 2 adjacent; `shadow`: bit 3; `snow`: bit 4; `water`: bit 5). `mask="none"` keeps every non-fill pixel.
- **Per-observation sensor tag & outputs.** Each image carries the `'hls_sensor'` property (`"L30"` or `"S30"`). Dense downloads write `hls_dense_stack.tif` and `hls_dates.csv` with columns `Date,Ordinal_Day,Sensor`. Annual and STM outputs are named `hls_medoid_<year>.tif` and `hls_stm_<year>.tif`.
- **Unsupported options.** `harmonize`, `cloud`, and `nir` are rejected before contacting Earth Engine.

## Sentinel-1 (`sensor="sentinel1"`)

Pass `sensor="sentinel1"` to read `COPERNICUS/S1_GRD_FLOAT`: the IW mode scenes with `VV` and `VH` at 10 m, **sigma0 in linear power** (not decibels). A value that is not positive is masked. The slices of one pass (same platform and datatake) are joined into one image.

```python
import zeit
from zeit.gee import download_gee_timeseries

download_gee_timeseries(
    roi=[-63.02, -10.13, -62.98, -10.09],      # Rondônia; or an MGRS tile, a vector or raster file
    start_date="2021-06-01",
    end_date="2021-07-31",
    out_dir="./s1_dense",
    sensor="sentinel1",
    composite_type="dense",
    relative_orbit="auto",                     # the orbit and pass with the most passes
    project="my-gcp-project",
)
# -> ./s1_dense/sentinel1_dense_stack.tif (VV and VH of each pass)
#    ./s1_dense/sentinel1_dates.csv (Date,Ordinal_Day,Orbit)

s1 = zeit.load_raster("./s1_dense/sentinel1_dense_stack.tif")   # (time, band, y, x), bands VV and VH
```

- **One orbit.** `relative_orbit=` takes a number (1 to 175) or `"auto"`, and `orbit_state=` takes `"ascending"` or `"descending"`. Without them every orbit is read, with a warning when there is more than one: the backscatter depends on the viewing geometry.
- **Composites.** `"annual"` is the **mean in linear power** of the year's passes, not a medoid (`sentinel1_mean_<year>.tif`); `download_gee_timeseries_drive` exports the same mean. `"stm"` takes the statistics in linear power. A year without any pass is skipped with a warning.
- **Indices.** `VHVV` (`VH / VV`) and `RVI` (`4 VH / (VV + VH)`), besides `VV` and `VH` (the default). For `"annual"` the index is computed from the mean, for `"dense"` and `"stm"` on every pass.
- **Unsupported options.** `mask`, `buffer`, `noise`, `cloud`, `harmonize` and `nir` raise a `ValueError`: radar has no cloud mask. `zeit.gee_tiles` does not take Sentinel-1 either.
- **No radiometric terrain flattening.** Earth Engine's GRD is calibrated and orthorectified, but it is sigma0 without radiometric terrain correction, unlike Planetary Computer's `sentinel-1-rtc` ([Sentinel-1 Time Series](sentinel1.md)): slopes that face the sensor look brighter. In relief, use the RTC.
- **The grid.** The default output grid is EPSG:4326, not that of the scenes, so the values are resampled by nearest neighbour.
- **Seams between slices.** Joining the slices of a pass can leave a line about one pixel wide without data where two of them meet: the images of Earth Engine have no values there.

## Buffers (`buffer=`) and FORCE noise screening (`noise=`)

Both options match the STAC builders (`zeit.build_time_series`, `zeit.build_annual_composites`, `zeit.build_spectral_temporal_metrics`):

- **`buffer=` (server-side, all sensors and composite types).** Pass a non-negative distance in metres (e.g. `buffer=90`) to dilate every masked class, or a dict per class (e.g. `buffer={"cloud": 90, "shadow": 60}`). Earth Engine dilates binary masks server-side using `focalMax(radius=..., kernelType="circle", units="pixels")`, with pixel radii computed from `scale` using FORCE's truncation formula (`int(np.float32(m) / np.float32(scale))`).
  - Landsat `QA_PIXEL`: `"cloud"` dilates only bit 3 (not bit 1, already USGS's dilated cloud).
  - HLS `Fmask`: `"cloud"` dilates only bit 1 (bit 2, adjacent, stays masked and sums with `buffer=`).
  - Sentinel-2: `"scl"` dilates each class individually; `"cs_plus"` dilates the non-clear Cloud Score+ mask by the largest sky radius (`cloud`/`shadow`/`cirrus`); `"both"` applies both. Passing a dict with `"snow"` or `"water"` on `cloud="cs_plus"` upgrades to `"both"` with a `UserWarning`.
  - When `buffer=None` (default) or `0`, no `focalMax` operations are emitted. `download_gee_timeseries_drive` and `zeit.gee_tiles` accept `buffer=` as well.
- **`noise=(above, below)` (local, `composite_type="dense"` only).** FORCE's iterative per-pixel noise filter (`zeit.screen_noise`) is not run on Earth Engine's server, so passing `noise=` to `composite_type="annual"` or `"stm"` raises a `ValueError`. On `composite_type="dense"`, `zeit` downloads unmasked spectral/index bands alongside a temporary `"zeit_clear"` band (plus the sensor's blue band if not already requested), runs `zeit.screen_noise` locally on blue reflectance × 10000 (`arithmetic="force"`), drops outliers while restoring coherent QA-masked observations (never nodata), removes the temporary file and bands, and writes the tags `ZEIT_NOISE`, `ZEIT_NOISE_REMOVED`, and `ZEIT_NOISE_RESTORED` to the output GeoTIFF.

## Large areas: export to Google Drive

For state-level or national-scale analyses, downloading data directly over the internet in real-time might fail due to API payload limits or simply take too long.

In these cases, pass `method='drive'`. The `zeit` package will set up everything and dispatch a Task directly to Google's servers. Google will silently process and save the final file in the cloud inside your **Google Drive**, under the `Zeit_Downloads` folder.

```python
from zeit.gee import download_gee_timeseries

# Example: Bounding box of a larger region
state_roi = [-53.11, -25.31, -44.15, -19.78]

download_gee_timeseries(
    roi=state_roi, 
    start_date='1985-01-01',
    end_date='2022-12-31', 
    out_dir='./data',  # Used only to name the files in Drive for this method
    method='drive',    # Initiates asynchronous export
    composite_type='annual',
    project='my-gcp-project'
)

# The terminal will display a message similar to:
# [landsat_medoid_1985] Task sent to Google Drive (Task ID: ABCD123456).
```

## Worked example: a full Landsat tile, 1985–2025, ready for LandTrendr

This is the complete path from "I have a WRS-2 path/row" to LandTrendr disturbance maps, all through `zeit`. It uses no Earth Engine objects in your code and needs no local satellite data.

LandTrendr works on **one spectral index per year**. NBR is the standard choice for forest loss. The pipeline has three steps: download the annual composites as NBR, read the yearly files as one cube, then run LandTrendr out-of-core and write the event maps.

```python
import zeit
from zeit.gee import download_gee_timeseries

# 1. Annual Landsat 5/7/8/9 medoid composites -> NBR, one file per year
download_gee_timeseries(
    roi="217/076",                   # WRS-2 path/row (Rio de Janeiro); or a bbox / .shp / .gpkg / .tif
    start_date="1985-01-01",
    end_date="2025-12-31",
    out_dir="./lt_rj/annual",
    composite_type="annual",
    indices=["NBR"],                 # index computed on the medoid, which is selected on all 6 SR bands
    project="my-gcp-project",
)
# -> ./lt_rj/annual/landsat_medoid_1985.tif ... landsat_medoid_2025.tif

# 2. The yearly files as one (time, y, x) cube: the years come from the file names,
#    masked pixels (-inf) become NaN, and chunks= keeps it lazy (the tile is ~10 GB)
nbr = zeit.load_raster("./lt_rj/annual", chunks="auto")

# 3. LandTrendr and the event maps, computed block by block while they are written
lt = zeit.landtrendr(nbr, direction="loss", max_segments=6)   # an NBR drop is a disturbance
loss = zeit.extract_events(lt)
zeit.save_raster(loss, "./lt_rj/results")                     # yod.tif, magnitude.tif, ...
```

!!! warning "Three details that matter for LandTrendr"
    1. **`-inf` → `NaN`.** Downloaded GeoTIFFs mark masked pixels (clouds, no scene that year) with the nodata value `-inf`. `load_raster` reads them as `NaN`, which LandTrendr treats as a missing year. If you read the files another way, convert them yourself.
    2. **`nodata`.** For float data like this NBR, `zeit.landtrendr`'s default (`nodata="auto"`) treats only NaN and the raster's NoData as missing, so pixels whose NBR is exactly 0 are kept. For integer stacks without a NoData value, `0` is treated as missing; pass `nodata=None` if 0 is a valid value there.
    3. **2012 has gaps.** Landsat 5 stopped in November 2011 and Landsat 8 started in April 2013, so 2012 relies on Landsat 7 SLC-off alone and has striping gaps. LandTrendr tolerates missing years (`min_observations_needed=6` by default), so this is expected, not an error.

**Resuming.** A download never leaves a partial file at its final path, so re-running the same call is safe. For fine-grained control, loop over the years yourself with `download_gee_image` and skip years whose file already exists. The composites come from `zeit.gee.composites.create_annual_medoid` on the collection from `zeit.gee.harmonization.get_harmonized_collection`: Landsat 5, 7, 8 and 9 Collection 2 surface reflectance, cloud-masked, with Landsat 5/7's bands renamed as Landsat 8/9's and no adjustment between the sensors (Collection 2 is used across them as it comes; up to 1.3, Landsat 8/9 were rescaled by a few percent with coefficients of no known source).

**Tile extent.** For `roi="217/076"`, `zeit` looks up the tile's footprint from a Landsat Collection 2 scene and downloads its bounding box, about 2.2° × 2.0° (~8,070 × 7,330 px at 30 m). Scenes from neighbouring paths/rows that overlap the box are also used, which fills the box corners and adds observations in the overlap zones.

## How long will a download take?

Time is dominated by Earth Engine's server-side compute, not by your connection or CPU. Two factors decide it: how many pixels you request, and **how many concurrent requests your account is allowed**.

| Account state | Concurrent interactive requests |
|:---|:---:|
| Standard tier (paid or noncommercial within quota) | about 40 |
| Noncommercial project in **Restricted Mode** (quota exceeded) | about 2 |

`zeit` discovers the limit on its own. It starts with 4 concurrent requests, ramps up to `sub_tile_workers` while requests succeed, and backs off on every `HTTP 429`. You'll see `EE throttled concurrency: finished at 2/16 concurrent requests` when the account is limited. When Earth Engine initializes, it prints a warning if your project is in Restricted Mode.

Times below are for annual medoid composites on WRS-2 217/076 (year 2020). The rows marked *measured* were timed on a Restricted Mode account; everything else is extrapolated from them. Years before 1999 have only Landsat 5 and compute faster, so treat totals as orders of magnitude:

| Area | Content | Restricted Mode (~2 concurrent) | Standard tier (estimated, 16 concurrent) |
|:---|:---|:---:|:---:|
| 0.5° × 0.5° (~3.5 M px) | 1 index (NBR) | ~27 s / year *(measured)* → **~20 min** for 41 years | ~3–5 min |
| 0.5° × 0.5° | 6 SR bands | ~77 s / year *(measured)* → **~50 min** | ~8–15 min |
| Sentinel-2 tile `23KPQ` (~15 M px) | 1 index (NBR) | ~2.5 min / year *(measured)* → **~1.5 h** | ~15–25 min |
| Full WRS-2 tile `217/076` (~59 M px) | 1 index (NBR) | ~13 min / year *(measured)* → **~6–9 h** | ~1–2 h |
| Full WRS-2 tile | 6 SR bands | ~35 min / year → **~1 day** | ~3–6 h |

The standard-tier column assumes Earth Engine throughput scales 4–8× from 2 to 16 concurrent requests. It was not measured.

!!! tip "Making large downloads faster"
    - **Download the index, not the bands.** A single NBR band is ~3× faster than 6 SR bands, and it is all LandTrendr needs.
    - **Standard-tier accounts can raise concurrency.** Call `download_gee_image` directly with `sub_tile_workers=32` (up to ~40). `download_gee_timeseries` uses the default of 16.
    - **Don't run several downloads in parallel.** They all share the account-wide concurrency limit and just throttle each other.
    - **For a full tile on a restricted account, consider the Drive export.** `download_gee_timeseries_drive` submits all years at once as batch tasks, which Earth Engine computes in parallel server-side. Turnaround then depends on the batch queue, from tens of minutes to hours.

Once downloaded, the local part is fast. LandTrendr on a full tile with 41 years runs in about 1.6 minutes on a 20-thread desktop (see [Performance & Scaling](../benchmarks/performance.md)).

## Output format

Each image arrives as **one GeoTIFF**. The tiles it is fetched in are written directly into their place in that file, so there is nothing to mosaic afterwards. `download_gee_timeseries` writes one such file per year. Stacking the years into a single multi-band file for LandTrendr is the one manual step (see the [worked example](#worked-example-a-full-landsat-tile-19852025-ready-for-landtrendr)).

Every file written by the direct download has:

- **The same pixel grid for every year.** The grid is fixed from the ROI and snapped to multiples of the resolution, so the annual files stack without resampling. The default CRS is EPSG:4326 with 30 m converted to degrees at the equator, as Earth Engine does. Pass `crs="EPSG:32723"` (for example) to `download_gee_image` for a metric grid.
- **Named bands** (`SR_B2` … `SR_B7`, or the index names) stored as band descriptions.
- **Nodata** equal to the value Earth Engine uses for masked pixels: `-inf` for float, the type minimum for signed integers, `0` for unsigned.
- A tiled, LZW-compressed GeoTIFF (BigTIFF when needed), written atomically: it appears at its final path only once every tile has arrived.

## What happens on the server

For `sensor="landsat"` with `composite_type='annual'` (the current `zeit` default for LandTrendr integration; Sentinel-2 and HLS follow the analogous steps described in the [Sentinel-2](#sentinel-2-sensorsentinel2) and [HLS](#hls-sensorhls) sections above, and Sentinel-1 takes a mean instead, as in [its section](#sentinel-1-sensorsentinel1)):

1. **Sensor Fusion:** The function fetches Landsat 5, 7, 8, and 9 collections (Surface Reflectance Collection 2).
2. **Harmonization (optional):** By default, Collection 2 surface reflectance is used across sensors as it comes. Earth Engine's FAQ recommends this, and LT-GEE 0.2.0 does the same. `harmonize="oli_to_etm"` takes Landsat 8 and 9 (OLI) to ETM+ with the lines of Roy et al. (2016) (see [References](#references)), as LT-GEE 0.1 did with Collection 1; `harmonize="etm_to_oli"` takes Landsat 5 and 7 to OLI instead. `fit` is `"rma"` (default) or `"ols"`. The adjustment is applied to each image in reflectance, before the composite.
3. **Cloud Masking:** The `QA_PIXEL` quality assurance band is used to filter out the fill, cloud, dilated cloud, shadow, cirrus and snow across all images, the same rule as the STAC builders (see [`build_time_series`](../api/data.md#build_time_series)); water is not masked. `mask=` chooses the classes instead: `mask=("cloud", "shadow", "snow")` is LT-GEE's default, and `mask="none"` masks only the fill. Before Zeit 3.13 the default was bits 3 and 4 only.
4. **Medoid Compositing:** Instead of a simple median, we apply the Medoid geometric strategy to find the actual real-world pixel that best represents the season (a standard approach in *eMapR/LandTrendr* workflows).
5. **Download planning:** The ROI's bounding box gets one pixel grid, and one request asks for the band names and data types. The image is then fetched as tiles with `ee.data.computePixels`, each sized on the fly as remaining work divided by the concurrency Earth Engine currently allows (between 4 and 32 MB). Tiles are split in space first, so a composite is never recomputed per band. Only deep stacks such as a `'dense'` series are also split by band, to respect the 1024-band request limit.
6. **Automatic fallback:** With `method='auto'`, images larger than `max_direct_mb` (4 GB raw) go to a Drive export. So does any image whose tiles hit an Earth Engine *interactive* compute limit (user memory limit, computation timeout), which retrying the same request cannot fix.

## References

- Pasquarella, V. J., Brown, C. F., Czerwinski, W., & Rucklidge, W. J. (2023). Comprehensive quality assessment of optical satellite imagery using weakly supervised video learning. **Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops**.
- Roy, D. P., Kovalskyy, V., Zhang, H. K., Vermote, E. F., Yan, L., Kumar, S. S., & Egorov, A. (2016). Characterization of Landsat-7 to Landsat-8 reflective wavelength and normalized difference vegetation index continuity. **Remote Sensing of Environment**, 185, 57–70. [https://doi.org/10.1016/j.rse.2015.12.024](https://doi.org/10.1016/j.rse.2015.12.024)
