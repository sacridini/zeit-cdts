# Data & I/O

<p class="lead">Build data cubes from cloud catalogs, Earth Engine or local files; read and write GeoTIFFs; composite to a regular time step; and turn QA bands into observation weights.</p>

## Building cubes

### `build_time_series` { .api }

<!-- sig: zeit.cube.build_time_series -->
```python
zeit.cube.build_time_series(
    source="earth_search", collection="sentinel-2-l2a", bbox=None,
    vector_path=None, tiles=None, start_date="2020-01-01",
    end_date="2020-12-31", cloud_cover_max=30, bands=None,
    apply_cloud_mask=None, resolution=None, epsg=4326,
    validate_items=False, access_token=None, chunksize=2048,
    dtype="float32", platforms=None, slc_off=False, align="native",
    mask=None, buffer=None, harmonize=None, fit="rma", noise=None,
    merge_granules=True, relative_orbit=None, orbit_state=None,
)
```

Builds a lazy, Dask-backed `xarray.DataArray` from a STAC catalog. It searches the catalog, keeps the items matching the area, dates and cloud-cover limit, and stacks them into an aligned cube shaped `(time, band, y, x)`. Nothing is downloaded until the cube is computed. Also exported as `zeit.build_time_series`. Tutorial: [STAC Data Cubes](../tutorials/stac-downloads.md).

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `source` | `str` | `"earth_search"` | Catalog alias (`"earth_search"`, `"planetary_computer"`, `"brazil_data_cube"`) or any STAC API URL. |
| `collection` | `str` or `list` | `"sentinel-2-l2a"` | Collection ID, e.g. `"sentinel-2-l2a"`, `"landsat-c2-l2"`, `"modis-13Q1-061"`. Available collections depend on `source`. HLS (`"hls2-l30"`, `"hls2-s30"` on Planetary Computer) is read as reflectance, and `["hls2-l30", "hls2-s30"]` builds both and joins them into one series sorted by time (see [Landsat and Sentinel-2 in one series](preprocessing.md#landsat-and-sentinel-2-in-one-series)). |
| `bbox` | `list` | `None` | `[min_lon, min_lat, max_lon, max_lat]` in EPSG:4326. |
| `vector_path` | `str` | `None` | Vector file (Shapefile, GeoJSON) whose bounds define the area. |
| `tiles` | `list[str]` | `None` | Sentinel-2 MGRS tiles (`"22JFQ"`) or Landsat WRS-2 path/rows (`"215065"`). Not for Sentinel-1, which has no tiling grid (an error). |
| `start_date`, `end_date` | `str` | `"2020-01-01"`, `"2020-12-31"` | Date range, `YYYY-MM-DD`, both days included. |
| `cloud_cover_max` | `int` | `30` | Maximum scene cloud cover, in percent (metadata filter). Not applied to Sentinel-1. A collection whose items have no `eo:cloud_cover` at all (MODIS) is searched again without it. |
| `bands` | `list[str]` | `None` | Assets to load, e.g. `["red", "nir"]`. For HLS, band roles (`coastal`, `blue`, `green`, `red`, `nir`, `swir1`, `swir2`) are read from each product's own asset (the NIR is L30's `B05` and S30's `B8A`) and keep the role's name; with both products, roles are required. |
| `apply_cloud_mask` | `bool` | `None` | Load the QA band (`scl` for Sentinel-2, `qa_pixel` for Landsat, `Fmask` for HLS) and mask what `mask` says. `None` (default): masks when the collection has a known QA band; collections without one (MODIS, Sentinel-1...) are left as they are, without a warning. `False` does not load the QA band at all. `False` together with `mask` is an error. |
| `resolution` | `float` | `None` | Output pixel size, in units of `epsg`. |
| `epsg` | `int` | `4326` | Output coordinate reference system. |
| `validate_items` | `bool` | `False` | Test each asset URL first and drop broken ones. |
| `access_token` | `str` | `None` | Token for catalogs that require one (e.g. Brazil Data Cube). |
| `chunksize` | `int` | `2048` | Spatial chunk size, in pixels. Large chunks mean fewer HTTP requests and fewer COG blocks read twice at chunk edges. |
| `dtype` | `str` | `"float32"` | Float types hold reflectance (scale and offset applied, NaN = nodata). Integer types (`"uint16"`) hold the raw digital numbers (0 = nodata) at half the memory, with per-scene `scale` and `offset` coordinates to recover reflectance; the masked digital numbers become 0, the integer cube's no data. |
| `platforms` | `list[str]` | `None` | Keep only the items of these platforms, e.g. `["landsat-8", "landsat-9"]` (the items' `platform` property: `landsat-5` to `landsat-9` on Planetary Computer and Earth Search; case and `_` / `-` do not matter). Applied to the items before anything is read. |
| `slc_off` | `bool` | `False` | Keep the Landsat 7 scenes acquired from 2003-05-31 on, after its scan line corrector failed (stripes of no data in every band). They are dropped by default. |
| `mask` | `list[str]` | `None` | What the QA band masks: names from `"cloud"`, `"shadow"`, `"cirrus"`, `"snow"`, `"water"` (a single name may be a string). `None` is the default, `("cloud", "shadow", "cirrus", "snow")`: water is not masked. `"none"` (or an empty list) masks only the pixels without data. Add water with `("cloud", "shadow", "cirrus", "snow", "water")`. Pixels without data are always masked. The QA bits of each class are listed below. `attrs["mask"]` lists the classes masked. |
| `buffer` | `float` or `dict` | `None` | Optional buffer distance in metres around the masked classes: a single non-negative number applied to every class in `mask`, or a dict mapping class names to metres (each buffered class must be in `mask`). Distances convert to integer pixel radii using FORCE's midpoint-circle truncation formula (`int(np.float32(m) / np.float32(res))`), the same as `zeit.buffer_mask`. For Landsat `QA_PIXEL`, `"cloud"` dilates only bit 3 (not bit 1, already USGS's dilated cloud). For HLS `Fmask`, `"cloud"` dilates only bit 1 (bit 2, adjacent to cloud or shadow, stays masked and sums with `buffer=`). `attrs["buffer"]` records the active buffers. |
| `harmonize` | `str` | `None` | `"oli_to_etm"` takes the Landsat 8 and 9 dates to ETM+'s radiometry, and `"etm_to_oli"` takes the Landsat 4, 5 and 7 dates to OLI's, with the lines of Roy et al. (2016, Table 2). The lines are applied per scene in reflectance, on `blue`, `green`, `red`, `nir08`, `swir16` and `swir22`. Each scene's sensor comes from the `platform` coordinate, else from the scene id. Only for the Landsat Collection 2 and a float `dtype`. `attrs["harmonized"]` says what was done, and `bandpass_adjust` refuses such a cube. |
| `fit` | `str` | `"rma"` | The fit of the `harmonize` lines: `"rma"` (reduced major axis, as LT-GEE 0.1 used) or `"ols"` (ordinary least squares). |
| `noise` | `tuple[float, float]` | `None` | Optional `(above, below)` thresholds for FORCE's noise filter (`zeit.screen_noise`), e.g. `(3, 1)`. Runs after QA masking (and `buffer=`) on raw unmasked blue reflectance × 10000 with `arithmetic="force"`, so coherent observations masked by QA can be restored while unmasked outliers are dropped. Nodata (`0` in uint16 / `NaN` in float) is never restored. If no blue band is in `bands`, the collection's blue asset is read over the network and dropped after screening. `(3, 1)` are FORCE's starting-point thresholds, not separately validated for Sen2Cor or LaSRC. `attrs["noise"]` records the thresholds. |
| `merge_granules` | `bool` | `True` | Sentinel-1, Sentinel-2, Landsat Collection 2 and HLS: count each overpass once. Catalogs keep several processings of a Sentinel-2 scene (the latest is read), MGRS tiles (Sentinel-2, HLS) and neighbouring WRS rows (Landsat) overlap, and a Sentinel-1 pass is cut into slices: the images of an overpass become one date, joined before the mask, and the `granules` coordinate lists their ids. Landsat and HLS L30 are grouped by platform, WRS path (not in HLS) and scenes at most 20 minutes apart; L30 and S30 are not joined to each other. `False` keeps every item as a date of its own. |
| `align` | `str` | `"native"` | `"native"` puts the grid on the pixel edges of the scenes' own grid when they are in the requested `epsg` at the requested `resolution` (Landsat on UTM: edges at 15 mod 30 m, so no pixel is resampled); `"resolution"` snaps the bounds to multiples of `resolution`, as before. Anything else (another CRS or resolution, no `bbox`) uses `"resolution"` too. |
| `relative_orbit` | `int` or `str` | `None` | Sentinel-1 only: a relative orbit (1 to 175), filtered by the catalog, or `"auto"`, the orbit and pass direction with the most passes among the items found. Without it, a warning counts each combination when there is more than one: the backscatter depends on the viewing geometry. `attrs["orbit"]` (e.g. `"83 descending"`) is set when the cube holds only one. |
| `orbit_state` | `str` | `None` | Sentinel-1 only: `"ascending"` or `"descending"`, filtered by the catalog. |

</div>

**Returns** a lazy `xarray.DataArray` `(time, band, y, x)`. `x` and `y` are the pixel centres. Until 3.15.0 they were the upper left corners, so rasters saved from these cubes were half a pixel up and to the left: do not mix them with new ones, or shift them by half a pixel.

**Sentinel-1.** Planetary Computer's `sentinel-1-rtc` is terrain-corrected gamma0 in linear power ([`to_db`](change-detection.md#to_db) converts it to dB). An integer `dtype`, which would truncate it, is an error, and the raw `sentinel-1-grd` (uncalibrated digital numbers, not terrain corrected) warns. `build_annual_composites` and `build_spectral_temporal_metrics` do not take Sentinel-1.

**One QA mask for every function.** By default the QA band masks cloud, shadow, cirrus and snow, and the pixels without data. Water is not masked: it hides burned areas that Fmask and Sen2Cor call water, reservoirs, floods, irrigated rice, rivers that move and the water indices. Opting out is always explicit: `mask="none"` masks only the pixels without data, and `apply_cloud_mask=False` does not load the QA band. The same classes and bits apply in [`qa_mask`](#qa_mask), [`load_raster`](#load_raster), the composites, the metrics, the tiled builders and the Earth Engine downloads. `mask=("cloud", "shadow", "snow")` is LT-GEE's default (it does not mask cirrus).

In mountains, snow and ice that enter a composite read as loss or gain in LandTrendr, which is why snow is in the default. A Landsat pixel is clear when none of the masked classes' bits is set and the clear bit (6) is set. A given `mask` removes only those classes, plus the pixels without data:

| Class | Landsat C2 `QA_PIXEL` | Sentinel-2 SCL | HLS Fmask | Fmask codes |
| :--- | :--- | :--- | :--- | :--- |
| always | bit 0 (fill) | 0, 1, 2 (no data, saturated, dark) | 255 (fill) | 255 and codes above 4 |
| `cloud` | bits 1 (dilated cloud) and 3, and the clear bit 6 must be set | 8, 9 | bits 1 and 2 (adjacent) | 4 |
| `shadow` | bit 4 | 3 | bit 3 | 2 |
| `cirrus` | bit 2 | 10 | bit 0 (reserved in HLS v2.0) | none |
| `snow` | bit 5 | 11 | bit 4 | 3 |
| `water` | bit 7 | 6 | bit 5 | 1 |

SCL 7 (unclassified) stays clear. The Fmask codes are 0 (clear land), 1 (water), 2 (shadow), 3 (snow), 4 (cloud).

**Harmonizing Landsat sensors** (`harmonize=`). Landsat Collection 2 is used across sensors as it comes by default, as Earth Engine's FAQ recommends; LT-GEE 0.2.0 (Collection 2) does the same. LT-GEE 0.1 (Collection 1) took OLI to ETM+ with the RMA lines of Roy et al. (2016). Its `harmonizationRoy` computed `(OLI - intercept) / slope` from the ETM+ → OLI line, and `harmonize="oli_to_etm"` with `fit="rma"` is the same computation. The RMA line is symmetric, so OLI → ETM+ → OLI is the identity. The two OLS directions each have their own published line. The adjustment comes before the reduction, so in `build_annual_composites` and `build_spectral_temporal_metrics` the scene the medoid picks, the median and the indices all see the adjusted values.

**Native grid.** On a UTM `epsg` at 30 m the scenes are not resampled: the bounds are widened to Landsat's lattice. Planetary Computer keeps the Southern Hemisphere's Landsat scenes in the *northern* zone with negative northings (Sorriso, Brazil: EPSG:32621, not 32721); asking for the southern twin (32721) also lands on the lattice in x and shifts y by the false northing of 10,000,000 m (the edges are then at 25 mod 30 m in y), a pure translation. With the default `epsg=4326` nothing is aligned.

Missing files (HTTP 404) and corrupted blocks become nodata, but each file that had one raises a `zeit.cube.ReadErrorWarning` naming it (the file name carries the scene and the band; `zeit.cube.READ_ERRORS` lists them). Access errors raise: Landsat on Earth Search lives in the requester-pays `s3://usgs-landsat` bucket and needs AWS credentials (the requester pays the transfer), while Planetary Computer serves the same Landsat files for free.

```python
import zeit

cube = zeit.build_time_series(
    source="earth_search",
    collection="sentinel-2-l2a",
    bbox=[-48.0, -16.0, -47.9, -15.9],
    start_date="2021-01-01",
    end_date="2021-12-31",
    bands=["red", "nir"],
    apply_cloud_mask=True,
    resolution=10,
    epsg=32722,
)
```

### `build_annual_composites` { .api }

<!-- sig: zeit.cube.build_annual_composites -->
```python
zeit.cube.build_annual_composites(
    source="planetary_computer", collection="landsat-c2-l2",
    bbox=None, vector_path=None, start_year=1985, end_year=2024,
    season=('06-01', '09-30'), bands=None, cloud_cover_max=30,
    method="median", apply_cloud_mask=True, resolution=30, epsg=4326,
    access_token=None, chunksize=2048, target_doy=None,
    doy_sigma=30.0, cloud_distance=(30.0, 1500.0), weights=None,
    bap_info=False, platforms=None, slc_off=None, align="native",
    clear_count=False, mask=None, buffer=None, harmonize=None,
    fit="rma", noise=None,
    merge_granules=True,
)
```

Builds one cloud-masked composite per year from a STAC catalog: the annual stack LandTrendr expects. Scenes are read as raw integers and reduced one spatial chunk at a time (QA mask, per-scene scale and offset, then median, medoid or best available pixel), so memory stays bounded by a few chunks however many scenes a year has, and every pixel is downloaded once. Also exported as `zeit.build_annual_composites`.

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `source` | `str` | `"planetary_computer"` | Catalog alias or STAC API URL, as in `build_time_series`. |
| `collection` | `str` | `"landsat-c2-l2"` | Collection ID. The QA band is picked from it (`qa_pixel` for Landsat, `scl` for Sentinel-2). |
| `bbox` | `list` | `None` | `[min_lon, min_lat, max_lon, max_lat]` in EPSG:4326. `bbox` or `vector_path` is required so every year shares one grid. |
| `vector_path` | `str` | `None` | Vector file whose bounds define the area. |
| `start_year`, `end_year` | `int` | `1985`, `2024` | Inclusive range of years. |
| `season` | `tuple` | `("06-01", "09-30")` | `("MM-DD", "MM-DD")` window inside each year. A window that wraps the new year (`("12-01", "02-28")`) is labelled with its first year. |
| `bands` | `list[str]` | `None` | Bands to composite, e.g. `["nir08", "swir22"]` for NBR. Required. |
| `cloud_cover_max` | `int` | `30` | Maximum scene cloud cover, in percent. |
| `method` | `str` | `"median"` | `"median"` (per band), `"medoid"` (the real observation closest to the multi-band median) or `"bap"` (the best available pixel: each pixel's clear observation of the highest score, every band from that date; below). |
| `apply_cloud_mask` | `bool` | `True` | Mask with the collection's QA band, by what `mask` says. `False` does not load the QA band. `False` together with `mask` is an error. |
| `mask` | `list[str]` | `None` | What the QA band masks, as in `build_time_series`: by default cloud, shadow, cirrus and snow (`"none"` masks only the pixels without data; `("cloud", "shadow", "snow")` is LT-GEE's default). With `"bap"`, a pixel masked as snow or water is not an observation and does not lower its neighbours' score; the cloud distance comes from the cloud classes in `mask`. Needs a collection with a known QA band. |
| `buffer` | `float` or `dict` | `None` | Optional buffer distance in metres around masked classes, as in `build_time_series`. Halos are read across chunk boundaries so buffers match regardless of chunking; `n_clear` reflects the buffered mask and `method="bap"` treats buffered sky classes as clouds for `cloud_distance`. `attrs["buffer"]` records the active buffers. |
| `harmonize`, `fit` | `str` | `None`, `"rma"` | Roy et al. (2016) between Landsat sensors, per scene and before the composite, as in `build_time_series`. |
| `noise` | `tuple[float, float]` | `None` | Optional `(above, below)` thresholds for FORCE's noise filter (`zeit.screen_noise`), e.g. `(3, 1)`, as in `build_time_series`. Runs after QA masking (and `buffer=`) on raw unmasked blue reflectance × 10000; coherent masked observations can be restored while unmasked outliers are dropped, and `n_clear` reflects the post-noise mask. If no blue band is in `bands`, the collection's blue asset is read over the network and excluded from the output. `(3, 1)` are FORCE's starting-point thresholds, not separately validated for Sen2Cor or LaSRC. `attrs["noise"]` records the thresholds. |
| `merge_granules` | `bool` | `True` | Sentinel-2, Landsat Collection 2 and HLS: count each overpass once, as in [`build_time_series`](#build_time_series). Catalogs keep several processings of the same Sentinel-2 scene (the latest is read), and MGRS tiles and neighbouring WRS rows overlap (the images of an overpass become one date). `False` keeps every item as a date of its own. |
| `target_doy` | `float` | `None` | `"bap"`: the day of the year the composite aims at (default: the middle of `season`). |
| `doy_sigma` | `float` | `30.0` | `"bap"`: days from the target at which the day's score falls to 0.61 (`exp(-0.5 (days / doy_sigma)²)`). |
| `cloud_distance` | `tuple` | `(30.0, 1500.0)` | `"bap"`: metres to the nearest cloud or shadow of the scene at which the cloud's score is 0 and 1 (linear between; a scene without clouds scores 1). |
| `weights` | `dict` | `None` | `"bap"`: the score's weights, `zeit.cube.BAP_WEIGHTS` by default: `doy` 0.3, `cloud` 0.5, `sensor` 0.1 (Landsat 7 after its scan line corrector failed scores 0.5, the others 1), `cover` 0.1 (1 − the scene's `eo:cloud_cover`). |
| `bap_info` | `bool` | `False` | `"bap"`: adds the bands `bap_doy` (the day of the year of each pixel's date), `bap_score` and `bap_clear` (its clear observations). |
| `resolution` | `float` | `30` | Output pixel size, in units of `epsg`. |
| `epsg` | `int` | `4326` | Output coordinate reference system. |
| `access_token` | `str` | `None` | Token for catalogs that require one. |
| `chunksize` | `int` | `2048` | Spatial chunk size, in pixels. Memory per chunk in flight is about `scenes × bands × chunksize² × 2` bytes. |
| `platforms` | `list[str]` | `None` | Keep only the scenes of these platforms, e.g. `["landsat-8", "landsat-9"]`, as in `build_time_series`. |
| `slc_off` | `bool` | `None` | Keep the Landsat 7 scenes acquired after its scan line corrector failed (2003-05-31), which have stripes of no data. `None`: dropped for `"median"` and `"medoid"`, kept for `"bap"`, whose sensor score already weighs them 0.5 so that they fill what the others do not. |
| `align` | `str` | `"native"` | `"native"` or `"resolution"`, as in `build_time_series`. The grid is on Landsat's own pixel edges only where `epsg` is the scenes' UTM zone (see the note there; the default `epsg=4326` is not) and `resolution` is 30; otherwise the old grid. |
| `clear_count` | `bool` | `False` | Add the `n_clear` coordinate (below). It comes from the same read as the composite and costs a few array operations; a consumer that computes the composite and `n_clear` in two separate calls reads the scenes twice, hence opt-in. |

</div>

**Returns** a lazy float32 `xarray.DataArray` `(time, band, y, x)` of reflectance, with `time` on January 1st of each year and a `year` coordinate. Years without scenes are NaN, so the time axis has no gaps.

`attrs["mask"]` lists the classes the QA band masked (`"cloud,shadow,cirrus,snow"` by default), and `attrs["harmonized"]` is present when `harmonize` was given. `attrs["scenes"]` is a JSON string, `{"2019": ["LC08_L2SP_...", ...], ...}`: the ids of the scenes read for each year (a string because netCDF attributes cannot hold a dict; `json.loads` it). With `clear_count=True` the coordinate `n_clear`, `(time, y, x)` of int16, holds each pixel's clear observations of the year: the QA band's clear, after `mask`, with a value in every composited band (0 in years without scenes). Both survive `to_netcdf`; `save_raster` writes the bands and leaves them out.

Changed in the Landsat composites: the Landsat mask also excludes cloud shadow (it kept only the clear bit), Landsat 7 scenes after 2003-05-31 are dropped by default (`"median"`, `"medoid"`), and where `epsg` is the scenes' UTM zone the grid is Landsat's own lattice (edges at 15 mod 30 m) instead of multiples of 30 m. Pass `slc_off=True` and `align="resolution"` for the old grid and scenes. The mask is the one of every function (see [`build_time_series`](#build_time_series)); `mask="none"` or `apply_cloud_mask=False` turn it off.

```python
import zeit

comp = zeit.build_annual_composites(
    source="planetary_computer",
    collection="landsat-c2-l2",
    bbox=[9.63, 50.92, 12.06, 52.43],
    start_year=1985,
    end_year=2024,
    bands=["nir08", "swir22"],
    epsg=3035,
)
nbr = zeit.compute_indices(comp, ["NBR"]).sel(band="NBR")
zeit.save_raster(nbr, "nbr_1985_2024.tif")   # one band per year, ready for LandTrendr
```

The best available pixel (`method="bap"`) scores each clear observation the way Griffiths et al. (2013) and White et al. (2014) do: a weighted sum of its day of the year near a target day, its distance to the nearest cloud or shadow (the exact Euclidean distance, in zeit's core), its sensor and its scene's cloud cover; each pixel takes the observation of the highest score (the earlier date of equal ones), so its bands come from one date, as the medoid's do, but chosen for its quality rather than for being typical. Each chunk is read with the margin of the cloud distance around it, so the composite does not depend on the chunks. On 60 dates of 1024 × 1024 pixels the score and the choice take 2.7 s on one thread and 0.85 s on four, against 5.9 s for the same score in numpy and scipy (the same date at every pixel; `benchmarks/vs_originals/bap.py`).

```python
comp = zeit.build_annual_composites(
    bbox=[-63.05, -9.95, -62.95, -9.85], start_year=2023, end_year=2023, season=("06-01", "09-30"),
    bands=["red", "nir08", "swir16"], method="bap", epsg=32720, resolution=30, cloud_cover_max=70,
    bap_info=True,
)
comp.sel(band="bap_doy")   # the date each pixel came from (day 211 nearly everywhere here: 2 of 33 scenes)
```

### `build_spectral_temporal_metrics` { .api }

<!-- sig: zeit.cube.build_spectral_temporal_metrics -->
```python
zeit.cube.build_spectral_temporal_metrics(
    source="planetary_computer", collection="landsat-c2-l2",
    bbox=None, vector_path=None, start_year=1985, end_year=2024,
    season=('01-01', '12-31'), indices=None,
    metrics=('median', 'p10', 'p25', 'p75', 'p90', 'std'),
    band_map=None, cloud_cover_max=30, apply_cloud_mask=True,
    resolution=30, epsg=4326, access_token=None, chunksize=1024,
    platforms=None, slc_off=False, align="native", mask=None,
    buffer=None, harmonize=None, fit="rma", noise=None,
    merge_granules=True,
)
```

Builds per-year spectral temporal metrics (STMs) from a STAC catalog: the median, percentiles, spread and so on of each index over every clear observation of a season. Each index is computed on every observation first, and the statistics are taken over time afterwards (the median NDVI, not the NDVI of the median bands). Scenes are read as raw integers and reduced one spatial chunk at a time, as in `build_annual_composites`, so the raw bands pass through memory once and only the metrics are kept. Also exported as `zeit.build_spectral_temporal_metrics`.

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `source` | `str` | `"planetary_computer"` | Catalog alias or STAC API URL, as in `build_time_series`. |
| `collection` | `str` | `"landsat-c2-l2"` | Collection ID. Picks the QA band and the default asset of each band role. |
| `bbox` | `list` | `None` | `[min_lon, min_lat, max_lon, max_lat]` in EPSG:4326. `bbox` or `vector_path` is required. |
| `vector_path` | `str` | `None` | Vector file whose bounds define the area. |
| `start_year`, `end_year` | `int` | `1985`, `2024` | Inclusive range of years. |
| `season` | `tuple` | `("01-01", "12-31")` | `("MM-DD", "MM-DD")` window inside each year; wraps the new year as in `build_annual_composites`. |
| `indices` | `list[str]` | `None` | What to summarize: indices (`NDVI`, `EVI`, `SAVI`, `kNDVI`, `NBR`, `NDMI`, `NDWI`, `MNDWI`, `NDFI`, `TCB`, `TCG`, `TCW`, `TCD`), band roles (`blue`, `green`, `red`, `nir`, `swir1`, `swir2`) or asset names. Required. |
| `metrics` | `list[str]` | `('median', 'p10', 'p25', 'p75', 'p90', 'std')` | `median`, `mean`, `std` (population), `min`, `max`, `iqr` (p75 − p25), `count` (clear observations) or any integer percentile such as `p5`. |
| `band_map` | `dict` | `None` | Asset of each band role, e.g. `{"nir": "B8A"}`. Known for Landsat Collection 2 and Sentinel-2 L2A on Planetary Computer and Earth Search; needed for other collections. |
| `cloud_cover_max` | `int` | `30` | Maximum scene cloud cover, in percent. |
| `apply_cloud_mask` | `bool` | `True` | Mask with the collection's QA band, by what `mask` says. `False` does not load the QA band. `False` together with `mask` is an error. |
| `mask` | `list[str]` | `None` | What the QA band masks, as in `build_time_series`: cloud, shadow, cirrus and snow by default; `"none"` masks only the pixels without data. |
| `buffer` | `float` or `dict` | `None` | Optional buffer distance in metres around masked classes, as in `build_time_series`. Halos are read across chunk boundaries so buffers match regardless of chunking. `attrs["buffer"]` records the active buffers. |
| `harmonize`, `fit` | `str` | `None`, `"rma"` | Roy et al. (2016) between Landsat sensors, per scene and before the indices, as in `build_time_series`. |
| `noise` | `tuple[float, float]` | `None` | Optional `(above, below)` thresholds for FORCE's noise filter (`zeit.screen_noise`), e.g. `(3, 1)`, as in `build_time_series`. Runs after QA masking (and `buffer=`) on raw unmasked blue reflectance × 10000 before computing indices and metrics. If no blue band is needed by `indices`, the collection's blue asset is read over the network and excluded from the output. `(3, 1)` are FORCE's starting-point thresholds, not separately validated for Sen2Cor or LaSRC. `attrs["noise"]` records the thresholds. |
| `merge_granules` | `bool` | `True` | Sentinel-2, Landsat Collection 2 and HLS: count each overpass once, as in [`build_time_series`](#build_time_series). Catalogs keep several processings of the same Sentinel-2 scene (the latest is read), and MGRS tiles and neighbouring WRS rows overlap (the images of an overpass become one date). `False` keeps every item as a date of its own. |
| `resolution` | `float` | `30` | Output pixel size, in units of `epsg`. |
| `epsg` | `int` | `4326` | Output coordinate reference system. |
| `access_token` | `str` | `None` | Token for catalogs that require one. |
| `chunksize` | `int` | `1024` | Spatial chunk size, in pixels. Memory per chunk in flight is about `scenes × chunksize² × (2 bytes per band loaded + 4 per band or index used)`. |
| `platforms`, `slc_off`, `align` | | `None`, `False`, `"native"` | As in `build_time_series`: the platforms kept, Landsat 7 after 2003-05-31 dropped unless `slc_off=True`, the grid on Landsat's own lattice where `epsg` is the scenes' zone. `attrs["scenes"]` lists each year's scenes, as in `build_annual_composites`. |

</div>

**Returns** a lazy float32 `xarray.DataArray` `(time, band, y, x)` with one band per index and metric, named `"<index>_<metric>"` (`"NDVI_p10"`), `time` on January 1st of each year and a `year` coordinate. Years without scenes are NaN.

```python
import zeit

stm = zeit.build_spectral_temporal_metrics(
    source="planetary_computer",
    collection="sentinel-2-l2a",
    bbox=[-47.95, -15.85, -47.90, -15.80],
    start_year=2021,
    end_year=2024,
    indices=["NDVI", "NBR"],
    metrics=["median", "p10", "p90", "iqr"],
    resolution=20,
    epsg=32723,
)
zeit.save_raster(stm.sel(year=2024), "stm_2024.tif")   # 8 bands: NDVI_median ... NBR_iqr
```

### `compute_indices` { .api }

<!-- sig: zeit.indices.compute_indices -->
```python
zeit.indices.compute_indices(cube, indices, band_map=None)
```

Computes spectral indices from a reflectance cube, or radar indices from a Sentinel-1 backscatter cube, lazily, so a cube from `build_time_series` or `build_annual_composites` can be saved as indices without ever writing its bands. Each band role is found by its usual asset names (`red`, `B04`, `SR_B4`...), so the same call works for Landsat and Sentinel-2 from any of the built-in catalogs. Also exported as `zeit.compute_indices`.

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `cube` | `xr.DataArray` | required | Float reflectance cube with a `band` dimension (radar indices: VV and VH backscatter in linear power). Raw integer cubes are rejected. |
| `indices` | `list[str]` | required | `NDVI`, `EVI`, `SAVI`, `kNDVI`, `NBR`, `NDMI`, `NDWI`, `MNDWI`, `NDFI` (any case; the NDFI unmixes the six Landsat bands, see [`unmix`](preprocessing.md#unmix)), or the Tasseled Cap `TCB` (brightness), `TCG` (greenness), `TCW` (wetness) and `TCD` (FORCE's disturbance, `TCB - TCG - TCW`), all with Crist's (1985) matrix in reflectance units, see [`tasseled_cap`](preprocessing.md#tasseled_cap) (for Sentinel-2 pass `band_map={"nir": "nir08"}`, FORCE's NIR). Radar (Sentinel-1): `VHVV`, the ratio `VH / VV`, and `RVI`, the dual-polarization radar vegetation index `4 VH / (VV + VH)`. |
| `band_map` | `dict` | `None` | Band to read a role from when the default doesn't fit, e.g. `{"nir": "B8A"}`. The radar roles `vv` and `vh` are found as `vv`, `VV`, `gamma0_vv`, `sigma0_vv`, `s1_vv` or `vv_linear` (same for `vh`). |

</div>

**Returns** a DataArray with the cube's dimensions whose `band` coordinate lists the indices. Divisions by zero become NaN. The radar indices need linear power: a cube with `attrs["units"] == "dB"`, or in memory with a negative median, is refused (see [`from_db`](change-detection.md#from_db)), and a power that is not positive is missing. From Earth Engine they need `sensor="sentinel1"` in [`download_gee_timeseries`](#download_gee_timeseries), and they are not available in `build_spectral_temporal_metrics`.

```python
cube = zeit.build_time_series(
    source="planetary_computer", collection="sentinel-2-l2a",
    bbox=[-47.95, -15.85, -47.90, -15.80],
    start_date="2024-01-01", end_date="2024-12-31",
    bands=["B02", "B04", "B08", "B12"], apply_cloud_mask=True,
    resolution=10, epsg=32723,
)
idx = zeit.compute_indices(cube, ["NDVI", "EVI", "NBR"])   # (time, 3, y, x), still lazy
```

### `nd` { .api }

<!-- sig: zeit.indices.nd -->
```python
zeit.indices.nd(a, b)
```

The normalized difference `(a - b) / (a + b)`, NaN where `a + b` is 0: the formula of NDVI (`nd(nir, red)`), NDWI, NBR and the other normalized differences of `compute_indices`. `nd` takes two numpy arrays, scalars or `DataArray` objects (lazy on Dask; integers are computed as floats, so unsigned values cannot wrap around). `normalized_difference` takes two bands of a cube with a `band` dimension, by name or by role (`"nir"`, `"red"`, `"swir1"`...), found by their usual asset names or `band_map` as in `compute_indices`, and returns the cube without `band`. Both are exported at the top level.

```python
ndvi = zeit.normalized_difference(cube, "nir", "red")          # (time, band, y, x) -> (time, y, x)
ndwi = zeit.nd(cube.sel(band="green"), cube.sel(band="nir"))
```

### `download_gee_timeseries` { .api }

<!-- sig: zeit.gee.download_gee_timeseries -->
```python
zeit.gee.download_gee_timeseries(
    roi, start_date, end_date, out_dir, method="auto",
    composite_type="annual", indices=None, project=None,
    metrics=('median', 'p10', 'p25', 'p75', 'p90', 'std'), bands=None,
    mask=None, harmonize=None, fit="rma", sensor="landsat",
    cloud=None, cs_band="cs_cdf", cs_threshold=0.6, nir=None,
    scale=None, buffer=None, noise=None, relative_orbit=None,
    orbit_state=None,
)
```

Builds harmonised Landsat 5/7/8/9, Sentinel-2 L2A (`COPERNICUS/S2_SR_HARMONIZED`) HLS v2.0 (`NASA/HLS/HLSL30/v002` + `NASA/HLS/HLSS30/v002`) or Sentinel-1 (`COPERNICUS/S1_GRD_FLOAT`) composites on Google Earth Engine and downloads one GeoTIFF per composite. By default (`method="auto"`) it uses a concurrent tiled direct download and falls back to a Google Drive export for very large images or ones that hit Earth Engine's interactive compute limits. Tutorial: [Google Earth Engine](../tutorials/gee-downloads.md).

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `roi` | `str`, `list`, file path, GeoDataFrame or `ee.Geometry` | required | A Landsat WRS-2 path/row (`"217/076"`, Landsat only), an MGRS tile (`"23KPQ"`, any other sensor), a bbox `[min_lon, min_lat, max_lon, max_lat]`, a vector or raster file, a GeoDataFrame / shapely geometry, or an `ee.Geometry`. Local inputs are read offline; their bounding box is downloaded. |
| `start_date`, `end_date` | `str` | required | Date range, `YYYY-MM-DD`, both days included. |
| `out_dir` | `str` | required | Output folder (for `"drive"`, used to name the exports). |
| `method` | `str` | `"auto"` | `"auto"` (direct, Drive when needed), or force `"direct"` / `"drive"`. |
| `composite_type` | `str` | `"annual"` | `"annual"` medoid composites (LandTrendr; for Sentinel-1 the mean in linear power, `sentinel1_mean_<year>.tif`), `"dense"` (every observation, CCDC; writes a `Sensor` column in `hls_dates.csv` for HLS) or `"stm"` (spectral temporal metrics per year). All three count each overpass once, joining before the mask what overlaps: Sentinel-2 granules of the same date and orbit, Landsat scenes of neighbouring rows of one pass (spacecraft, WRS path and solar day), HLS tiles of one datatake (S30) or pass (L30; not joined to S30), and Sentinel-1 slices. |
| `indices` | `list` | `None` | Indices (`"NDVI"`, `"EVI"`, `"SAVI"`, `"kNDVI"`, `"NBR"`, `"NDMI"`, `"NDWI"`, `"MNDWI"`, `"NDFI"` on Landsat and HLS, `"TCB"`, `"TCG"`, `"TCW"`, `"TCD"`) and SR bands (`"SR_B2"` … `"SR_B7"` on Landsat; `"blue"` … `"swir2"` on Sentinel-2 and HLS) to export, as in `build_spectral_temporal_metrics`. Indices are computed on surface reflectance (HLS bands are already scaled to float reflectance at Earth Engine ingestion). Default: the six reflective bands. Sentinel-1 takes `"VV"`, `"VH"`, `"VHVV"` and `"RVI"` only, on linear power (default `VV` and `VH`). |
| `project` | `str` | `None` | Google Cloud project used to initialise Earth Engine. Recommended. |
| `metrics` | `list` | `('median', 'p10', 'p25', 'p75', 'p90', 'std')` | With `composite_type="stm"`: `median`, `mean`, `std`, `min`, `max`, `iqr`, `count` or a percentile such as `"p10"`. |
| `bands` | `list` | `None` | Deprecated name of `indices` (warns). |
| `mask` | `list[str]` | `None` | The classes the QA band (`QA_PIXEL` on Landsat, `SCL` on Sentinel-2, `Fmask` on HLS) masks, with the bits/codes of [`build_time_series`](#build_time_series): `"cloud"`, `"shadow"`, `"cirrus"`, `"snow"`, `"water"`. `None` is the default, `("cloud", "shadow", "cirrus", "snow")` (before 3.13 only bits 3 and 4 on Landsat); water is not masked. `"none"` masks only fill / invalid SCL pixels (`< 3` or `> 11`). `("cloud", "shadow", "snow")` is LT-GEE's default. |
| `harmonize`, `fit` | `str` | `None`, `"rma"` | Landsat only. `"oli_to_etm"` (Landsat 8/9 to ETM+, LT-GEE 0.1's `harmonizationRoy` with `"rma"`) or `"etm_to_oli"` (Landsat 5/7 to OLI), with the lines of Roy et al. (2016) in reflectance, per image and before the composite. The line is applied to the image's digital numbers as an equivalent line in DN units. `None` leaves the sensors as they come, as LT-GEE 0.2.0 does. Checked before Earth Engine is contacted. |
| `sensor` | `str` | `"landsat"` | `"landsat"` (C2 L2, default), `"sentinel2"` (`COPERNICUS/S2_SR_HARMONIZED`), `"hls"` (`NASA/HLS/HLSL30/v002` + `NASA/HLS/HLSS30/v002`) or `"sentinel1"` (`COPERNICUS/S1_GRD_FLOAT`: IW, VV and VH, sigma0 in linear power without radiometric terrain flattening; the slices of a pass become one image). Sentinel-1 refuses `mask`, `buffer`, `noise`, `cloud`, `harmonize` and `nir`; see the [tutorial](../tutorials/gee-downloads.md#sentinel-1-sensorsentinel1). |
| `cloud` | `str` | `None` | Sentinel-2 only: `"cs_plus"` (default, Cloud Score+ `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED`), `"scl"` (Scene Classification Layer), or `"both"`. Explicit `"snow"` or `"water"` in `mask` upgrades `"cs_plus"` to `"both"` with a warning. `QA60` is not used. |
| `cs_band` | `str` | `"cs_cdf"` | Cloud Score+ band: `"cs_cdf"` (default) or `"cs"`. |
| `cs_threshold` | `float` | `0.6` | Minimum Cloud Score+ value in `[0.0, 1.0]` kept as clear (Pasquarella et al. 2023). |
| `nir` | `str` | `None` | Sentinel-2 only: `"B8A"` (default, narrow NIR for FORCE/Crist TC) or `"B8"` (10 m broad NIR). |
| `scale` | `float` | `None` | Output pixel size in metres (`30` for Landsat and HLS, `10` for Sentinel-2 and Sentinel-1 by default). |
| `buffer` | `float` or `dict` | `None` | Optional buffer distance in metres around masked classes, applied server-side with `focalMax` (circular pixel kernel). For Landsat `QA_PIXEL`, `"cloud"` dilates only bit 3 (not bit 1); for HLS `Fmask`, `"cloud"` dilates only bit 1 (not bit 2); for Sentinel-2 `cloud="cs_plus"`, the max sky buffer (`cloud`/`shadow`/`cirrus`) dilates non-clear pixels, and a dict containing `"snow"` or `"water"` upgrades `"cs_plus"` to `"both"` with a warning. `None` and `0` emit no `focalMax`. |
| `noise` | `tuple[float, float]` | `None` | Optional `(above, below)` thresholds for FORCE's noise filter (`zeit.screen_noise`), e.g. `(3, 1)`. Supported with `composite_type="dense"`: downloads unmasked bands with `"zeit_clear"` (and blue if not requested), runs the iterative filter locally on blue reflectance × 10000 (`arithmetic="force"`), drops rejected observations, restores coherent masked observations (never nodata), and removes temporary bands. Rejected with a `ValueError` for `"annual"` and `"stm"`. |
| `relative_orbit` | `int` or `str` | `None` | Sentinel-1 only: a relative orbit number (1 to 175) or `"auto"`, the orbit and pass with the most passes. `None` keeps every orbit, with a warning when there is more than one. |
| `orbit_state` | `str` | `None` | Sentinel-1 only: `"ascending"` or `"descending"`. |

</div>

```python
from zeit.gee import download_gee_timeseries

download_gee_timeseries(
    roi="217/076",                      # WRS-2 path/row; or a bbox, .shp, .gpkg, .tif ...
    start_date="1985-01-01", end_date="2025-12-31",
    out_dir="./gee_data", composite_type="annual",
    indices=["NBR"], project="my-gcp-project",
)

# Spectral temporal metrics, reduced on Earth Engine: landsat_stm_2015.tif ... (8 bands each)
download_gee_timeseries(
    roi="217/076", start_date="2015-01-01", end_date="2024-12-31",
    out_dir="./gee_stm", composite_type="stm",
    indices=["NDVI", "NBR"], metrics=["median", "p10", "p90", "iqr"],
    project="my-gcp-project",
)
```

Masked pixels are written as `-inf` (float outputs), the files' NoData value: `load_raster` reads them as `NaN`, which LandTrendr treats as a missing year. See the [worked example](../tutorials/gee-downloads.md#worked-example-a-full-landsat-tile-19852025-ready-for-landtrendr).

### `download_gee_timeseries_drive` { .api }

<!-- sig: zeit.gee.download_gee_timeseries_drive -->
```python
zeit.gee.download_gee_timeseries_drive(
    roi, start_date, end_date, out_dir, tile_label, indices=None,
    project=None, drive_folder="zeit_exports",
    max_concurrent_tasks=10, delete_after=True, poll_interval=15,
    bands=None, mask=None, harmonize=None, fit="rma",
    sensor="landsat", cloud=None, cs_band="cs_cdf",
    cs_threshold=0.6, nir=None, scale=None, buffer=None,
    relative_orbit=None, orbit_state=None,
)
```

Exports annual medoid composites (Landsat 5/7/8/9, Sentinel-2 L2A with Cloud Score+/SCL, or HLS v2.0; for Sentinel-1 the annual mean in linear power) to Google Drive as batch tasks, polls until they finish, and downloads the resulting GeoTIFFs to `out_dir`. Useful for full tiles on accounts with tight interactive request limits. Exported in `zeit.gee.__all__`.

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `roi` | `str`, `tuple`, `list` or `ee.Geometry` | required | WRS-2 path/row (Landsat only), MGRS tile (any other sensor), bbox, file path, or `ee.Geometry`, as in [`download_gee_timeseries`](#download_gee_timeseries). |
| `start_date`, `end_date` | `str` | required | Date range, `YYYY-MM-DD`, both days included. |
| `out_dir` | `str` | required | Local folder where finished GeoTIFFs are saved. |
| `tile_label` | `str` | required | Short label used to name the exported files in Drive and `out_dir`. |
| `indices` | `list` | `None` | Indices and SR bands to export, as in [`download_gee_timeseries`](#download_gee_timeseries). Default: the six reflective bands. |
| `project` | `str` | `None` | Google Cloud project used to initialise Earth Engine. |
| `drive_folder` | `str` | `"zeit_exports"` | Folder name in Google Drive for temporary exports. |
| `max_concurrent_tasks` | `int` | `10` | Maximum number of Earth Engine batch export tasks active at once. |
| `delete_after` | `bool` | `True` | Delete each file from Google Drive after downloading it locally. |
| `poll_interval` | `int` | `15` | Seconds between task status checks. |
| `bands` | `list` | `None` | Deprecated name of `indices` (warns). |
| `mask`, `buffer` | | `None`, `None` | As in [`download_gee_timeseries`](#download_gee_timeseries). |
| `harmonize`, `fit` | `str` | `None`, `"rma"` | Landsat only, as in [`download_gee_timeseries`](#download_gee_timeseries). |
| `sensor` | `str` | `"landsat"` | `"landsat"`, `"sentinel2"`, `"hls"` or `"sentinel1"`, as in [`download_gee_timeseries`](#download_gee_timeseries). |
| `cloud`, `cs_band`, `cs_threshold`, `nir` | | `None`, `"cs_cdf"`, `0.6`, `None` | Sentinel-2 only, as in [`download_gee_timeseries`](#download_gee_timeseries). |
| `scale` | `float` | `None` | Output pixel size in metres (`30` for Landsat and HLS, `10` for Sentinel-2 and Sentinel-1 by default). |
| `relative_orbit`, `orbit_state` | | `None`, `None` | Sentinel-1 only, as in [`download_gee_timeseries`](#download_gee_timeseries). |

</div>

**Returns** a list of paths to the downloaded GeoTIFFs.

### `compute_stm` { .api }

<!-- sig: zeit.gee.compute_stm -->
```python
zeit.gee.compute_stm(
    col, indices=None,
    metrics=('median', 'p10', 'p25', 'p75', 'p90', 'std'),
    sensor="landsat",
)
```

Computes spectral temporal metrics (STMs) on an Earth Engine `ee.ImageCollection` in one combined reducer pass, matching the band names and order of [`build_spectral_temporal_metrics`](#build_spectral_temporal_metrics). Each index is computed on every image before reducing across time. Exported in `zeit.gee.__all__`.

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `col` | `ee.ImageCollection` | required | Cloud-masked Earth Engine collection (e.g. from `get_harmonized_collection`, `get_sentinel2_collection`, `get_hls_collection`, or `get_sentinel1_collection`). |
| `indices` | `list` | `None` | Indices (`"NDVI"`, `"NBR"`, `"TCB"`, `"TCG"`, `"TCW"`, `"TCD"`, `"NDFI"` on Landsat/HLS, etc.) and SR bands to summarize. Default: the six reflective bands (Sentinel-1: `VV` and `VH`, with `VHVV` and `RVI` as its indices). |
| `metrics` | `Sequence[str]` | `('median', 'p10', 'p25', 'p75', 'p90', 'std')` | `median`, `mean`, `std`, `min`, `max`, `iqr`, `count` or any percentile such as `"p10"`. |
| `sensor` | `str` | `"landsat"` | `"landsat"`, `"sentinel2"`, `"hls"` or `"sentinel1"`: controls band scaling and which indices are allowed. |

</div>

**Returns** an `ee.Image` with one band per `(index, metric)` named `"<index>_<metric>"`, ready for [`download_gee_image`](#download_gee_image).

`get_harmonized_collection` (Landsat 5, 7, 8 and 9) and `get_hls_collection` take `merge_granules=True`: one image per overpass, as above. `False` keeps every scene or tile as an image of its own; the download functions have no such option.

### `download_gee_image` { .api }

<!-- sig: zeit.gee.downloader.download_gee_image -->
```python
zeit.gee.downloader.download_gee_image(
    image, roi, out_filename, method="auto", scale=30, tile_size=None,
    sub_tile_workers=16, crs="EPSG:4326", max_tile_mb=None,
    max_direct_mb=4096, max_retries=5, base_backoff=5.0,
)
```

Downloads one `ee.Image` to a local GeoTIFF by the fastest route that works. This is what `download_gee_timeseries` calls for each composite; use it directly for images you build yourself or to tune the download. The direct route fixes one pixel grid for the whole ROI and fetches it as tiles with concurrent `ee.data.computePixels` calls, writing each tile into its window of the output file (no temporary tiles, no mosaicking). Concurrency adapts to `HTTP 429` responses.

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `image` | `ee.Image` | required | The image to download. |
| `roi` | `ee.Geometry` | required | Region whose bounding box is downloaded. Build it with `resolve_roi`. |
| `out_filename` | `str` | required | Output GeoTIFF. Never left partially written. |
| `method` | `str` | `"auto"` | `"auto"`, `"direct"` or `"drive"`. |
| `scale` | `float` | `30` | Pixel size in metres (converted to degrees at the equator for a geographic CRS, as Earth Engine does). |
| `tile_size` | `float` | `None` | Deprecated and ignored. |
| `sub_tile_workers` | `int` | `16` | Upper bound on concurrent requests. Starts at 4 and adapts to the account's limit (about 40 on a standard tier, about 2 in Restricted Mode). |
| `crs` | `str` | `"EPSG:4326"` | Output CRS, e.g. `"EPSG:32723"`. |
| `max_tile_mb` | `float` | `None` | Cap on one tile request, in MB (at most 32, the default). |
| `max_direct_mb` | `float` | `4096` | With `"auto"`, larger images (raw size) go to a Drive export. |
| `max_retries`, `base_backoff` | | `5`, `5.0` | Retry policy for network or server errors. Throttled requests get short jittered retries instead. |

</div>

**Returns** the output path, or `None` if the download failed (nothing is written in that case).

```python
from zeit.gee.auth import initialize_gee
from zeit.gee.roi import resolve_roi
from zeit.gee.harmonization import get_harmonized_collection
from zeit.gee.composites import create_annual_medoid
from zeit.gee.downloader import download_gee_image

initialize_gee(project="my-gcp-project")
roi = resolve_roi("data/study_area.gpkg")       # or "217/076", "23KPQ", a bbox ...
col = get_harmonized_collection(roi, "1985-01-01", "2025-12-31")

for year in range(1985, 2026):
    img = create_annual_medoid(col, year)
    img = img.normalizedDifference(["SR_B5", "SR_B7"]).rename("NBR").toFloat()
    download_gee_image(img, roi, f"nbr_{year}.tif", crs="EPSG:32723", sub_tile_workers=32)
```

`initialize_gee(project=None, *, key_file=None)` uses the credentials `earthengine authenticate` saved, and asks to authenticate when there are none, in a terminal or a notebook. In a batch job, with no one to answer, it raises a `RuntimeError` that says what to do instead of waiting: authenticate once on the login node (the credentials go to `~/.config/earthengine`, which compute nodes usually see), or use a service account, whose JSON key `key_file` or the variable `GOOGLE_APPLICATION_CREDENTIALS` names (its project is the default `project`). Without internet access it says so, and that `zeit fetch tiles` builds the tiles of `gee_tiles` beforehand.

### `resolve_roi` { .api }

<!-- sig: zeit.gee.roi.resolve_roi -->
```python
zeit.gee.roi.resolve_roi(roi, sensor=None)
```

Turns any supported area description into the `ee.Geometry` the Earth Engine functions need, so your code never builds Earth Engine objects. Local inputs are reduced to their bounding box. When `sensor` is given, WRS-2 tile IDs are restricted to `"landsat"` and MGRS tile IDs to non-Landsat sensors (`"sentinel2"`, `"hls"`, `"sentinel1"`).

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `roi` | see below | required | Area description. |
| `sensor` | `str` | `None` | Optional sensor name (`"landsat"`, `"sentinel2"`, `"hls"`) for offline tile-ID validation. |

</div>

| Input | Example | Result |
| :--- | :--- | :--- |
| WRS-2 path/row | `"217/076"`, `"217_076"`, `"217076"` | Tile footprint, looked up from a Landsat Collection 2 scene |
| Sentinel-2 MGRS tile | `"23KPQ"`, `"T23KPQ"` | 109.8 km tile computed offline (within ~50 m of real footprints). Tiles crossing 180° raise `ValueError` |
| Bounding box | `[-43.6, -23.1, -43.1, -22.6]` | That box (lon/lat) |
| Vector file | `.shp`, `.gpkg`, `.geojson`, `.kml` | Extent of all features, reprojected to lon/lat |
| Raster file | `reference.tif` | Raster extent, reprojected to lon/lat |
| GeoDataFrame / GeoSeries | `geopandas.read_file(...)` | Extent, reprojected (no CRS: lon/lat assumed, with a warning) |
| shapely geometry | `box(...)` | Its bounds (assumed lon/lat) |
| `ee.Geometry` | | Passed through |

Sentinel-1 has no fixed tiling grid, so describe Sentinel-1 areas with any of the other inputs. Two offline helpers live in the same module: `zeit.gee.roi.roi_bounds(roi)` returns the lon/lat bounding box of a local input or a Sentinel-2 tile, and `zeit.gee.roi.s2_tile_utm_bounds("23KPQ")` returns a tile's exact UTM box, e.g. `("EPSG:32723", (600000, 7390200, 709800, 7500000))`.

## Compositing

### `regularize_time_series` { .api }

<!-- sig: zeit.regularize.regularize_time_series -->
```python
zeit.regularize.regularize_time_series(
    cube, freq="16D", method="median", fill=None, max_gap=None,
    lmbda=10.0, count=False,
)
```

Composites an irregular cube to a fixed time step (16-day, monthly, yearly) with the median, the mean, the medoid or the clearest observation of each window, and can fill the periods without a value. Missing values (NaN and the cube's NoData) are left out; periods without observations, and pixels without one in a period, are NaN (an integer cube with NoData keeps its type, with NoData there). Georeferencing, NoData and the attributes are kept. Stays lazy. Also exported as `zeit.regularize_time_series`.

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `cube` | `DataArray` or path | required | Cube with a `time` dimension, `(time, y, x)` or `(time, band, y, x)`, or anything `load_raster` reads. |
| `freq` | `str` | `"16D"` | pandas frequency: `"16D"`, `"1MS"`, `"1YS"`, … |
| `method` | `str` | `"median"` | `"median"` (per band), `"mean"`, `"clearest"` or `"medoid"`. `"mean"` is the mean of the valid values of each band, the right average of radar backscatter in linear power; it refuses a cube with `attrs["units"] == "dB"` (a mean of decibels is biased), and rounds the result of an integer cube with NoData. `"clearest"` ranks the dates of a period by the share of the cube's pixels that have every band (the clearest first, the earlier date on a tie) and gives each pixel the observation, with every band, of the first date that has one: a composite is a mosaic of whole observations, of the clearest date where it has data. `"medoid"` is (the real observation closest to the multi-band median, so a composite's bands come from one date; with one band, the observation closest to the median). Only observations with every band are candidates, and on a tie the earliest wins. The medoid runs in Rust, every pixel in parallel: on 60 dates of 4 bands and 300 × 300 pixels, 0.15 s against 1.0 s for xarray. |
| `fill` | `str` | `None` | What to do with the periods without a value: `None` leaves them NaN; `"linear"` interpolates linearly in time between the values before and after (a series' ends stay NaN); `"whittaker"` fills the same gaps with a Whittaker curve through the values (`lmbda`) and keeps the values. |
| `max_gap` | `float` | `None` | With `fill`, the largest gap filled, in days between the value before and the one after; larger gaps stay NaN. `None` fills any. |
| `lmbda` | `float` | `10.0` | `fill="whittaker"`: the curve's smoothness, as in [`smooth`](preprocessing.md#smooth). |
| `count` | `bool` | `False` | Add the coordinate `n_obs` (int16): the valid observations of each period, with the dims of the result (per band), 0 in empty periods. What `fill` filled is not counted. Lazy if the cube is. |

</div>

```python
cube_16d = zeit.regularize_time_series(cube, freq="16D", method="medoid")
clear = zeit.regularize_time_series(cube, "MS", method="clearest", fill="linear", max_gap=60)
s1_monthly = zeit.regularize_time_series(s1, "MS", method="mean", count=True)   # linear power
```

## Reading and writing rasters

### `load_raster` { .api }

<!-- sig: zeit.io.load_raster -->
```python
zeit.io.load_raster(
    source, *, dates=None, start_year=None, band=None, chunks=None,
    clip=None, masked="auto", pattern=None, date_format=None,
    recursive=False, like=None, crs=None, res=None, resampling="auto",
    validate=None, scale=False, qa=None, qa_rule=None, mask=None,
    qa_flags=None, bands=None, window=None, pixel=None, extent=None,
    tap=False, nodata=None, dtype=None, cutline=None,
)
```

Reads a time series, or a single map, as one georeferenced cube: an `xarray.DataArray` with dims `(time, y, x)` (one index) or `(time, band, y, x)` (several spectral bands), a `datetime64` `time` coordinate, and its CRS, transform and NoData through `.rio`. The georeferencing and the dates travel with the data, so the algorithms and `save_raster` need nothing else. Also exported as `zeit.load_raster`.

It reads:

| Source | Example | Where the dates come from |
| :--- | :--- | :--- |
| A raster file with one band per date | `"LT_Stack_NDVI_Rondonia.tif"` | `dates`/`start_year`; the dates `save_raster` writes into the file; the band descriptions (`yr1985`, `1985`, `2020-01-15`, `20200115`, or `2020-01-15_red` for a time × band stack); a `<name>_dates.csv` next to it |
| A raster file with several bands per date, date after date | `"CCDC_Stack_Rondonia.tif"` (875 bands) | The band descriptions (`2020-01-15_red`); the dates `save_raster` writes into the file; a `<name>_dates.csv` next to it with one date for every few bands (125 dates: 7 bands each, named as the file names them or 1 to 7) |
| A folder, a glob pattern or a list of single-date rasters | `"tiles/*.tif"` | The first date in each file name, or `pattern=` |
| A Zarr store or a NetCDF file | `"cube.zarr"` | Its `time` coordinate |
| An `xarray.DataArray` or `Dataset` | the output of `build_time_series` | Its `time` coordinate (`lat`/`lon` are renamed `y`/`x`) |
| A numpy array `(time, y, x)` or `(time, band, y, x)` | | `dates`/`start_year`; `like=` georeferences it |

Without dates, the band axis keeps the name `band` and the algorithms ask for `years`/`dates`. A single band is returned as `(y, x)`.

When a raster file has two images on the same date (Landsat 7 and 9, or HLS L30 and S30, in a `"dense"` download), each one is a time step and the date repeats in `time`. A few functions, such as `smooth`, need distinct dates: `cube.groupby("time").mean()` joins them. If the band names do not repeat from date to date, so that most of the cube would be NaN, a warning says so.

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `source` | path, list, `DataArray`, `Dataset` or `ndarray` | required | What to read (see the table above). |
| `dates` | list | `None` | Date of each time step: strings, datetimes, years (`1985`) or fractional years (`2020.5`). Overrides the dates found in the data. |
| `start_year` | `int` | `None` | Annual series: year of the first time step. |
| `band` | `int`, `str` or list | `None` | Bands to read: 1-based band numbers in a raster file, band or variable names in a cube or Dataset. |
| `chunks` | `"auto"`, `dict` | `None` | `None` loads the data into memory; anything else returns a lazy dask-backed cube, read block by block. `"auto"`: blocks of all the dates which fit the [memory budget](parallel.md#memory). |
| `clip` | bounds or geometries | `None` | Read only a region: `(xmin, ymin, xmax, ymax)` in the raster's CRS, or polygons (GeoDataFrame, GeoSeries, shapely). |
| `masked` | `"auto"`, `bool` | `"auto"` | `"auto"`: NoData becomes NaN in float rasters, while integer rasters (e.g. NDVI × 10000 in Int16) keep their values and type. `True`: NaN everywhere (integers become floats). `False`: values as stored. |
| `pattern` | `str` | `None` | Several files: regular expression with a named group `date` and optionally `band`, matched against each file name. |
| `date_format` | `str` | `None` | `strptime` format of the dates in file names or band descriptions (e.g. `"%Y%m%d"`). Without it the names are read as `YYYY-MM-DD` (also `_` and `.`), `YYYYMMDD`, `YYYYDOY`, a month (`2001-02`, `2001_02`, `2001.02`, `200102`: the first day of the month) or a lone year, in that order. |
| `recursive` | `bool` | `False` | Folders: also search sub-folders. |
| `like` | path, `DataArray` or `Dataset` | `None` | A reference raster whose grid the result takes (CRS, cells, extent and `x`/`y` coordinates), so that the two line up cell by cell; see [On the grid of another raster](#on-the-grid-of-another-raster). numpy input: a raster on the same grid whose coordinates and CRS georeference the array. |
| `crs` | `str`, `int`, `CRS` | `None` | Without a reference raster: the CRS to reproject to, as `gdalwarp -t_srs`; see [In another CRS or at another resolution](#in-another-crs-or-at-another-resolution). |
| `res` | number or `(x, y)` | `None` | Without a reference raster: the cell size, in the units of `crs` (or of the data's CRS), as `gdalwarp -tr`. |
| `resampling` | `str` | `"auto"` | With `like`, `crs` or `res`: `"auto"` takes the nearest cell for integer rasters and interpolates floats bilinearly (QA bands always take the nearest cell); or a GDAL method: `"nearest"`, `"bilinear"`, `"cubic"`, `"cubic_spline"`, `"lanczos"`, `"average"`, `"mode"`, `"min"`, `"max"`, `"med"`, `"q1"`, `"q3"`, `"rms"`. |
| `validate` | `str` | `None` | `"landtrendr"`, `"ccdc"` or `"cold"`: warn when the series looks unfit for that algorithm (too few dates, values that do not look scaled). |
| `scale` | `bool` | `False` | Apply the `scale_factor` and `add_offset` each band stores (`value * scale + offset`, after NoData became NaN). Bands without them stay as they are (an Int16 file with no scale keeps its type); the files of a folder each use their own. Not for NetCDF/Zarr stores or `DataArray` sources, already decoded. Needs `masked` `"auto"` or `True`. Landsat files with a quality band (scales that differ by band) load without rioxarray's "Scales differ across bands" warning, which does not apply when Zeit reads the scales itself (`scale=True`) or only one `band` is read. |
| `qa` | band, path, glob, list or `DataArray` | `None` | A quality band: the cube comes back with NaN where the observation is not usable by `qa_rule`. A band number reads it from the same files, like `band=` (`qa=7`: the Fmask of Landsat files of a date); anything else is another source with the same dates and grid, read with the same `clip`, `window`/`pixel`, `like`... (nearest cell). Integer data becomes float. |
| `qa_rule` | `str` | `None` | With `qa`: `"fmask"`, `"landsat_c2"`, `"nonzero"`, `"scl"`, `"hls_fmask"` or `"force"`, see [`qa_mask`](#qa_mask). |
| `mask` | `list[str]` or `str` | `None` | With `qa` and a rule that has classes (`"landsat_c2"`, `"scl"`, `"hls_fmask"`, `"fmask"`): what the quality band masks, as in [`qa_mask`](#qa_mask). `None` is the default, cloud, shadow, cirrus and snow; `"none"` masks only the pixels without data. Not allowed without `qa`, nor with `"nonzero"` or `"force"`. |
| `qa_flags` | `list[str]` or `str` | `None` | Only with `qa_rule="force"`: the flags of FORCE's `SCREEN_QAI` that mask, as `flags=` of [`qa_mask`](#qa_mask) (names in its table; a string is split at spaces and commas). `None` is FORCE's default list; an empty list masks nothing by the flags. |
| `bands` | `dict` | `None` | Bands by role, `{"blue": 1, "red": 3, "nir": 4}`: name to band (as `band=`). Gives a `(time, band, y, x)` cube whose `band` coordinate holds the names, in the order of the dict. Not with `band`. |
| `window` | `(col0, row0, col1, row1)` | `None` | Read only a window of the raster's own pixels (the end is exclusive), no CRS needed. The cells keep their coordinates and transform. A file is read in the window only. Not with `clip`, `like`, `crs` or `res`. |
| `pixel` | `(col, row)` | `None` | Read one pixel, as a `(time,)` series (`(time, band)` with several bands) with scalar `x` and `y` coordinates. Only that pixel is read from each file, so it takes a fraction of a second in a stack of many gigabytes. Same restrictions as `window`. |
| `extent` | `(xmin, ymin, xmax, ymax)` | `None` | Without a reference raster: the extent of the grid, in the CRS of the result, as `gdalwarp -te`. With `res` the cells of that size are laid from its top-left corner; without it, the cells of the data (same CRS only), fitted to the extent as gdalwarp does (a whole number of them, a little larger or smaller). With another `crs`, `res` is needed. An extent a whole number of cells from the data's only crops it. Not with `cutline`. |
| `tap` | `bool` | `False` | `gdalwarp -tap`: the extent aligned to whole cells counted from the origin of the coordinates. Needs `res`. |
| `nodata` | `None`, `"source"` or number | `None` | What the cells no data covers hold, and the NoData of the result. `None`: the data's NoData, else NaN (floats) or the type's extreme (integers). `"source"`: as gdalwarp without `-dstnodata`: the data's NoData, and when it has none those cells are 0 and the result has no NoData. A number: `gdalwarp -dstnodata` (the data's NoData cells become it; a value equal to it moves one step). |
| `dtype` | numpy type | `None` | The type of the result, as `gdalwarp -ot`: the warp is done in the wider of the data's type and this one, then rounded (half away from zero) and clamped to it. |
| `cutline` | path, `(path, layer)`, `GeoDataFrame`, geometries | `None` | As `gdalwarp -cutline -crop_to_cutline`: the cells of the data outside the polygons take no part in the warp (the result there is `nodata`), and without `like` the grid is cropped to their extent (and, without `res`, to the cells of the data entirely inside it). Geometries without a CRS are in the result's. Not with `extent`. |

</div>

**Returns** `xarray.DataArray`.

```python
ndvi = zeit.load_raster("LT_Stack_NDVI_Rondonia.tif")      # bands yr1985 ... yr2024
ndvi.dims                                                 # ('time', 'y', 'x')
ndvi.time.dt.year.values[[0, -1]]                         # array([1985, 2024])

ndvi = zeit.load_raster("ndvi_stack.tif", start_year=1985, chunks="auto")   # lazy
s2 = zeit.load_raster("S2/", pattern=r"_(?P<date>\d{8})_(?P<band>B\d{2})\.tif$")   # (time, band, y, x)
```

#### Bands by role, scale, quality band and pixel windows

The options below replace the lines of xarray that a script would otherwise write after reading.

```python
# Landsat files with the bands of a date in each (blue ... swir2, Fmask), reflectance x 10000 with a GDAL scale
cube = zeit.load_raster("landsat/", bands={"blue": 1, "red": 3, "nir": 4}, scale=True,
                        qa=7, qa_rule="fmask")          # (time, band, y, x), NaN where Fmask refuses
ndvi = zeit.normalized_difference(cube, "nir", "red")    # (time, y, x)

stack = "LT_Stack_NDVI_Rondonia.tif"                     # 40 bands, 20 GB-class stacks work the same
series = zeit.load_raster(stack, pixel=(120, 80))        # (time,), reads that pixel only
block = zeit.load_raster(stack, window=(100, 60, 140, 100))   # (time, 40, 40)
```

`window` and `pixel` count the columns and rows of the file's own grid (column first), so they also work on series with no CRS, where `clip=` cannot. Quality bands take the pixel or window too, and `bands=` reads each band with the same options.

#### On the grid of another raster

`like=` puts the data on the grid of a reference raster, reprojecting and resampling it: Landsat at 30 m onto a Sentinel-2 grid at 10 m, a land-cover map onto the grid of a cube, or a folder of scenes from different orbits or UTM zones onto one grid.

```python
s2 = zeit.load_raster("S2_ndvi.tif")
landsat = zeit.load_raster("landsat_ndvi.tif", like=s2)              # bilinear for floats
classes = zeit.load_raster("mapbiomas_2020.tif", like=s2)           # nearest cell for integers
scenes = zeit.load_raster("scenes/", like="S2_ndvi.tif", chunks="auto")   # each file onto the grid
bool((landsat.x == s2.x).all())                                     # True: they line up
```

- **Every date on its own.** Each date (and band) is resampled with its own NoData, as GDAL warping that date alone: a cloud in one date never leaks into the interpolation of another. (GDAL's warp of a multiband raster takes a cell as valid when *any* band is, so a cloudy cell of one date enters the bilinear or average of that date and spreads its NoData.)
- **GDAL's resampling, faster.** The kernels are GDAL's (`gdalwarpkernel.cpp`, ported to Rust from landschaft's C++ port), run in parallel; the source coordinates of the cells are computed once for every date. On a cube of 240 dates of 1000 × 1000 cells (UTM to EPSG:3035), nearest takes 0.5 s, bilinear 0.7 s and average 0.9 s, against 2.4 s, 22.6 s and 6.4 s for `rioxarray`'s `reproject_match`.
- **The same values however it runs**: in memory, lazily (`chunks=`) or from a file, with any number of threads. A file is read only in the window the grid sees, and a lazy cube stays lazy.
- **No warp when it is not needed**: a grid with the same CRS and cells, a whole number of cells apart, is only a crop (and padding with NoData) of the data.
- Cells outside the data are NoData (NaN for floats; integer rasters keep their NoData value, or get the largest value of unsigned types and the smallest of signed ones).

#### The options of `gdalwarp`

`extent=`, `tap=`, `nodata=`, `dtype=` and `cutline=` add `gdalwarp`'s `-te`, `-tap`, `-dstnodata`, `-ot` and `-cutline` to `crs=`, `res=` and `like=`, with the same grid, type, NoData and values (nearest cell: the same cells; bilinear and cubic: the same within 1e-5 of the values; see below). The defaults are unchanged: `nodata=None` still gives NaN or the type's extreme outside the data, where gdalwarp writes 0; pass `nodata="source"` for gdalwarp's.

```python
# Janus' "Reproject, resample, clip" with aligned pixels, a NoData value and a cutline
zeit.save_raster(zeit.load_raster("ndvi.tif", crs="EPSG:4326", res=0.0003, tap=True, nodata=-9999,
                                  cutline="zones.gpkg", resampling="bilinear"), "ndvi_zone.tif")
```

Notes on how close it is to `gdalwarp`:

- A reprojection places the cells with the coordinates of gdalwarp's approximate transformer (`-et 0.125`, GDAL's `GDALApproxTransform`: exact at the ends and middle of a row of the result, a line between them where it is within the tolerance), so every method (the area ones from the corners of their cells, as GDAL approximates them) gives the same cells and values as `gdalwarp`'s default, bit for bit, for a result that gdalwarp warps in one piece (it splits one that needs more than 64 MB of working memory, or whose source window is mostly outside the source, and approximates each piece in its own rows; then a few cells, 0.01 % to 1 %, take a neighbouring cell).
- `cutline` is applied as gdalwarp does, to the cells of the source: those outside the polygons do not take part in the interpolation (cells whose nearest source cells are outside are NoData).
- `crs` with `extent` or `cutline` needs `res`; and `cutline` with `extent` is an error, because gdalwarp's `-crop_to_cutline` replaces `-te`. `tap` without a `extent`/`cutline` widens the extent of the data to whole cells from the origin of the coordinates, as gdalwarp does. Without `extent`, gdalwarp drops a border row or column of the result that falls entirely outside the source (GDAL 3.8 and later); so does Zeit.

#### In another CRS or at another resolution

Without a reference raster, `crs=` and `res=` make the grid `gdalwarp -t_srs crs -tr res` would: the extent that covers the data in that CRS, and either cells of `res` laid from its top-left corner or GDAL's suggested resolution. A folder's grid covers all of its files, at the finest of their resolutions, as gdalwarp does with several inputs. The warp is the same as with `like=`, so everything above applies.

```python
albers = zeit.load_raster("ndvi_stack.tif", crs="EPSG:5880", res=30)    # reprojected, 30 m cells
coarse = zeit.load_raster("ndvi_stack.tif", res=250, resampling="average")   # same CRS, 250 m
scenes = zeit.load_raster("scenes/", crs=32722, chunks="auto")          # two UTM zones onto one
```

The cells start at the corner of the data's extent, so two rasters loaded this way do not necessarily line up: to combine sources, load the first with `crs=`/`res=` and the others with `like=` it.

### `load_force_ard` { .api }

<!-- sig: zeit.load_force_ard -->
```python
zeit.load_force_ard(
    root, *, tiles=None, x_tiles=None, y_tiles=None, sensors=None,
    start=None, end=None, doy=None, bands=None, flags=None,
    above_noise=0.0, below_noise=0.0, noise_band=None, mosaic=True,
    chunks="auto", ignore_landsat7_after=None, product=None,
    quality=None,
)
```

FORCE's Level 2 ARD datacube (what `force-level2` writes, and what the FORCE higher-level modules, the TSA among them, read) as one lazy cube `(time, band, y, x)`, with FORCE's own tile list, date and sensor filters, quality screening and noise filter. Exported as `zeit.load_force_ard`. The grid is read from `datacube-definition.prj` at the root (the projection, the origin and the tile size: `PROJECTION`, `ORIGIN_GEO_X/Y`, `ORIGIN_MAP_X/Y`, `TILE_SIZE_X/Y`); nothing is assumed. The files are `X0069_Y0042/<YYYYMMDD>_LEVEL2_<SENSOR>_BOA.tif` with the `..._QAI.tif` next to it, found as FORCE's `list_ard` finds them: any file of the tile whose name has `BOA` and the sensor and starts with the date (extension `.tif`, `.vrt`, `.dat`, `.bsq` or `.bil`), the QAI by replacing `BOA` with `QAI` in the name. `product` and `quality` are those two words (`PRODUCT_TYPE_MAIN` and `PRODUCT_TYPE_QUALITY`).

**Sentinel-1 and the other radar sensors** (`"S1AIA"` to `"S1CID"`, `"VVVHP"`, `"FULLP"`): the files are `<YYYYMMDD>_LEVEL2_<SENSOR>_SIG.tif`, 16-bit integers with the bands `VV` and `VH` (`HH` and `HV` if the files have four), and there is no QAI. As FORCE does, an observation is dropped where **any band read** is the file's no data value: with `bands=["VV"]` a no data in `VH` alone does not drop `VV`; with both bands it does. The values come as they are in the files, in float32 with NaN. **They are not reflectance times 10000**: FORCE does not define the scale of the radar ARD and the cube has no `attrs["scale"]` (if your files hold dB times 100, `cube / 100` is dB, and [`from_db`](change-detection.md#from_db) gives linear power). Radar and optical sensors have no band in common and are not read together.

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `root` | `str` or `Path` | required | The datacube folder (`DIR_LOWER`). |
| `tiles` | `None`, `list[str]`, `str`, `Path` or `((x0, x1), (y0, y1))` | `None` | `FILE_TILE`: `None` is every tile of the folder; a list of `"X0069_Y0042"`; the path of a tile list (FORCE's `.til`: the number of tiles on the first line, a tile on each of the next); one tile name; or the ranges as a pair. |
| `x_tiles`, `y_tiles` | `(first, last)` | `None` | `X_TILE_RANGE` and `Y_TILE_RANGE`, both ends included. With a list or file of tiles as well, a tile must pass both, as in FORCE. |
| `sensors` | `list[str]` | `None` | `SENSORS`, as FORCE's `sensors.json` names them: `"LND04"` to `"LND09"`, `"LNDLG"`, `"MOD01"`, `"MOD02"`, `"MODIS"`, `"RGB"`, `"SEN2A"` to `"SEN2D"`, `"SEN2L"`; the lower-case `"sen2a"` and so on are the 4-band 10 m definition; the radar ones above. `None`: every optical sensor found in the files and, if there is none, every radar one. Sensors with different bands give the bands they share, in the first one's order. |
| `start`, `end` | date | `None` | `DATE_RANGE`, both ends included, compared on FORCE's calendar of 365-day years (29 February is day 60, as is 1 March). |
| `doy` | `(first, last)` | `None` | `DOY_RANGE` on FORCE's calendar (1-365). If `first < last` the days between; otherwise (a range across the new year) the days from `first` to 365 and from 1 to `last`. As in FORCE, `first == last` is every day, and a range with a 0 is no window. |
| `bands` | `list[str]` | `None` | The bands to read, by FORCE's names: LND `BLUE GREEN RED NIR SWIR1 SWIR2`; SEN2 `BLUE GREEN RED REDEDGE1 REDEDGE2 REDEDGE3 BROADNIR NIR SWIR1 SWIR2`; MODIS has `SWIR0` before `SWIR1`; radar `VV VH HH HV`. `None` is all of them (radar: those the files have). They come in FORCE's order, not the order given. |
| `flags` | `list[str]` or `str` | `None` | `SCREEN_QAI`: the flags that mask, as `zeit.qa_mask(qai, "force", flags=)`. `None` is FORCE's default. |
| `above_noise`, `below_noise` | `float` | `0.0`, `0.0` | `ABOVE_NOISE` and `BELOW_NOISE` of [`screen_noise`](time-series.md#screen_noise); both 0 is off. |
| `noise_band` | `str` | `None` | The band the filter reads. By default **the shortest wavelength among the bands read**, as FORCE does (it reads the first of the bands its indices need): with `bands=None` that is `BLUE`; with `bands=["RED", "NIR"]` (`INDEX = NDVI`) it is `RED`. A band not in `bands` is read for the filter and left out of the cube. |
| `mosaic` | `bool` | `True` | One cube on the common grid of the tiles, which are on one grid: nothing is resampled; a tile (or a date a tile lacks) is NaN. `False`: a dict `{"X0069_Y0042": cube}`, each tile with its own observations. |
| `chunks` | `"auto"`, `dict` or `None` | `"auto"` | `"auto"`: 256 x 256 pixels, a few dozen dates a chunk. A dict of `time`, `band`, `y`, `x` sizes. `None` reads it all now and puts `removed` and `restored` (the filter's counts) in `attrs`. |
| `ignore_landsat7_after` | date | `None` | `DATE_IGNORE_LANDSAT_7`: Landsat 7 files after this date are not read. |
| `product` | `str` | `None` | `PRODUCT_TYPE_MAIN`: the files whose names have it. `None`: `"BOA"`, or `"SIG"` for radar. |
| `quality` | `str` | `None` | `PRODUCT_TYPE_QUALITY`: the quality file has it in the place of `product`, and its band 1 is read as the QAI. `None`: `"QAI"`, or none for radar. `"NULL"`: no quality file, only the files' no data (in any band read). |

</div>

**The order is FORCE's, and it matters**: the BOA is read raw, `qa_mask(qai, "force", flags=flags)` makes the mask, `screen_noise` runs on the raw band (it restores observations the QAI masked, so the value under the mask must reach it) and only then NaN goes where the final mask fails, and where the BOA is no data (-9999). Same values, bit for bit, as calling those functions by hand on the files.

**Returns** a float32 cube, for the optical products reflectance times 10000 (FORCE's int16 scale), NaN where unusable. `time` has one entry for every file, **so two sensors on one day are two observations** (as in FORCE), ordered as FORCE lists the files (by name: the date, then `SEN2A` before `SEN2B`), and the coordinate `sensor` runs along it. `x` and `y` are the pixel centres and the CRS is the definition's. `attrs` has `force_projection` (the WKT), `origin_geo`, `origin_map`, `tile_size`, `resolution`, `tiles`, `sensors`, `flags`, `above_noise`, `below_noise`, `noise_band`, `scale` (not for radar) and, when they are not `BOA` and `QAI`, `product` and `quality`. It accepts repeated dates in [`interpolate`](preprocessing.md#interpolate) and [`temporal_metrics`](time-series.md#temporal_metrics).

```python
# a .prm with DIR_LOWER, FILE_TILE, SENSORS = SEN2A SEN2B, INDEX = NDVI, ABOVE_NOISE = 3, BELOW_NOISE = 1
cube = zeit.load_force_ard("level2", tiles="tiles.til", sensors=["SEN2A", "SEN2B"],
                           bands=["RED", "NIR"], above_noise=3, below_noise=1)   # the filter reads RED
ndvi = zeit.compute_indices(cube / 10000, ["NDVI"]).sel(band="NDVI")
tsi = zeit.interpolate(ndvi, "rbf", step=16)

one = zeit.load_force_ard("level2", tiles=((69, 70), (42, 42)), sensors=["LND08"], doy=(100, 250), mosaic=False)
```

### `datacube_grid` { .api }

<!-- sig: zeit.datacube_grid -->
```python
zeit.datacube_grid(
    definition=None, *, projection=None, origin=None, tile_size=None,
    block_size=None, resolution=None, origin_type="geo", like=None,
)
```

The grid of a FORCE datacube: the dict `{wkt, origin_geo, origin_map, tile_size}` that `datacube-definition.prj` holds (the one `load_force_ard` and `save_force_tsa` use as `grid=`). Exported as `zeit.datacube_grid`. It reads an existing definition, builds one from parameters as `force-cube-init` and `force-l2ps` do, or gives a grid of FORCE's predefined GLANCE-7 system.

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `definition` | `str`, `Path`, `dict` or cube | `None` | A datacube folder, its `datacube-definition.prj`, a dict of this function, or a cube of `load_force_ard`. Not together with `projection`. |
| `projection` | WKT, `"EPSG:3035"`, a PROJ string, an EPSG code, `"GLANCE7"` or `"GLANCE7-EU"` | `None` | `PROJECTION`. A WKT is kept as it is (on one line), which is what FORCE writes in the file; anything else pyproj reads is converted to WKT1 (GDAL flavour). `"GLANCE7-AF"`, `-AN`, `-AS`, `-EU`, `-NA`, `-OC` and `-SA` are FORCE's continental grids. |
| `origin` | `(x, y)` | `(-25, 60)` | `GRID_ORIGIN` (`ORIGIN_LON`, `ORIGIN_LAT` before FORCE 3.11): the point the upper left corner of tile `X0000_Y0000` is. `(lon, lat)` in degrees, or map units with `origin_type="map"`. The other of the two is computed, as FORCE does. |
| `tile_size` | number or `(x, y)` | `30000` | `TILE_SIZE`, in map units. |
| `block_size` | number or `(x, y)` | `None` | `BLOCK_SIZE` (`CHUNK_SIZE` in FORCE 3.11). Not in the file: kept in the result, and checked as FORCE does (not larger than the tile, which is a multiple of it). |
| `resolution` | `float` | `None` | `RESOLUTION`. Not in the file: kept in the result; the tile (and the block) must be a multiple of it. |
| `origin_type` | `"geo"` or `"map"` | `"geo"` | `GRID_ORIGIN_TYPE`. |
| `like` | file, cube, `(lon, lat)`, `(west, south, east, north)` or `(left, bottom, right, top, crs)` | `None` | With `projection="GLANCE7"`: the scene whose continent is chosen. |

</div>

**What the numbers are.** With `projection=` and an origin in `(lon, lat)` the map coordinates are the origin projected to the CRS, and the values are rounded to the 6 decimals FORCE writes (`%f`), so the dict equals what `read_datacube_definition` returns for the file `force-cube-init` writes for the same parameters: the tests compare them for EPSG:3035 (the German cube, origin -25 / 60, tile 30000), a UTM zone, a PROJ string with a rectangular tile and an ESRI WKT, against the files FORCE wrote. `resolution` and `block_size` come back in the dict, `None` when not given.

**GLANCE-7.** FORCE's `PROJECTION = GLANCE7` is seven Lambert azimuthal equal-area datacubes (tiles of 150 km), one for each continent, which `force-l2ps` writes into the folders `africa`, `antarctica`, `asia`, `europe`, `n-america`, `oceania` and `s-america` of the Level 2 folder. `origin`, `tile_size` and `origin_type` are ignored (as FORCE ignores them; a warning says so). The result also has `name` (`"GLANCE7-EU"`), `continent` and `folder`. Which continents a scene goes to is FORCE's rule: the four corners of the scene are projected to each continent, the tiles they fall in give a box of tile IDs, and the continent is chosen when one of its allowed tiles (FORCE lists them, about 24 thousand in all) is in the box. A scene can fall in more than one, and then FORCE writes a datacube for each. `zeit.datacube_continents("GLANCE7", like=scene)` returns them (`["AF", "EU"]`); `zeit.datacube_grid("GLANCE7", like=scene)` is the grid of the continent when there is exactly one, and an error naming the candidates otherwise (ask for one by name).

**Not supported: EQUI7.** `projection="EQUI7"` and `"EQUI7-xx"` raise `NotImplementedError`. FORCE's `equi7-ll.c` carries Equi7Grid version 13, which TU Wien licenses under CC BY-NC-SA 4.0; only the version 14 data and the code of the package are under CC BY and MIT.

**FORCE and the GLANCE project differ in two corners.** The WKT, the tile size and the tile lists of FORCE 3.11.00's `glance7-ll.c` are those of the project, but its upper left corners of North America and Oceania are exchanged (the project's `GLANCE_GRID_V01_PARAMETERS.yml` has the ones FORCE has for `OC` under `NA`, and the other way round). Zeit gives FORCE's, so the grids are the ones FORCE's datacubes have, and warns for `GLANCE7-NA` and `GLANCE7-OC`.

```python
g = zeit.datacube_grid(projection="EPSG:3035", origin=(-25, 60), tile_size=30000, block_size=3000, resolution=10)
g = zeit.datacube_grid("level2/")                                   # an existing datacube
eu = zeit.datacube_grid(projection="GLANCE7-EU", resolution=30)
zeit.datacube_continents("GLANCE7", like=(5, 34, 15, 46))          # ['AF', 'EU']
```

### `to_force_cube` { .api }

<!-- sig: zeit.to_force_cube -->
```python
zeit.to_force_cube(
    scene, root, *, grid, resampling="cubic", max_cloud_tile=None,
    resolution=None, tiles=None, sensor=None, date=None, merge=True,
    n_jobs=8, verbose=False,
)
```

A Level 2 scene reprojected to a datacube grid and cut into tiles, as `force-l2ps` writes it with `DO_REPROJ = TRUE` and `DO_TILE = TRUE`. Exported as `zeit.to_force_cube`. The BOA and the QAI are warped to the grid, and each tile the scene touches is `<root>/X0031_Y0024/<YYYYMMDD>_LEVEL2_<SENSOR>_BOA.tif` and `..._QAI.tif`, the files `zeit.load_force_ard` and FORCE's higher-level modules read. `datacube-definition.prj` goes in `root` (in the folder of the continent for GLANCE-7). Returns, for each cube written, `{"written", "empty", "cloudy", "files"}`.

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `scene` | `Dataset`, folder, or FORCE BOA file | required | What `zeit.level2` returned, or the folder it was saved in (`boa.tif`, `qai.tif`, and the `.zeit-level2.json` of `level2_series`, which has the sensor and the date). Also a FORCE Level 2 product that was not reprojected (`DO_REPROJ = FALSE`): the `..._BOA.tif` or its folder; its band metadata is copied. |
| `root` | path | required | Folder of the datacube (created). |
| `grid` | anything `datacube_grid` takes | required | The dict, a datacube folder or `datacube-definition.prj`, `"GLANCE7"` (one cube per continent the scene touches, in `<root>/europe`, `<root>/africa`...) or `"GLANCE7-EU"` (one continent; a warning and no files if the scene is not in it). |
| `resampling` | `"cubic"`, `"bilinear"`, `"nearest"` | `"cubic"` | `RESAMPLING` (`CC`, `BL`, `NN`, also accepted) of the BOA. The QAI is always nearest. |
| `max_cloud_tile` | `float` | `None` | `MAX_CLOUD_COVER_TILE`, percent in [1, 100]: a tile where cloud, cloud buffer, cirrus or shadow are more than that of the valid pixels is not written. |
| `resolution` | `float` | grid's, else 10 (Sentinel-2) or 30 (Landsat) | `RESOLUTION_SENTINEL2` / `RESOLUTION_LANDSAT`; the tile must be a multiple of it. |
| `tiles` | `.til` file or list of `(x, y)` | `None` | `FILE_TILE`. |
| `sensor`, `date` | `str` | `None` | When the scene does not carry them: `"SEN2B"`, `"2023-07-28T13:22:39"`. |
| `merge` | `bool` | `True` | A file of the same sensor and day already in the tile is merged, as FORCE does (see below). |
| `n_jobs` | `int` | `8` | Threads of the warp. |
| `verbose` | `bool` | `False` | Print the progress. |

</div>

**What FORCE does, and so does this.** The warp is GDAL's, over the whole scene as one image whose extent is GDAL's suggested output aligned to the tiles (`warp_from_brick_to_unknown_brick`, `brick_io-cl.cpp`), with exact coordinates and the kernel scale of FORCE's call (the size of the destination over the source's: `gdalwarp` computes another window, which changes the values of a bilinear or cubic warp), the no data of the source being the fill of every band. A pixel with the OFF bit keeps that bit alone. Tiles are cut by `tile_level2` (`cube-ll.c`): a tile with no valid pixel is not written, and `max_cloud_tile` drops a tile with too much cloud. The files have FORCE's options (ZSTD, predictor 2, 256 x 256 tiles, band interleave, BigTIFF), band descriptions, no data (-9999 the BOA, 1 the QAI) and the metadata of the `FORCE` domain. When a file of the same sensor and day exists in the tile, the new scene is merged into it: the BOA is the mean of two valid values (cut toward zero), a value valid on one side only is kept; the QAI takes the most restrictive flags (`merge_qai_from_values`: off is the AND, the cloud state and aerosol the larger, illumination the smaller, the other flags the OR).

**GLANCE-7 and the allowed tiles.** For GLANCE-7 FORCE writes every tile of the box of the scene that has valid pixels; the list of allowed tiles is not used when writing the Level 2 (only by the higher-level modules), and neither is it here.

**Not written:** the optional products of `force-l2ps` (`DST`, `VZN`, `HOT`, `AOD`, `WVP`, `OVV`, the provenance), Landsat bands from a Zeit scene (a FORCE file is accepted), and the Equi7 grid (see `datacube_grid`). A second scene of the same day is merged by calling the function again with the same `root`.

```python
l2 = zeit.level2(safe, dem=dem)
zeit.to_force_cube(l2, "cube", grid="GLANCE7", resampling="cubic", max_cloud_tile=75)
zeit.to_force_cube("l2_20230728", "cube", grid=zeit.datacube_grid(projection="EPSG:3035", tile_size=30000))
```

`level2_series` and `load_level2_series` take the same grid as `cube=` (instead of `like=`): every scene is put on the cells of the datacube, as one raster covering the scenes (`cube_tile="X0031_Y0024"` or `(31, 24)` for one tile, `cube_resolution=` for other cells).

### `save_force_tsa` { .api }

<!-- sig: zeit.save_force_tsa -->
```python
zeit.save_force_tsa(
    product, root, *, name=None, index=None, sensors=None,
    target=None, date_range=None, doy_range=None, grid=None,
    tiles=None, metric=None, series=None, overwrite=False,
    subfolders=False,
)
```

Writes a product of Zeit's time series analysis as FORCE's higher-level TSA writes it, so that what reads FORCE's output (`force-mosaic`, `force-pyramid`, QGIS projects, R and Python scripts) reads Zeit's. Exported as `zeit.save_force_tsa`; returns the list of files written. The cube is cut on the tiles of the datacube grid and each tile is `<root>/X0069_Y0042/<AAAAMMDD>-<AAAAMMDD>_<DDD>-<DDD>_HL_TSA_<TARGET>_<INDEX>_<PRODUCT>.tif` (`tsa-hl.c`: the date range, the day-of-year range, the target sensor, the index and the product). Each file is what FORCE's is: 16-bit integers truncated toward zero as C's `(short)` (not rounded), no data -9999, a band description per band, FORCE's band metadata (`Domain`, `Wavelength`, `Wavelength_unit`, `Scale`, `Sensor`, `Date`, in the `FORCE` domain), and the GeoTIFF options (ZSTD, horizontal predictor, 256 x 256 tiles, band interleave, BigTIFF). `datacube-definition.prj` is written in `root` when it is not there (FORCE copies it from the ARD datacube).

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `product` | `DataArray`, `Dataset` or `dict` | required | What Zeit computed. A `{polar metric: result}` dict is for `TRO` and `CAO`. |
| `root` | `str` or `Path` | required | The output folder (`DIR_HIGHER`). |
| `name` | `str` | `None` | The FORCE product (table below). `None` is read from the product's `attrs["algorithm"]` for [`temporal_metrics`](time-series.md#temporal_metrics), [`polar_metrics`](time-series.md#polar_metrics), [`polar_coordinates`](time-series.md#polar_coordinates) and [`interpolate`](preprocessing.md#interpolate). |
| `index` | `str` | `None` | `INDEX`, as the file name has it (`NDVI`, `TC-GREEN`...). Required. |
| `sensors` | `list[str]` | `None` | The sensors the cube was made of; `None` takes `attrs["sensors"]` of a `load_force_ard` cube. They decide `<TARGET>` and, for TSS and NRT, the `Sensor` of each observation. |
| `target` | `str` | `None` | `TARGET_SENSOR`, to set it. By default one sensor is its own target; several Sentinel-2 give `SEN2L`; several Landsat `LNDLG`; several MODIS `MODIS`; Landsat with Sentinel-2 `LNDLG`; anything else is an error. |
| `date_range` | `(start, end)` | `None` | `DATE_RANGE` of the name. By default the first and last date of the data, else required. |
| `doy_range` | `(first, last)` | `(1, 365)` | `DOY_RANGE` of the name. |
| `grid` | cube, dict, folder or `.prj` | `None` | The datacube grid: a `load_force_ard` cube (its `attrs`), the dict of the definition, the ARD folder or its `datacube-definition.prj`. By default the product's own `attrs`. Most Zeit functions drop `attrs`, so pass the cube you loaded. |
| `tiles` | `list[str]` | `None` | Only these tiles (`"X0069_Y0042"`). |
| `metric` | `str` | `None` | For a fold of several statistics, the one to write. |
| `series` | `DataArray` | `None` | For the trend of the nine polar date metrics (`DEM`, `DLM`, `DPS`, `DSS`, `DMS`, `DES`, `DEV`, `DAV`, `DLV`), the metric itself: FORCE takes the trend of continuous days and the writer needs the series. |
| `overwrite` | `bool` | `False` | Existing files raise `FileExistsError`. |
| `subfolders` | `bool` | `False` | `OUTPUT_SUBFOLDERS`: a folder per product in each tile. |

</div>

| Zeit | `name` | Bands |
| :--- | :--- | :--- |
| TSS: the observations of the index, one sensor each (`sensor` coordinate) | `TSS`, `NRT` | `YYYYMMDD_SENSOR` |
| `interpolate` | `TSI` | `YYYYMMDD` |
| `temporal_metrics` | `STM` | `MIN Q01 ... Q99 MAX AVG STD RNG IQR SKW KRT NUM` |
| `temporal_metrics(by=...)` | `FBY`, `FBQ`, `FBM`, `FBW`, `FBD` | `YEAR-2018`, `QUARTER-1`, `MONTH-01`, `WEEK-01`, `DOY-001` |
| `linear_trend` of a fold | `TRY`, `TRQ`, `TRM`, `TRW`, `TRD` | `MEAN OFFSET SLOPE PCT_GAIN ABS_GAIN RSQ SIG RMSE MAE MAXRES NUM LENGTH` |
| `cat` of a fold | `CAY`, `CAQ`, `CAM`, `CAW`, `CAD` | `CHANGE LOSS YEAR-OF-CHANGE` and the total, before and after trends |
| `polar_metrics` | `POL` (a file per metric: `VPS-POL`) | `YEAR-2018`... |
| `linear_trend`, `cat` of a polar metric | `VPS-TRO`, `VPS-CAO`, or `TRO` and `CAO` with a dict | as TR* and CA* |
| `polar_coordinates` | `PCX`, `PCY` | `YYYYMMDD` |

The conversions are FORCE's: R-squared times 10000, skewness and kurtosis times 1000 and clamped to 30000, the range and the IQR of the STM as differences of the truncated values, the change's loss from the truncated change and offset, the polar dates in continuous days from 1 January of the first year, and `(short)` of an undefined value (a 0/0) is 0 where the pixel has the rest. A value outside the 16 bits wraps as in C, with one warning that counts them. A pixel with no value is no data (0 in the PCX and PCY, as FORCE writes it). Compute the TSS and the TSI from `index * 10000` to have FORCE's scale.

```python
cube = zeit.load_force_ard("level2", tiles="tiles.til", sensors=["SEN2A", "SEN2B"], bands=["RED", "NIR"],
                           above_noise=3, below_noise=1)
ndvi = zeit.compute_indices(cube / 10000, ["NDVI"]).sel(band="NDVI") * 10000
fby = zeit.temporal_metrics(tsi, ["mean"], by="year")
zeit.save_force_tsa(ndvi, "higher", name="TSS", index="NDVI", grid=cube)                     # SEN2L, one file per tile
zeit.save_force_tsa(fby, "higher", index="NDVI", grid=cube, metric="mean", date_range=("2018-01-01", "2022-12-31"))
```

Where it differs: the `Sys_*` and `FORCE_version` dataset metadata (FORCE's machine and version) are not written; `Zeit_version` and `Zeit_function` are. `zeit.interpolate` steps in real days and FORCE in its 365-day calendar, so after a 29 February its dates and values are not FORCE's (the [tutorial](../tutorials/force_tsa.md#writing-forces-file-names) has the numbers). The trend of the nine polar dates (`TRO`) needs `series=` to be converted to continuous days as FORCE does; their change (`CAO`) is not converted, so 13 of its bands differ from FORCE's by design (give it the series in continuous days to match).

### `force_tsa` { .api }

```python
zeit.force_tsa(
    prm, *, n_jobs=8, tiles=None, overwrite=False, dry_run=False,
    block_size=None, max_memory=None, max_open_files=400, verbose=False,
)
```

Runs a FORCE time series analysis parameter file (`++PARAM_TSA_START++`) with Zeit: for each tile `DIR_LOWER` has (and `FILE_TILE`, `X_TILE_RANGE` and `Y_TILE_RANGE` select), the ARD is read with [`load_force_ard`](#load_force_ard), each index of `INDEX` goes through the chain of `tsa-hl.c` (the index in FORCE's 16-bit arithmetic, the interpolation, the folds, the trends and changes, the polar metrics, the standardization) and the products are written to `DIR_HIGHER` with [`save_force_tsa`](#save_force_tsa), under FORCE's file names. Exported as `zeit.force_tsa`; the command line is [`zeit force-tsa`](../cli.md#26-a-force-tsa-parameter-file-zeit-force-tsa). A parameter Zeit cannot run is refused by name, all of them at once, before a file is written: `zeit.read_force_prm(prm)` reads and checks a file, and `zeit.plan_force_tsa(prm)` returns the plan (`plan.describe()` is the chain of calls and the files). A tile is computed in blocks of rows and columns and each file is written window by window (under `<name>.part`, renamed when the tile is complete), so a tile need not fit in memory; a tile that fails is reported and the batch goes on (`READ_ERROR_PRIMARY = STOP` stops it), and a tile finished by an earlier run of the same file is skipped.

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `prm` | path, text or plan | required | The parameter file. |
| `n_jobs` | `int` | `8` | Threads, at most; `NTHREAD_COMPUTE` of the file lowers it. |
| `tiles` | `list[str]` | `None` | Only these tiles (`"X0069_Y0042"`) of the ones the file selects. |
| `overwrite` | `bool` | `False` | Replace the files of the tiles that have them. Without it, files of a tile that this file did not finish are an error before anything runs, and the tiles it finished are skipped. |
| `dry_run` | `bool` | `False` | Print the plan (the calls and the files) and write nothing. |
| `block_size` | `int` or `(int, int)` | `None` | Rows and columns of a block, instead of `CHUNK_SIZE` (in map units, rounded up to the 256 pixels of the files) reduced to fit `max_memory`. |
| `max_memory` | `int` | `None` | Bytes a block may take (an estimate of `bytes_per_pixel x pixels`); default the smaller of 4 GiB and 35% of the free memory. |
| `max_open_files` | `int` | `400` | The files of a tile stay open until it is done; with more than this many (many indices and folds), the indices go in passes. |
| `verbose` | `bool` | `False` | Print a line for each tile. |

</div>

**Returns** a report: `done`, `skipped`, `empty` (no observation and `FAIL_IF_EMPTY = FALSE`) and `failed` tiles, `runs` (the files, the blocks and the seconds of each), `files`, `warnings` and `ok` (no tile failed); `str(report)` summarizes it. With `READ_ERROR_PRIMARY = STOP` a failed tile raises a `RuntimeError` (`ForceTsaFailed`, of `zeit._force_tsa_run`) whose `.report` has what was done.

```python
report = zeit.force_tsa("tsa.prm", n_jobs=8)
zeit.force_tsa("tsa.prm", dry_run=True)                      # the chain of calls, the files
plan = zeit.plan_force_tsa("tsa.prm"); print(plan.describe())
```

The tutorial [FORCE's Time Series Analysis Chain](../tutorials/force_tsa.md#from-a-force-prm-to-zeit) has the table of what each parameter does and what is refused. The index and the NRT of the plan are two public primitives, `zeit.force_index` (FORCE's `index-compute-hl.c`: the 16-bit differenced, resistance and Tasseled Cap indices, in float32 in FORCE's order) and `zeit.force_nrt` (the TSS minus the harmonic prediction).

### `save_raster` { .api }

<!-- sig: zeit.io.save_raster -->
```python
zeit.io.save_raster(
    data, path, *, like=None, crs=None, transform=None, nodata=None,
    dtype=None, band_names=None, compress="deflate", driver=None,
    reference_cube=None, categories=None, colors=None, compact=False,
)
```

Writes a map, a stack or a result so that GIS software and `load_raster` read it back as it was: georeferencing, NoData, band names and dates. Returns the path written. Also exported as `zeit.save_raster`.

- A `DataArray` brings its own georeferencing (`.rio`, or its `x`/`y` coordinates); a numpy or dask array takes it from `like=` (a raster or a path), or from `crs` and `transform`.
- A `time` axis becomes the band descriptions (`1985`, … for annual series, `2020-01-15`, … otherwise) and the `ZEIT_TIME` metadata tag, so `load_raster` gets the `time` coordinate back. A `(time, band, y, x)` cube is written as `2020-01-15_red`, `2020-01-15_nir`, …
- More leading dims become one band per combination, named by joining their labels: CCDC's `coefs (segment, band, coef, y, x)` is written as `1_blue_a0`, `1_blue_c1`, … Dates (`datetime64`, such as CCDC's `t_break`) are written as decimal years, NaN where there is none.
- A `Dataset` or a `dict` of maps (e.g. the result of `extract_events`, `bfast_monitor` or `mann_kendall`) becomes a folder with one GeoTIFF per variable when `path` has no extension, or one multi-band file named by variable when it ends in `.tif`. Variables with a leading dim get one band per label: each phenology metric `(year, y, x)` is written with bands `2010`, `2011`, …
- Floats with NaN get NaN as NoData (or `nodata`, which then replaces the NaN); `bool` is written as `uint8` and 64-bit integers as the smallest integer type that holds them.
- GeoTIFFs are compressed with the predictor that suits the type, tiled when larger than 256 × 256 and BigTIFF when needed; dask arrays are written block by block. The format follows the extension (`.tif`, `.img`, `.nc`, `.zarr`, …) or `driver` (`"COG"` for a Cloud-Optimised GeoTIFF). Missing folders are created.

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `data` | `DataArray`, `Dataset`, `dict`, numpy or dask array | required | What to write: `(y, x)`, `(band\|time, y, x)`, `(time, band, y, x)` or more leading dims. |
| `path` | `str` or `Path` | required | Output file, or folder for a `Dataset`/`dict`. Without an extension, `.tif` is added. |
| `like` | path or `DataArray` | `None` | A raster on the same grid whose CRS and transform georeference `data`. |
| `crs` | `str`, `int`, `CRS` | `None` | Coordinate reference system; overrides that of `data` and `like`. |
| `transform` | `Affine` | `None` | Affine transform; overrides that of `data` and `like`. |
| `nodata` | `float` | `None` | NoData value; overrides that of `data`. NaN in floats are written as this value. |
| `dtype` | `str` | `None` | Data type to write (default: the data's). Floats cast to integers get `nodata` (or the type's maximum) where they are NaN. |
| `band_names` | list of `str` | `None` | Band descriptions; by default the dates of a `time` axis or the labels of a `band` axis. |
| `compress` | `str` | `"deflate"` | GeoTIFF compression: `"deflate"`, `"lzw"`, `"zstd"`, `None`… |
| `driver` | `str` | `None` | GDAL driver when the extension is not enough; `"COG"` writes a Cloud-Optimised GeoTIFF. |
| `reference_cube` | path or `DataArray` | `None` | Deprecated name of `like`. |
| `categories` | `dict` | `None` | The classes of a classified map, `{value: name}`, written as the first band's category names (GDAL's `SetCategoryNames`; for a GeoTIFF, in the `.aux.xml` beside it), where QGIS and Janus read them. Values are non-negative integers; a value without a name gets an empty one. One map only, not a `dict` or `Dataset`. |
| `colors` | `dict` | `None` | The classes' colours, `{value: colour}`, with the colour as `"#RRGGBB"`, `"#RRGGBBAA"` or an `(r, g, b[, a])` tuple of 0-255, written as the first band's colour table. Needs a `uint8` or `uint16` map and a GeoTIFF or COG. A GeoTIFF palette keeps no per-class alpha. |
| `compact` | `bool` | `False` | For a cube of [embeddings](embeddings.md#load_embeddings): write it as `int8`, a quarter of the size, in a GeoTIFF or COG. `load_raster` reads it back as float32. |

</div>

**Returns** `pathlib.Path`.

```python
ndvi = zeit.load_raster("LT_Stack_NDVI_Rondonia.tif")
zeit.save_raster(ndvi.sel(time="2020"), "ndvi_2020.tif")       # georeferencing from the cube
zeit.save_raster(loss, "lt_rondonia")                          # Dataset of maps: one GeoTIFF each
zeit.save_raster(yod_array, "year_of_loss.tif", like=ndvi, nodata=0)     # numpy map
zeit.save_raster(lc, "lc.tif", nodata=0, categories={1: "forest", 2: "water"}, colors={1: "#2ca02c", 2: "#1f77b4"})
```

### `build_vrt` { .api }

<!-- sig: zeit._vrt.build_vrt -->
```python
zeit._vrt.build_vrt(
    sources, path, *, separate=False, extent=None, res=None,
    resampling="nearest", band_names=None, wavelengths=None,
)
```

Writes a VRT, a small XML file that GDAL, rasterio, QGIS and `load_raster` read as a raster, of tiles mosaicked and bands stacked, with no pixel copied. It is what `gdal.BuildVRT` writes (the same grid, the same sources' windows, the same values), without GDAL's Python bindings. Returns the path written. Also exported as `zeit.build_vrt`.

- `sources` is a list of files (the tiles of a scene, mosaicked; the bands of the files are kept), a list of files with `separate=True` (each file is one band, stacked), or a list of lists of files (one output band per inner list, made of the tiles of that band).
- Where tiles overlap the later file wins, except where it holds NoData. Pixels no tile covers are NoData, or 0 for a band without one. A band has a NoData value when every file of it has one. The files must share a CRS and be north-up.
- The source files are referred to by absolute path.

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `sources` | list of paths | required | Files, or lists of files, as above. |
| `path` | `str` or `Path` | required | The `.vrt` to write. Missing folders are created. |
| `separate` | `bool` | `False` | A flat list of files: each is one band (its first), stacked. |
| `extent` | `(xmin, ymin, xmax, ymax)` | `None` | The VRT's extent; `None`: the union of the files. |
| `res` | `float` or `(xres, yres)` | `None` | The VRT's pixel; `None`: the finest pixel of the files. |
| `resampling` | `str` | `"nearest"` | How a source of another pixel size or alignment is read: `"nearest"`, `"bilinear"`, `"cubic"`, `"average"`, `"mode"`, … |
| `band_names` | list of `str` | `None` | The bands' descriptions; by default the first file's. |
| `wavelengths` | `dict` | `None` | `{band name: nm}`, written as the `wavelength` and `wavelength_units` metadata of the bands with that name. |

</div>

**Returns** `pathlib.Path`.

```python
vrt = zeit.build_vrt([["B04_a.tif", "B04_b.tif"], ["B08_a.tif", "B08_b.tif"]], "scene.vrt",
                     extent=(600000, 7396400, 606000, 7400000), res=30,
                     band_names=["B04", "B08"], wavelengths={"B04": 664.6, "B08": 832.8})
cube = zeit.load_raster(vrt)
```

### `get_georef` { .api }

<!-- sig: zeit.io.get_georef -->
```python
zeit.io.get_georef(reference_cube)
```

Extracts `{"crs": ..., "transform": ...}` from a rasterio dataset or an xarray object. Handy for `snic_to_polygons` or custom writers. Also exported as `zeit.get_georef`.

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `reference_cube` | rasterio dataset or `xr.DataArray` | required | Object to read the georeferencing from. |

</div>

## Quality bands to weights

Decoders written from the products' documentation (the MODIS MOD13 and MOD09 user guides, ESA's description of the Sentinel-2 SCL), with weights of Zeit's own. Each turns a sensor's QA band into per-observation reliability weights in `[0, 1]` for the `weights=` of [`zeit.smooth`](preprocessing.md#smooth) and [`zeit.phenology`](time-series.md#phenology). A QA cube (a `DataArray`, or a raster path) gives a weights cube with its dims, dates and georeferencing, lazy if it was, ready to pass along with the data it describes; the raster's NoData (and NaN) get the weight `0`. A numpy array gives a numpy array. All three are exported at the top level.

```python
cube = zeit.build_time_series(..., bands=["red", "nir", "scl"])
ndvi = zeit.compute_indices(cube, ["NDVI"]).sel(band="NDVI")
weights = zeit.qc_sentinel2_scl(cube.sel(band="scl"))     # (time, y, x), on the cube's grid
pheno = zeit.phenology(ndvi, weights=weights)
```

### `qa_mask` { .api }

<!-- sig: zeit.qc.qa_mask -->
```python
zeit.qc.qa_mask(qa, rule, mask=None, flags=None)
```

The observations a quality band keeps, as a boolean "usable" mask (the rules Janus applies to a quality band). A code counts when it is a number of 0 or more (fractions are cut); NaN, negative values and the raster's NoData are never usable. Exported as `zeit.qa_mask`; `load_raster(..., qa=, qa_rule=, mask=, qa_flags=)` applies it while reading.

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `qa` | array, `DataArray` or path | required | The quality band (lazy if the `DataArray` is). |
| `rule` | `str` | required | `"landsat_c2"`, `"scl"`, `"hls_fmask"` and `"fmask"` follow the classes below, with `mask`. `"nonzero"`: any code but 0 (no `mask`). `"force"`: FORCE's QAI under FORCE's default `SCREEN_QAI`: bit 0 (no data), bits 1-2 (cloud state 1 to 3), 3 (shadow), 4 (snow), 8 (sub-zero) and 9 (saturation) clear; water, aerosol, low sun, illumination, slope and water vapour flags do not mask (no `mask`; FORCE has its own `SCREEN_QAI`). |
| `mask` | `list[str]` or `str` | `None` | The classes masked, for the four rules with classes: names from `"cloud"`, `"shadow"`, `"cirrus"`, `"snow"`, `"water"` (a single name may be a string). `None` is `("cloud", "shadow", "cirrus", "snow")`: water is not masked. `"none"` or an empty list masks only the pixels without data. Not allowed with `"nonzero"` or `"force"`. |
| `flags` | `list[str]` or `str` | `None` | Only with `"force"`: the flags of FORCE's `SCREEN_QAI` that mask, as a list of names or a string split at spaces and commas (case does not matter), e.g. the `SCREEN_QAI` of a FORCE `.prm`. `None` is FORCE's default list below. An empty list masks nothing by the flags (NaN, negative codes and NoData are still not usable). An unknown name is an error; with another rule, `flags` is an error. |

</div>

**FORCE's flags.** Each name is one test, as in FORCE's `use_this_pixel`. The cloud (bits 1-2), aerosol (bits 6-7) and illumination (bits 11-12) fields are 2 bits wide, and a name matches one *state* of its field, not the whole field: `CLOUD_OPAQUE` alone does not mask the buffer (state 1) or the cirrus (state 3).

| Name | Bits | Masks |
| :--- | :--- | :--- |
| `NODATA` | 0 | no data |
| `CLOUD_BUFFER` | 1-2 | cloud state 1: buffer |
| `CLOUD_OPAQUE` | 1-2 | cloud state 2: opaque cloud |
| `CLOUD_CIRRUS` | 1-2 | cloud state 3: cirrus |
| `CLOUD_SHADOW` | 3 | cloud shadow |
| `SNOW` | 4 | snow |
| `WATER` | 5 | water |
| `AOD_INT` | 6-7 | aerosol state 1: interpolated |
| `AOD_HIGH` | 6-7 | aerosol state 2: high |
| `AOD_FILL` | 6-7 | aerosol state 3: fill |
| `SUBZERO` | 8 | reflectance below zero |
| `SATURATION` | 9 | saturated |
| `SUN_LOW` | 10 | low sun angle |
| `ILLUMIN_LOW` | 11-12 | illumination state 1: low |
| `ILLUMIN_POOR` | 11-12 | illumination state 2: poor |
| `ILLUMIN_NONE` | 11-12 | illumination state 3: none |
| `SLOPED` | 13 | steep slope |
| `WVP_NONE` | 14 | no water vapour value |

The default is FORCE's: `NODATA CLOUD_OPAQUE CLOUD_BUFFER CLOUD_CIRRUS CLOUD_SHADOW SNOW SUBZERO SATURATION` (`zeit.qc.FORCE_DEFAULT_FLAGS`; the table is `zeit.qc.FORCE_QAI_FLAGS`).

One convention for the four rules, with the classes and bits of the table in [`build_time_series`](#build_time_series): by default `"landsat_c2"` keeps a pixel when the fill, dilated cloud, cloud, shadow, cirrus and snow bits are 0 and the clear bit (6) is 1; `"scl"` keeps every class but 0, 1, 2, 3, 8, 9, 10 and 11 (7, unclassified, stays); `"hls_fmask"` keeps a pixel with bits 0 to 4 at 0 and not 255; `"fmask"` keeps 0 (clear land) and 1 (water) and masks 2 (shadow), 3 (snow), 4 (cloud) and 255 and above. Add `"water"` to `mask` to mask water too.

**Returns** a boolean array or `DataArray` with the input's dims and coordinates.

```python
usable = zeit.qa_mask(cube.sel(band="fmask"), "fmask")
usable = zeit.qa_mask(cube.sel(band="fmask"), "fmask", mask=("cloud", "shadow", "snow", "water"))   # water too
clear = cube.sel(band="nir").where(usable)

usable = zeit.qa_mask(qai, "force")                                       # FORCE's default SCREEN_QAI
usable = zeit.qa_mask(qai, "force", flags="NODATA CLOUD_OPAQUE CLOUD_BUFFER CLOUD_SHADOW WATER")   # a .prm's list
```

The mask of FORCE's noise filter starts from this one: [`screen_noise`](time-series.md#screen_noise).

### `qa_to_fmask` { .api }

<!-- sig: zeit.qc.qa_to_fmask -->
```python
zeit.qc.qa_to_fmask(qa, rule)
```

The Fmask codes of a quality band: `0` clear, `1` water, `2` shadow, `3` snow, `4` cloud, `255` no data, the codes the `qa=` of [`ccdc`](change-detection.md#ccdc) and [`sccd`](change-detection.md#sccd) read. Same rule names as [`qa_mask`](#qa_mask) (and `fmask <= 1` is exactly its mask, except with `"force"`, where the sub-zero and saturation bits have no Fmask code: a `0` or `1` is not always usable). A code counts when it is a number of 0 or more (fractions are cut); NaN, negative values and the raster's NoData are `255`. Exported as `zeit.qa_to_fmask`.

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `qa` | array, `DataArray` or path | required | The quality band (lazy if the `DataArray` is). |
| `rule` | `str` | required | `"fmask"`: the codes as they are (anything but 0-4 and 255 becomes 255). `"landsat_c2"`: QA_PIXEL bit 0 (fill) 255; bits 1 and 3 (dilated cloud, cloud) 4; bit 4 (shadow) 2; bit 5 (snow) 3; bit 7 (water) 1; else 0 (the first that applies, in this order). `"scl"`: Sentinel-2 SCL 4 and 5 are 0, 6 (water) 1, 2 and 3 (shadows) 2, 11 (snow or ice) 3, 7 to 10 (unclassified, clouds, cirrus) 4, the rest 255. `"hls_fmask"`: 255 is 255; bits 1 and 2 (cloud, adjacent) 4; bit 3 (shadow) 2; bit 4 (snow or ice) 3; bit 5 (water) 1; else 0. `"nonzero"`: 0 is 4, any other code 0. |

</div>

**Returns** a `uint8` array or `DataArray` (named `fmask`) with the input's dims and coordinates.

```python
qa = zeit.load_raster("landsat/", band=7, masked=True, pixel=(896, 186))   # QA_PIXEL
segments = zeit.ccdc(bands_cube, qa=zeit.qa_to_fmask(qa, "landsat_c2"), scale="auto")
```

### `qc_sentinel2_scl` { .api }

<!-- sig: zeit.qc.qc_sentinel2_scl -->
```python
zeit.qc.qc_sentinel2_scl(scl, wmin=0.2, wmid=0.5, wmax=1.0)
```

Sentinel-2 L2A Scene Classification Layer: vegetation and bare soil get `wmax`; water and unclassified get `wmid`; shadows, medium- and high-probability cloud, thin cirrus and snow get `wmin`; no data, saturated or defective pixels and codes outside 0-11 get `0`.

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `scl` | array, `DataArray` or path | required | SCL values, any shape. |
| `wmin`, `wmid`, `wmax` | `float` | `0.2`, `0.5`, `1.0` | Weights for bad, doubtful and good observations. |

</div>

### `qc_modis_summary` { .api }

<!-- sig: zeit.qc.qc_modis_summary -->
```python
zeit.qc.qc_modis_summary(qa, wmin=0.2, wmid=0.5, wmax=1.0)
```

MOD13 "SummaryQA" / pixel reliability: `0` good → `wmax`, `1` marginal → `wmid`, `2` snow and `3` cloudy → `wmin`, fill → `0`.

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `qa` | array, `DataArray` or path | required | SummaryQA values, any shape. |
| `wmin`, `wmid`, `wmax` | `float` | `0.2`, `0.5`, `1.0` | Weights for bad, doubtful and good observations. |

</div>

```python
from zeit.qc import qc_modis_summary

weights = qc_modis_summary(qa_cube)          # a DataArray like qa_cube
```

### `qc_modis_state` { .api }

<!-- sig: zeit.qc.qc_modis_state -->
```python
zeit.qc.qc_modis_state(qa, wmin=0.2, wmid=0.5, wmax=1.0)
```

MOD09 500 m 16-bit "State QA": decodes cloud state, cloud shadow, aerosol quantity and snow/ice bits.

<div class="params" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `qa` | array, `DataArray` or path | required | State QA values, any shape. |
| `wmin`, `wmid`, `wmax` | `float` | `0.2`, `0.5`, `1.0` | Weights for bad, doubtful and good observations. |

</div>
