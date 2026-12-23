# FORCE's Time Series Analysis Chain

<p class="lead">FORCE's higher-level time series analysis turns an irregular, cloudy index series into a regular one, summarizes it by year and season, and reads trends and changes from the summaries. Zeit has each step as a function, on any cube, in memory or dask: interpolate, spectral-temporal metrics, folds, trend, change-aftereffect-trend and clear-observation statistics.</p>

<div class="glance" markdown>
<div><span class="k">Answers</span><span class="v">What does this pixel's year look like, is it trending, when did it lose most, and how well was it observed?</span></div>
<div><span class="k">Input</span><span class="v">One index with clouds as NaN: <code>(time, rows, cols)</code>, any spacing</span></div>
<div><span class="k">Output</span><span class="v">A regular series, metrics by period, a trend and a change map, and gap statistics</span></div>
<div><span class="k">Reference</span><span class="v">Ported from FORCE's TSA (Frantz 2019); RBF: Schwieder et al. (2016); STM: Müller et al. (2015); CAT: Hird et al. (2016); CSO: Ernst et al. (2018); polar metrics: Brooks et al. (2020)</span></div>
</div>

## How it works

FORCE's chain, and the Zeit function of each step:

| Step | FORCE | Zeit |
| :--- | :--- | :--- |
| Regular series every N days | TSI (RBF, linear, moving average, harmonic) | [`zeit.interpolate`](../api/preprocessing.md#interpolate) |
| Quality screening of the QAI (`SCREEN_QAI`) | `SCREEN_QAI` | [`zeit.qa_mask(..., "force", flags=)`](../api/data.md#qa_mask) |
| Noise filter of the screening | `ABOVE_NOISE`, `BELOW_NOISE` | [`zeit.screen_noise(above=, below=)`](../api/time-series.md#screen_noise) |
| Reading the ARD datacube, screening and filter in one call | `DIR_LOWER`, `FILE_TILE`, `SENSORS`, `DATE_RANGE`... | [`zeit.load_force_ard`](../api/data.md#load_force_ard) |
| Statistics of the series | STM | [`zeit.temporal_metrics`](../api/time-series.md#temporal_metrics) |
| Statistics by year, quarter, month, week or day | FBY, FBQ, FBM, FBW, FBD | `temporal_metrics(..., by=)` |
| Z-score or centering | STANDARDIZE | [`zeit.standardize`](../api/preprocessing.md#standardize) |
| Linear trend of a fold | TRY, TRQ, TRM, TRW, TRD | [`zeit.linear_trend`](../api/time-series.md#linear_trend) |
| Greatest change, and the trend around it | CAY, CAQ, CAM, CAW, CAD | [`zeit.cat`](../api/time-series.md#cat) |
| Clear observations and the gaps between them | CSO | [`zeit.clear_observations`](../api/time-series.md#clear_observations) |
| Land surface phenology: dates, values, integrals and rates of each season | POL (and TRO, CAO of each metric) | [`zeit.polar_metrics`](../api/time-series.md#polar_metrics) |
| Polar coordinates of each step of the series | PCX, PCY (`OUTPUT_PCT`) | [`zeit.polar_coordinates`](../api/time-series.md#polar_coordinates) |

The folds are the link: the yearly mean of the interpolated series is a short series of its own, and `linear_trend` and `cat` take it along its `year` axis.

## Step by step

### 1. A cloudy NDVI series

The example builds its own data: five years of NDVI every 5 days on a 40 × 40 grid, with a season, a slow greening, noise and 35% of the observations lost to clouds. The 10 first rows lose their vegetation in July 2020.

```python
import numpy as np
import pandas as pd
import xarray as xr
import zeit

rng = np.random.default_rng(1)
dates = pd.date_range("2018-01-01", "2022-12-31", freq="5D")
ny = nx = 40
doy = dates.dayofyear.values[:, None, None]
year = (dates.year.values - 2018)[:, None, None]

ndvi = 0.55 + 0.25 * np.sin(2 * np.pi * (doy - 110) / 365.25) + 0.01 * year
ndvi = ndvi + rng.normal(0, 0.03, (len(dates), ny, nx))
cut = (dates >= "2020-07-01")[:, None, None] & (np.arange(ny)[None, :, None] < 10)
ndvi = np.where(cut, ndvi - 0.3, ndvi)
ndvi[rng.random(ndvi.shape) < 0.35] = np.nan                       # clouds

ndvi = xr.DataArray(ndvi.astype("float32"), dims=("time", "y", "x"), name="ndvi",
                    coords={"time": dates, "y": np.arange(ny), "x": np.arange(nx)})
```

With real data, `ndvi = zeit.load_raster("ndvi_stack.tif")` gives the same thing (and `chunks="auto"` keeps it lazy).

### 2. Interpolate every 16 days

```python
tsi = zeit.interpolate(ndvi, "rbf", step=16)        # (time, y, x): 114 dates, no gaps
```

The RBF ensemble (Gaussian kernels of 8, 16 and 32 days) fills the gaps from the observations around each date. The grid is FORCE's: from the first date, every 16 days, up to the last. The other methods are `"linear"`, `"moving"` and `"harmonic"`; the harmonic can be fit to part of the series and predict the rest (`fit=("2018-01-01", "2019-12-31")`), the near-real-time mode.

### 3. Spectral-temporal metrics and folds

```python
stm = zeit.temporal_metrics(tsi, ["p10", "median", "p90", "std"])  # (metric, y, x)
yearly = zeit.temporal_metrics(tsi, ["mean"], by="year")           # (metric, year, y, x)
```

`by` takes `"year"`, `"quarter"`, `"month"`, `"week"` or `"doy"`. `skew`, `kurtosis`, `iqr`, `range` and `count` are metrics too. To compare each year with the others, `zeit.standardize(yearly, dim="year")`.

### 4. Trend and change over the yearly folds

```python
trend = zeit.linear_trend(yearly)                   # Dataset: slope, sig, rsq, ...
greening = trend.sig == 1
browning = trend.sig == -1

change = zeit.cat(yearly, penalty=True)             # Dataset: change, change_time, after_slope, ...
change.change_time.isel(y=0, x=0).item()            # 2020.0: the year of the greatest loss
```

`slope` is NDVI per year, because the series has one value per year. `sig` is `1`, `-1` or `0` at 95% (`conf=`). `cat` finds the greatest loss between consecutive years, then fits the trend to the whole series (`total_*`), before the loss (`before_*`) and from it on (`after_*`): a recovery shows as a positive `after_slope`. With `penalty=True`, a dip the series recovers from next year counts for less.

### 5. How well was it observed?

```python
cso = zeit.clear_observations(ndvi, months=3, metrics=["count", "max"])    # (metric, window, y, x)
cso.sel(metric="count").mean(("y", "x"))            # clear observations per quarter
cso.sel(metric="max").mean(("y", "x"))              # the longest gap, in days
```

Each window is a quarter; the gaps run from the window's start to the first clear observation, between them, and from the last to the window's end. A cube of booleans (`ndvi.notnull()`) works too. Low counts and long gaps tell where the interpolation, and the metrics built on it, are least reliable.

### 6. Polar phenology metrics, and the trend of the start of the season

```python
pol = zeit.polar_metrics(tsi, ["DSS", "DES", "VPS", "IGS"])   # (metric, year, y, x)
pol.sel(metric="DSS").mean(("y", "x"))                       # day of the year each season starts
sos = zeit.linear_trend(pol.sel(metric="DSS"))               # days per year: slope, sig, ...
```

Each date of the interpolated series is a vector (the NDVI as the radius, the day of the year as the angle); the mean vector gives the time of least activity, which starts the phenological year, and the values accumulated along each season give its start (`DSS`, 20% of the total), middle and end (`DES`, 80%). `metrics` takes any of the [39 FORCE names](../api/time-series.md#polar_metrics): dates, lengths, values, amplitudes, integrals and rates. With 5 years of data there are 4 seasons, so one year at an end of the series is `NaN` (here 2022, which has no complete season). The result has a `year` axis, so `linear_trend` and `cat` take one metric along it directly: `sos.slope` is the change of the start of the season in days per year (a positive slope is a later start), and with so few seasons `sos.sig` should be read before the slope. The series must be regular, which is what `interpolate(..., step=16)` gives.

The points themselves, FORCE's `OUTPUT_PCT`, are [`zeit.polar_coordinates(tsi)`](../api/time-series.md#polar_coordinates): `(component, time, y, x)` with the `x` (PCX) and `y` (PCY) of every step, `value * cos(r)` and `value * sin(r)` with `r` the day of the year as an angle. FORCE writes them truncated to int16 (`np.trunc(pct).astype("int16")`).

!!! tip "Save the maps"
    The results are `DataArray`s and `Dataset`s on the cube's grid: `zeit.save_raster(trend, "results/trend")` writes one GeoTIFF per variable, and `zeit.save_raster(stm, ...)` one per metric.

## The noise filter (`ABOVE_NOISE` / `BELOW_NOISE`)

FORCE screens its input twice before any index: the QAI masks cloud, shadow, snow and the rest, then a noise filter on the shortest wavelength band it loaded drops the outliers the QAI missed and brings back observations it masked that fit the series. [`screen_noise`](../api/time-series.md#screen_noise) is that filter. The order matters:

```python
# 1. the screening of the QAI (FORCE's default SCREEN_QAI; flags= takes the list of a .prm)
valid = zeit.qa_mask(qai, "force")
# valid = zeit.qa_mask(qai, "force", flags="NODATA CLOUD_OPAQUE CLOUD_BUFFER CLOUD_SHADOW SNOW")

# 2. the filter, on the RAW band (BOA, x 10000), not yet masked; FORCE reads the shortest
#    wavelength among the bands its indices use: red for NDVI alone, blue with EVI or the TC
keep = zeit.screen_noise(boa, valid, band="red")      # ABOVE_NOISE = 3, BELOW_NOISE = 1
# keep = zeit.screen_noise(refl, valid, scale=10000)  # a 0-1 float cube

# 3. only now the index, NaN where the mask says, then the series steps
ndvi = zeit.compute_indices(boa / 10000, ["NDVI"]).sel(band="NDVI")
tss = ndvi.where(keep)                                   # FORCE's TSS
tsi = zeit.interpolate(tss, "rbf", step=16, calendar="force")   # TSI, on FORCE's calendar
fby = zeit.temporal_metrics(tsi, ["mean", "max"], by="year")   # FBY
```

- **The value under the mask must reach the filter.** It also restores observations the QAI masked, so a cube already set to NaN under the mask (`cube.where(valid)`) restores nothing: NaN is no-data.
- **`arithmetic="force"`** (default) is FORCE's own: int16 values, integer days, an integer division for the slope between the neighbours, and `(D - E) / 2` where both fall on the same day (a slip of FORCE's, kept). `"float"` computes the slope in floating point and uses the mean `(D + E) / 2` for the same day; the two differ over long gaps and for observations on the same day.
- **`scale=10000`** takes a 0-1 reflectance cube to FORCE's scale. The thresholds 3 and 1 are FORCE's, tuned on its reflectance (int16, times 10000), so they mean little on a 0-1 cube without it.
- With `above=0, below=0` the mask comes back as it is.

| `.prm` parameter | Zeit |
| :--- | :--- |
| `SCREEN_QAI` | `qa_mask(qai, "force", flags=)`, or `load_raster(..., qa=, qa_rule="force", qa_flags=)`, or `load_force_ard(..., flags=)` |
| `ABOVE_NOISE`, `BELOW_NOISE` | `screen_noise(..., above=, below=)`, or `load_force_ard(..., above_noise=, below_noise=)` |

### With FORCE's ARD, reading and filter are one call

When the input is the datacube FORCE's Level 2 writes (`datacube-definition.prj` and `X0069_Y0042/<date>_LEVEL2_<SENSOR>_BOA.tif` with its `_QAI.tif`), [`load_force_ard`](../api/data.md#load_force_ard) reads the files as FORCE lists them and runs the three steps above in FORCE's order, lazily, on a mosaic of the tiles:

```python
cube = zeit.load_force_ard("level2", tiles="tiles.til", sensors=["SEN2A", "SEN2B"],
                           bands=["RED", "NIR"], above_noise=3, below_noise=1)   # (time, band, y, x), NaN where masked
ndvi = zeit.compute_indices(cube / 10000, ["NDVI"]).sel(band="NDVI")
tsi = zeit.interpolate(ndvi, "rbf", step=16, calendar="force")
```

The result is equal, value for value, to calling `qa_mask`, `screen_noise` and `.where(keep)` by hand on the same files. **Which band the filter reads follows `bands`**, as in FORCE: the shortest wavelength of the bands loaded (red for `bands=["RED", "NIR"]`, which is `INDEX = NDVI`; blue when `bands=None` or `EVI`); `noise_band="RED"` chooses it. Two sensors on one day (Sentinel-2A and 2B) stay two observations, as in FORCE.

**Sentinel-1.** A `.prm` with radar `SENSORS` (`S1AID`, `S1BID`...), `PRODUCT_TYPE_MAIN = SIG`, `PRODUCT_TYPE_QUALITY = NULL` and `INDEX` among `VV`, `VH`, `HH`, `HV` runs with `zeit.force_tsa` too. There is no QAI: an observation is dropped where any band the indices use is no data. The values are those of the files (FORCE defines no scale for them). Without `TARGET_SENSOR`, one sensor is its own target and several are `FULLP` (`VVVHP` if it is one of them). The TSS equals `force-higher-level`'s on a synthetic cube ([the comparison](../benchmarks/vs-originals.md#force-tsa)).

| `.prm` parameter | `load_force_ard` |
| :--- | :--- |
| `DIR_LOWER` | `root` |
| `FILE_TILE` | `tiles="tiles.til"` (or a list of `"X0069_Y0042"`) |
| `X_TILE_RANGE`, `Y_TILE_RANGE` | `x_tiles=(x0, x1)`, `y_tiles=(y0, y1)`, or `tiles=((x0, x1), (y0, y1))` |
| `SENSORS` | `sensors=["SEN2A", "SEN2B"]` |
| `DATE_RANGE` | `start=`, `end=` |
| `DOY_RANGE` | `doy=(first, last)`; across the new year when `first > last` |
| `DATE_IGNORE_LANDSAT_7` | `ignore_landsat7_after=` |
| `INDEX` (the bands it needs) | `bands=` and the band the filter reads |
| `SCREEN_QAI`, `ABOVE_NOISE`, `BELOW_NOISE` | `flags=`, `above_noise=`, `below_noise=` |

## Writing FORCE's file names

[`save_force_tsa`](../api/data.md#save_force_tsa) writes what Zeit computed as FORCE's higher-level TSA does: one folder per tile of the datacube, `<DATE1>-<DATE2>_<DOY1>-<DOY2>_HL_TSA_<TARGET>_<INDEX>_<PRODUCT>.tif`, int16 truncated as C's `(short)` with no data -9999, FORCE's band descriptions and metadata and its ZSTD tiles, and `datacube-definition.prj` in the root. The scripts and tools that read FORCE's output read these.

```python
cube = zeit.load_force_ard("level2", tiles="tiles.til", sensors=["SEN2A", "SEN2B"], bands=["RED", "NIR"],
                           above_noise=3, below_noise=1)
ndvi = zeit.compute_indices(cube / 10000, ["NDVI"]).sel(band="NDVI") * 10000     # FORCE's scale
tsi = zeit.interpolate(ndvi, "rbf", step=16, calendar="force")
fby = zeit.temporal_metrics(tsi, ["mean"], by="year")

for product, name in ((ndvi, "TSS"), (tsi, "TSI")):
    zeit.save_force_tsa(product, "higher", name=name, index="NDVI", grid=cube, date_range=("2018-01-01", "2022-12-31"))
zeit.save_force_tsa(fby, "higher", index="NDVI", grid=cube, metric="mean", date_range=("2018-01-01", "2022-12-31"))
zeit.save_force_tsa(zeit.linear_trend(fby.sel(metric="mean")), "higher", name="TRY", index="NDVI", grid=cube,
                    date_range=("2018-01-01", "2022-12-31"))
```

`grid=cube` carries the datacube grid and the sensors (the file's `<TARGET>`: `SEN2L` for Sentinel-2A and 2B, `LNDLG` for several Landsat; `target=` sets it) because most Zeit functions drop the cube's `attrs`.

| FORCE output | Zeit | `name` |
| :--- | :--- | :--- |
| `OUTPUT_TSS`, `OUTPUT_NRT` | the index of `load_force_ard` | `TSS`, `NRT` |
| `OUTPUT_TSI` | `interpolate` | `TSI` |
| `OUTPUT_STM` | `temporal_metrics` | `STM` |
| `OUTPUT_FBY` ... `OUTPUT_FBD` | `temporal_metrics(by="year" ...)` | `FBY`, `FBQ`, `FBM`, `FBW`, `FBD` |
| `OUTPUT_TRY` ... `OUTPUT_TRD` | `linear_trend` of a fold | `TRY`, `TRQ`, `TRM`, `TRW`, `TRD` |
| `OUTPUT_CAY` ... `OUTPUT_CAD` | `cat` of a fold | `CAY`, `CAQ`, `CAM`, `CAW`, `CAD` |
| `OUTPUT_POL` | `polar_metrics` | `POL` (a file per metric) |
| `OUTPUT_TRO`, `OUTPUT_CAO` | `linear_trend`, `cat` of a polar metric | `TRO`, `CAO` |
| `OUTPUT_PCT` | `polar_coordinates` | `PCX`, `PCY` |

**FORCE's calendar.** FORCE counts 365 days a year: 29 February and 1 March are the same day, and its 16-day grid steps over that calendar. `zeit.interpolate(step=16)` steps in real days by default, so from the first 29 February its dates and values are not FORCE's (on the Sentinel-2A comparison cube only 50 of 114 dates coincide, and the 64 after 29 February 2020 are 2.6% equal). To reproduce FORCE's TSI use `zeit.interpolate(ndvi, "rbf", step=16, calendar="force")`: the observations and the grid are counted in FORCE's days and the dates are the ones FORCE writes (never a 29 February), 114 of 114 dates and every value equal or within 1 (the RBF's rounding). The result is marked `calendar="force"` in its `attrs`, and `zeit.polar_metrics` and `zeit.polar_coordinates` read it from there (their `calendar=` argument says it when the attribute is lost, e.g. after going through numpy): the steps of that TSI are regular in FORCE's days, not in real days. `temporal_metrics(by=...)` needs no argument: it already counts the day of the year, the week and the month as FORCE does (29 February is day 60).

## From a FORCE `.prm` to Zeit

A `++PARAM_TSA_START++` parameter file runs as it is, tile by tile, with the names FORCE gives its files:

```python
report = zeit.force_tsa("tsa.prm", n_jobs=8)        # DIR_LOWER is read, DIR_HIGHER is written
print(report)                                        # tiles done, skipped, empty and failed; the files; the seconds
```

```bash
zeit force-tsa tsa.prm --jobs 8                      # the same; the exit code is 1 when a tile failed
zeit force-tsa tsa.prm --dry-run                     # what it would do, and write nothing
zeit force-tsa tsa.prm --tiles X0069_Y0042 --overwrite
```

What `zeit.force_tsa` does is what this page describes, in the order of FORCE's `tsa-hl.c`, with the public functions: [`load_force_ard`](../api/data.md#load_force_ard) (the tile, the quality screening, the noise filter), the index of `INDEX` (the 16-bit arithmetic of FORCE's `index-compute-hl.c`: `zeit.force_index`), [`interpolate`](../api/preprocessing.md#interpolate) with `calendar="force"`, [`temporal_metrics`](../api/time-series.md#temporal_metrics), [`linear_trend`](../api/time-series.md#linear_trend), [`cat`](../api/time-series.md#cat), [`polar_metrics`](../api/time-series.md#polar_metrics), [`polar_coordinates`](../api/time-series.md#polar_coordinates) and [`standardize`](../api/preprocessing.md#standardize), and [`save_force_tsa`](../api/data.md#save_force_tsa) for the files. The file is read and checked first (`zeit.read_force_prm`, `zeit.plan_force_tsa`): a parameter Zeit cannot run is refused **by name, all at once, before a file is written**. `dry_run=True` prints the plan: the call chain of a tile and the files, for example `INTERPOLATE = RBF` with the folds of the mean:

```text
cube = zeit.load_force_ard(root='ard', sensors=['SEN2A'], start='2018-01-01', end='2022-12-31', doy=(1, 365), bands=['RED', 'NIR'], ..., tiles=[tile])
  Index NDVI: (NIR - RED) / (NIR + RED) x 10000, no data where the sum is 0 or |value| > 1 (index_differenced)
    tss = force_index(cube, name='NDVI', kind='differenced', bands=['NIR', 'RED'])   # cast to int16 as FORCE stores it
    zeit.save_force_tsa(tss, root='higher', name='TSS', index='NDVI', ..., tiles=[tile])
    tsi = zeit.interpolate(tss, method='rbf', step=16, start='2018-01-01', end='2022-12-31', calendar='force', sigma=[8.0, 16.0, 32.0], cutoff=0.95)
    fold_year = zeit.temporal_metrics(tsi, metrics=['mean'], by='year', nodata=None)
    zeit.save_force_tsa(fold_year, root='higher', name='FBY', index='NDVI', ..., metric='mean')
    ...
    -> 6 files per tile: TSS, FBY, FBQ, FBM, FBW, FBD
```

**Blocks.** A tile is not held in memory: the reader is lazy, and each product is computed on a window of rows and columns (a block: `CHUNK_SIZE`, rounded up to the 256 pixels of the files, and made smaller until it fits the memory, `max_memory=` or a third of what is free up to 4 GiB) and written to its window of the file. The files are written under `<name>.part` and renamed when the tile is complete, so that a file with FORCE's name is never half-written. **A tile that failed leaves nothing** (no `.part`, no marker) and does not stop the others (`READ_ERROR_PRIMARY = STOP` does). A finished tile has a marker (`.zeit-force-tsa-<hash of the parameters>.json`) next to its files: a second run skips it, `overwrite=True` redoes it, and files of a tile that this parameter file did not finish are never replaced unless `overwrite=True`.

**Folds and the periods.** FORCE writes the periods `DOY_RANGE` covers (a month, a quarter, a week or a day that has none of its days in the range is not written; `min > max` wraps the year) and one year for each year of `DATE_RANGE`; the executor writes exactly those. A period with no observation is no data, and `NUM` is 0 there as FORCE writes it. A period with one value has a standard deviation, skewness and kurtosis of 0/0, which FORCE writes as 0; the executor writes 0 there too (the plain `temporal_metrics` gives `NaN`).

**`INTERPOLATE = NONE`.** FORCE copies the series into the TSI (`interpolate_none`): the TSI is the TSS, with the band names a TSI has (`YYYYMMDD`, no sensor).

**The 16 bits.** FORCE keeps the index, the TSI and the folds as 16-bit integers, and what is computed from them (the folds from the TSI, the trends from the folds, the polar metrics from the TSI, the trend of those from the metrics) reads the integers, truncated toward zero. The executor does the same: every one of those steps is cut to 16 bits before the next one reads it, and the trends read the polar metrics as FORCE does, the dates in continuous days.

**Files of an older FORCE.** A `.prm` written for a FORCE before 3.11 usually lacks keys that 3.11 added, and FORCE 3.11 refuses it ("parameter X was not set"). Zeit reads it, gives the missing keys FORCE's template defaults and lists them in a warning; the keys of the older FORCE (`LSP`, `BLOCK_SIZE`, ...) are accepted while they ask for no product. Five such files of a real project run this way and give FORCE's products ([the comparison](../benchmarks/vs-originals.md#the-executor-against-force-higher-level)).

### What each parameter does

`runs`: Zeit runs it. `refused`: the file is not run and the error names the key (only when it is set to something that matters: `ADAPTIVE_RANGE = FALSE` is not refused). `ignored`: read, checked and without effect on the products. The table is the one of `zeit.force_prm.parameter_table()`.

| Key | Zeit | FORCE's default | What Zeit does |
| :--- | :--- | :--- | :--- |
| `DIR_LOWER` | runs | (required) | root of zeit.load_force_ard (the ARD datacube) |
| `DIR_HIGHER` | runs | (required) | root of zeit.save_force_tsa (created if needed) |
| `DIR_PROVENANCE` | ignored | `NULL` | FORCE writes the list of the input files there; Zeit writes no provenance file |
| `DIR_MASK` | refused | `NULL` | the analysis mask (a binary raster per tile) is not applied |
| `BASE_MASK` | refused | `NULL` | the analysis mask is not applied (only read with DIR_MASK) |
| `READ_ERROR_MASK` | ignored | `SKIP` | only about the analysis mask (DIR_MASK), which Zeit refuses |
| `OUTPUT_FORMAT` | runs | `GTiff` | save_force_tsa writes FORCE's GTiff (ZSTD, predictor 2, BigTIFF, 256 x 256 blocks) |
| `FILE_OUTPUT_OPTIONS` | ignored | `NULL` | GDAL options file, only read with OUTPUT_FORMAT = CUSTOM, which Zeit refuses |
| `OUTPUT_INITIALIZE` | ignored | `TRUE` | FORCE pre-fills sparse outputs; Zeit writes each whole file |
| `OUTPUT_EXPLODE` | refused | `FALSE` | one file per band is not written (save_force_tsa writes the multi-band files) |
| `OUTPUT_SUBFOLDERS` | runs | `FALSE` | save_force_tsa(subfolders=) |
| `FAIL_IF_EMPTY` | runs | `FALSE` | a tile that reads no observation is an error instead of a warning (the executor) |
| `NTHREAD_READ` | ignored | `8` | Zeit reads through dask under the threads of n_jobs |
| `NTHREAD_COMPUTE` | runs | `22` | an upper bound of n_jobs: the executor uses min(n_jobs, NTHREAD_COMPUTE) and Zeit's thread cap applies |
| `NTHREAD_WRITE` | ignored | `4` | save_force_tsa writes tile by tile under n_jobs |
| `STREAMING` | ignored | `TRUE` | FORCE's read/compute/write overlap; the executor schedules its own |
| `PRETTY_PROGRESS` | ignored | `TRUE` | how FORCE prints its progress |
| `X_TILE_RANGE` | runs | `0 0` | x_tiles= of load_force_ard (with FILE_TILE the tiles must pass both) |
| `Y_TILE_RANGE` | runs | `0 0` | y_tiles= of load_force_ard |
| `FILE_TILE` | runs | `NULL` | tiles= of load_force_ard (the .til allow-list) |
| `CHUNK_SIZE` | runs | `NULL` | the executor's block size (only memory: the results do not depend on it) |
| `RESOLUTION` | runs | `10.0` | must be the pixel size of the ARD (checked when it runs); FORCE would resample (nearest) |
| `REDUCE_PSF` | refused | `FALSE` | the point-spread-function degradation of finer data to RESOLUTION is not implemented |
| `USE_L2_IMPROPHE` | refused | `FALSE` | the ImproPhe-enhanced Level 2 products are not read |
| `SENSORS` | runs | (required) | sensors= of load_force_ard (sensors of FORCE's sensors.json, optical or radar, not both) |
| `TARGET_SENSOR` | runs | `NULL` | target= of save_force_tsa (the <TARGET> of the file names); derived from SENSORS when missing |
| `PRODUCT_TYPE_MAIN` | runs | `BOA` | product= of load_force_ard (the files with this in their names; radar ARD is SIG) |
| `PRODUCT_TYPE_QUALITY` | runs | `QAI` | quality= of load_force_ard (NULL: no quality file, only the no data of the files) |
| `READ_ERROR_PRIMARY` | runs | `SKIP` | SKIP: a tile that fails is reported and the batch goes on; STOP: the batch stops |
| `SPECTRAL_ADJUST` | runs | `FALSE` | zeit.spectral_adjust after the filters, as FORCE |
| `SCREEN_QAI` | runs | `NODATA CLOUD_OPAQUE CLOUD_BUFFER CLOUD_CIRRUS CLOUD_SHADOW SNOW SUBZERO SATURATION` | flags= of load_force_ard (zeit.qa_mask(..., 'force', flags=)) |
| `ABOVE_NOISE` | runs | `0.0` | above_noise= of load_force_ard (zeit.screen_noise) |
| `BELOW_NOISE` | runs | `0.0` | below_noise= of load_force_ard (zeit.screen_noise) |
| `DATE_RANGE` | runs | (required) | start=/end= of load_force_ard; start/end of the TSI grid; the file names |
| `DOY_RANGE` | runs | `1 365` | doy= of load_force_ard; the file names |
| `DATE_IGNORE_LANDSAT_7` | runs | `2099-12-31` | ignore_landsat7_after= of load_force_ard |
| `INDEX` | runs | (required) | the index of FORCE's indices.json (INDEX_TABLE) or a band of the sensors; one chain per index |
| `STANDARDIZE_TSS` | runs | `NONE` | zeit.standardize of the written TSS |
| `OUTPUT_TSS` | runs | `FALSE` | TSS of save_force_tsa |
| `FILE_ENDMEM` | refused | `NULL` | FORCE's SMA (an endmember file, shade normalization) is not reproduced; INDEX = SMA is refused |
| `SMA_SUM_TO_ONE` | refused | `TRUE` | SMA is not reproduced |
| `SMA_NON_NEG` | refused | `TRUE` | SMA is not reproduced |
| `SMA_SHD_NORM` | refused | `TRUE` | SMA is not reproduced |
| `SMA_ENDMEMBER` | refused | `1` | SMA is not reproduced |
| `OUTPUT_RMS` | refused | `FALSE` | SMA is not reproduced |
| `INTERPOLATE` | runs | `NONE` | zeit.interpolate(method=, calendar='force'); NONE: the TSI is the TSS |
| `MOVING_MAX` | runs | `16` | window= of interpolate (INTERPOLATE = MOVING) |
| `RBF_SIGMA` | runs | `8 16 32` | sigma= of interpolate (INTERPOLATE = RBF; Zeit needs them increasing) |
| `RBF_CUTOFF` | runs | `0.95` | cutoff= of interpolate (Zeit needs it above 0) |
| `HARMONIC_TREND` | runs | `TRUE` | trend= of interpolate (INTERPOLATE = HARMONIC) |
| `HARMONIC_MODES` | runs | `3` | modes= of interpolate (INTERPOLATE = HARMONIC) |
| `HARMONIC_FIT_RANGE` | runs | `2015-01-01 2017-12-31` | fit= of interpolate; where the NRT starts |
| `OUTPUT_NRT` | runs | `FALSE` | NRT of save_force_tsa: the TSS minus the harmonic prediction after the fit range |
| `INT_DAY` | runs | `16` | step= of interpolate |
| `STANDARDIZE_TSI` | runs | `NONE` | zeit.standardize of the written TSI |
| `OUTPUT_TSI` | runs | `FALSE` | TSI of save_force_tsa |
| `FILE_PYTHON` | refused | `NULL` | Python user-defined functions are not run (refused with OUTPUT_PYP = TRUE; FORCE itself ignores the file otherwise, with a warning) |
| `PYTHON_TYPE` | refused | `PIXEL` | Python user-defined functions are not run |
| `OUTPUT_PYP` | refused | `FALSE` | Python user-defined functions are not run |
| `FILE_RSTATS` | refused | `NULL` | R user-defined functions are not run (refused with OUTPUT_RSP = TRUE; FORCE itself ignores the file otherwise, with a warning) |
| `RSTATS_TYPE` | refused | `PIXEL` | R user-defined functions are not run |
| `OUTPUT_RSP` | refused | `FALSE` | R user-defined functions are not run |
| `OUTPUT_STM` | runs | `FALSE` | STM of save_force_tsa |
| `STM` | runs | `Q25 Q50 Q75 AVG STD` | metrics= of temporal_metrics, in this order |
| `FOLD_TYPE` | runs | `AVG` | the statistic of temporal_metrics(by=) (trend and change of SKW or KRT folds are refused) |
| `STANDARDIZE_FOLD` | runs | `NONE` | zeit.standardize of the written folds |
| `OUTPUT_FBY` | runs | `FALSE` | FBY of save_force_tsa (temporal_metrics by period of the TSI) |
| `OUTPUT_FBQ` | runs | `FALSE` | FBQ of save_force_tsa (temporal_metrics by period of the TSI) |
| `OUTPUT_FBM` | runs | `FALSE` | FBM of save_force_tsa (temporal_metrics by period of the TSI) |
| `OUTPUT_FBW` | runs | `FALSE` | FBW of save_force_tsa (temporal_metrics by period of the TSI) |
| `OUTPUT_FBD` | runs | `FALSE` | FBD of save_force_tsa (temporal_metrics by period of the TSI) |
| `OUTPUT_TRY` | runs | `FALSE` | TRY of save_force_tsa (zeit.linear_trend of the fold) |
| `OUTPUT_TRQ` | runs | `FALSE` | TRQ of save_force_tsa (zeit.linear_trend of the fold) |
| `OUTPUT_TRM` | runs | `FALSE` | TRM of save_force_tsa (zeit.linear_trend of the fold) |
| `OUTPUT_TRW` | runs | `FALSE` | TRW of save_force_tsa (zeit.linear_trend of the fold) |
| `OUTPUT_TRD` | runs | `FALSE` | TRD of save_force_tsa (zeit.linear_trend of the fold) |
| `OUTPUT_CAY` | runs | `FALSE` | CAY of save_force_tsa (zeit.cat of the fold) |
| `OUTPUT_CAQ` | runs | `FALSE` | CAQ of save_force_tsa (zeit.cat of the fold) |
| `OUTPUT_CAM` | runs | `FALSE` | CAM of save_force_tsa (zeit.cat of the fold) |
| `OUTPUT_CAW` | runs | `FALSE` | CAW of save_force_tsa (zeit.cat of the fold) |
| `OUTPUT_CAD` | runs | `FALSE` | CAD of save_force_tsa (zeit.cat of the fold) |
| `POL_START_THRESHOLD` | runs | `0.2` | start= of polar_metrics |
| `POL_MID_THRESHOLD` | runs | `0.5` | mid= of polar_metrics |
| `POL_END_THRESHOLD` | runs | `0.8` | end= of polar_metrics |
| `POL_ADAPTIVE` | runs | `TRUE` | adaptive= of polar_metrics |
| `POL` | runs | `VSS VPS VES VSA RMR IGS` | metrics= of polar_metrics |
| `STANDARDIZE_POL` | ignored | `NONE` | FORCE 3.11.00 reads it and never uses it (standardize-hl.c standardizes TSS, TSI and the folds only); Zeit does the same |
| `OUTPUT_PCT` | runs | `FALSE` | PCX and PCY of save_force_tsa (zeit.polar_coordinates) |
| `OUTPUT_POL` | runs | `FALSE` | <METRIC>-POL of save_force_tsa |
| `OUTPUT_TRO` | runs | `FALSE` | <METRIC>-TRO of save_force_tsa (zeit.linear_trend of each polar metric) |
| `OUTPUT_CAO` | runs | `FALSE` | <METRIC>-CAO of save_force_tsa (zeit.cat of each polar metric) |
| `TREND_TAIL` | runs | `TWO` | tail= of linear_trend and cat |
| `TREND_CONF` | runs | `0.95` | conf= of linear_trend and cat (Zeit needs it between 0 and 1, exclusive) |
| `CHANGE_PENALTY` | runs | `FALSE` | penalty= of cat |
| `ADAPTIVE_RANGE` | refused | `FALSE` | the per-pixel adaptive date range is not implemented |
| `DIR_ADAPTIVE_RANGE` | refused | `NULL` | the adaptive date range is not implemented |
| `BASE_ADAPTIVE_RANGE` | refused | `NULL NULL` | the adaptive date range is not implemented |
| `ADAPTIVE_RANGE_NODATA` | refused | `-9999` | the adaptive date range is not implemented |
| `ADAPTIVE_START` | refused | `736571` | the adaptive date range is not implemented |
| `READ_ERROR_SECONDARY` | ignored | `SKIP` | only about the secondary input of the adaptive date range |
| `BLOCK_SIZE` | old key |  | a key of FORCE before 3.11, not in 3.11.00: accepted while no LSP product is asked for |
| `LSP` | old key |  | a key of FORCE before 3.11, not in 3.11.00: accepted while no LSP product is asked for |
| `LSP_DOY_PREV_YEAR` | old key |  | a key of FORCE before 3.11, not in 3.11.00: accepted while no LSP product is asked for |
| `LSP_DOY_NEXT_YEAR` | old key |  | a key of FORCE before 3.11, not in 3.11.00: accepted while no LSP product is asked for |
| `LSP_HEMISPHERE` | old key |  | a key of FORCE before 3.11, not in 3.11.00: accepted while no LSP product is asked for |
| `LSP_N_SEGMENT` | old key |  | a key of FORCE before 3.11, not in 3.11.00: accepted while no LSP product is asked for |
| `LSP_AMP_THRESHOLD` | old key |  | a key of FORCE before 3.11, not in 3.11.00: accepted while no LSP product is asked for |
| `LSP_MIN_VALUE` | old key |  | a key of FORCE before 3.11, not in 3.11.00: accepted while no LSP product is asked for |
| `LSP_MIN_AMPLITUDE` | old key |  | a key of FORCE before 3.11, not in 3.11.00: accepted while no LSP product is asked for |
| `STANDARDIZE_LSP` | old key |  | a key of FORCE before 3.11, not in 3.11.00: accepted while no LSP product is asked for |
| `OUTPUT_LSP` | old key |  | a key of FORCE before 3.11: FALSE is accepted, TRUE is refused |
| `OUTPUT_SPL` | old key |  | a key of FORCE before 3.11: FALSE is accepted, TRUE is refused |
| `OUTPUT_TRP` | old key |  | a key of FORCE before 3.11: FALSE is accepted, TRUE is refused |
| `OUTPUT_CAP` | old key |  | a key of FORCE before 3.11: FALSE is accepted, TRUE is refused |

### What is refused and why

The analysis mask (`DIR_MASK`), `OUTPUT_EXPLODE`, formats other than `GTiff`, `REDUCE_PSF`, `USE_L2_IMPROPHE`, products other than `BOA` and `QAI`, the spectral mixture analysis (`INDEX = SMA`, `OUTPUT_RMS`), the Python and R user-defined functions (when an output of them is asked), the adaptive date range, the indices of FORCE's table that Zeit has not validated against it (`ARVI`, `SARVI`, `EVI2`, the kernelized, continuum-removal, red-edge and ratio ones), an `RBF_SIGMA` Zeit's interpolation does not take (it needs them increasing) or an `RBF_CUTOFF` of 0, a `TREND_CONF` outside 0 and 1, the trend and change of a skewness or kurtosis fold, and `SPECTRAL_ADJUST` with Sentinel-2 and Landsat or MODIS together (FORCE keeps the union of their bands). A file FORCE itself would refuse (a sensor it does not know, a range that is not a range) is an error of the same kind. Each is refused with the key and the reason, **never run as something else**.

### Known differences

The executor's products are the public functions' results, and the differences from FORCE's files are the ones of those functions above; `benchmarks/vs_originals/force_tsa_run.py` runs the files of the benchmark folders (FORCE's own `.prm`) and compares each of FORCE's files with Zeit's ([the result](../benchmarks/vs-originals.md#the-executor-against-force-higher-level)):

- the tail of the RBF is within 1 of FORCE's TSI in about 0.01% of the values, and what multiplies a TSI value (the z-score of a series with a small standard deviation, the skewness and kurtosis times 1000) shows it as a few larger differences; in the 1-2% of the pixels where a TSI band differs by 1, a polar metric can cross its threshold a step apart, and its trend and change follow;
- where FORCE finds no season it writes 0 in every polar metric, Zeit no data, and FORCE's trend and change of the polar metrics fit over those zeros;
- the change with `CHANGE_PENALTY = TRUE` picks another step where Zeit's corrected comparison does (by design);
- the polar metrics: `DPV` without `POL_ADAPTIVE` is 0 (FORCE writes `-DPY`, and the trend and change read that as FORCE does), a series that does not start on 1 January has seasons FORCE does not find, and the change of the nine polar dates is in continuous days, which FORCE rescales in the bands the table of [Writing FORCE's file names](#writing-forces-file-names) lists.

## Differences from FORCE

- **Floats, not int16.** FORCE scales its outputs by 10000 and rounds; Zeit returns floats (`rsq` from 0 to 1, `kurtosis` as is). Rounded, the values equal FORCE's to within 1 in all the comparisons below.
- **Student's t is exact.** FORCE iterates Hill's approximation for the critical value of the trend's test; Zeit tables the exact quantile.
- **The CAT penalty is corrected.** FORCE compares a candidate's penalized drop with the best one's unpenalized drop; Zeit compares penalized with penalized.
- **CSO over k intervals, and the last window.** FORCE mixes the number of observations with the number of intervals in its standard deviation, skewness, kurtosis and quantiles, and drops the last window when it starts in the month the range ends in; Zeit takes every statistic over the same intervals and keeps the window.
- **Constant series.** `skew` and `kurtosis` are NaN where FORCE leaves them undefined.
- **Polar metrics.** The dates count from 1 January of each season's year (FORCE counts continuous days from the first year's), so a trend along `year` is the change per year; what FORCE leaves undefined and writes as 0 (a season whose total is zero) is `NaN`; `DPV` is 0 without `adaptive`, where FORCE writes `-DPY`.
- **A harmonic pixel that does not converge.** The robust fit can cycle without settling; such a pixel is left out of the comparison with FORCE.

??? info "Validation"
    Against FORCE 3.11.00 on 10,000 pixels, the metrics, folds, standardization, linear and moving interpolation and the harmonic fit to part of the series are equal; the RBF and the full harmonic are within 1 of FORCE's int16, and the 39 polar metrics are equal. The mask of `screen_noise` (`arithmetic="force"`) equals the C of FORCE 3.11.00 in 20000 of 20000 series. See [Against the Original Implementations](../benchmarks/vs-originals.md#force-tsa).

## References

- Frantz, D. (2019). FORCE—Landsat + Sentinel-2 Analysis Ready Data and Beyond. *Remote Sensing*, 11, 1124. [doi:10.3390/rs11091124](https://doi.org/10.3390/rs11091124)
- Schwieder, M., Leitão, P. J., da Cunha Bustamante, M. M., Ferreira, L. G., Rabe, A., & Hostert, P. (2016). Mapping Brazilian savanna vegetation gradients with Landsat time series. *International Journal of Applied Earth Observation and Geoinformation*, 52, 361-370.
- Zhu, Z., Woodcock, C. E., Holden, C., & Yang, Z. (2015). Generating synthetic Landsat images based on all available Landsat data: Predicting Landsat surface reflectance at any given time. *Remote Sensing of Environment*, 162, 67-83. [doi:10.1016/j.rse.2015.02.009](https://doi.org/10.1016/j.rse.2015.02.009)
- Müller, H., Rufin, P., Griffiths, P., Barros Siqueira, A. J., & Hostert, P. (2015). Mining dense Landsat time series for separating cropland and pasture in a heterogeneous Brazilian savanna landscape. *Remote Sensing of Environment*, 156, 490-499.
- Hird, J. N., Castilla, G., McDermid, G. J., & Bueno, I. T. (2016). A simple transformation for visualizing non-seasonal landscape change from dense time series of satellite data. *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*, 9, 3372-3383.
- Ernst, S., Lymburner, L., & Sixsmith, J. (2018). Implications of pixel quality flags on the observation density of a continental Landsat archive. *Remote Sensing*, 10, 1570.
- Brooks, B.-G. J., Lee, D. C., Pomara, L. Y., & Hargrove, W. W. (2020). Monitoring broadscale vegetational diversity and change across North American landscapes using land surface phenology. *Forests*, 11(6), 606. [doi:10.3390/f11060606](https://doi.org/10.3390/f11060606) (the polar metrics, as FORCE's `polar-hl.c` implements them).
- Alken, P., et al. GNU Scientific Library, `multifit/multirobust.c` (the bisquare IRLS of the harmonic fit).
