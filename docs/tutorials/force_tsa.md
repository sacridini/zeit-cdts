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
