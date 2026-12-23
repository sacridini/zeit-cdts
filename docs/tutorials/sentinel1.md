# Sentinel-1 Time Series

<p class="lead">Radar sees through clouds, so a Sentinel-1 series keeps coming where the optical one has months of gaps. This page goes from an area and a period to a map of when the backscatter changed, and to a regular monthly series for the other methods of Zeit.</p>

<div class="glance" markdown>
<div><span class="k">Answers</span><span class="v">When did a pixel's backscatter change, and did it brighten or darken? What does the monthly series of a place look like in radar, and which pixels behave alike?</span></div>
<div><span class="k">Input</span><span class="v">VV and VH backscatter in linear power of one relative orbit, <code>(time, band, y, x)</code>, here from Planetary Computer's <code>sentinel-1-rtc</code></span></div>
<div><span class="k">Output</span><span class="v">A map of change dates, directions and counts; monthly composites in decibels with the number of observations; radar indices; clusters</span></div>
<div><span class="k">Reference</span><span class="v">Canty et al. (2020) and Conradsen et al. (2016) for the omnibus test; Quegan and Yu (2001) for the speckle filter</span></div>
</div>

## Load one orbit

```python
import zeit

s1 = zeit.build_time_series(
    source="planetary_computer", collection="sentinel-1-rtc", bands=["vv", "vh"],
    bbox=[-63.21, -9.81, -63.19, -9.79],            # Rondônia, Brazil
    start_date="2021-06-01", end_date="2022-06-30",
    epsg=32720, resolution=10,
    relative_orbit="auto",                          # the orbit and pass with the most dates
)
s1 = s1.load()                                      # a small area: read it once
s1.attrs["orbit"]                                   # which orbit and pass were kept
```

`s1` is terrain-corrected gamma0 in **linear power**, not decibels. The slices of one pass are joined into one date. To download the series from Google Earth Engine instead, see [`sensor="sentinel1"`](gee-downloads.md#sentinel-1-sensorsentinel1) (sigma0 without terrain flattening).

## The number of looks

The change test needs the equivalent number of looks (ENL) of the speckle. Estimate it over a homogeneous area, such as a block of intact forest: `region` is a window in pixels, `(row0, row1, col0, col1)`. Look at the image and put yours.

```python
zeit.to_db(s1.sel(band="vh").median("time")).plot()     # find a homogeneous block

enl = zeit.estimate_enl(s1, region=(50, 80, 180, 210))
enl["enl"]                                              # {"vv": ..., "vh": ...}
```

The series now splits into two uses, which want different inputs.

## Branch A: when did it change?

The omnibus test takes the series **as it is, without a speckle filter**, because it assumes the original speckle.

```python
change = zeit.omnibus(s1, enl=enl["enl"]["vv"], alpha=0.01)

change.sel(band="first_change").plot()      # decimal year, NaN where nothing changed
change.sel(band="first_direction").plot()   # 1 brightening, 2 darkening, 3 indefinite
change.sel(band="n_changes").plot()

zeit.save_raster(change, "s1_change.tif")
```

How the test works, and what each band means, is in [Change Between Two Dates and in Sentinel-1 Series](change-bitemporal.md).

## Branch B: a regular series

Filter the speckle, average each month and compute the indices of the averages, all in linear power. Convert to decibels at the end.

```python
smooth = zeit.speckle_filter(s1)                       # Quegan and Yu, over all the dates
monthly = zeit.regularize_time_series(smooth, "MS", method="mean", count=True)

index = zeit.compute_indices(monthly, ["RVI", "VHVV"])  # 4 VH / (VV + VH) and VH / VV
monthly_db = zeit.to_db(monthly)

monthly.n_obs.sel(band="vv").isel(time=0).plot()       # dates behind each pixel of the first month
zeit.save_raster(monthly_db, "s1_monthly_db.tif")      # one band per month and polarization
```

`method="mean"` refuses a cube in decibels: the mean of logarithms is not the logarithm of the mean power. `n_obs` counts the valid observations of each month, so that you can tell a month of five passes from a month of one. The indices come after the average: the ratio of two mean powers is less affected by speckle than the mean of the ratios of the dates.

## Cluster the pixels

The monthly composite is a cube like any other. For example, a [self-organizing map](som.md) groups the pixels whose whole VV and VH trajectories are alike:

```python
classes = zeit.som(monthly_db, x=2, y=2)

classes.label.plot()
classes.prototypes.sel(neuron=1, band="vh").plot()     # a typical year of VH
zeit.save_raster(classes.label, "s1_classes.tif")
```

The clusters are groups of similar radar behaviour, not land cover classes: name them by looking at them, or classify with samples of your own. [BFAST Monitor](bfast_monitor.md) also takes one band of the composite, given several years of history to fit.

## What to keep in mind

- **Linear power or decibels.** Filter, average and take ratios in linear power. Decibels are for looking and for methods that want a more symmetric distribution: [`zeit.to_db`](../api/change-detection.md#to_db), [`zeit.from_db`](../api/change-detection.md#from_db).
- **One orbit.** The viewing angle and direction change the backscatter. Keep one relative orbit and pass in a series (`relative_orbit=`, `orbit_state=`); mixed orbits look like change.
- **No filter before the omnibus test.** Its false alarm rate holds for the original speckle only.
- **Moisture and rain.** Wet soil and wet canopies change the backscatter without any change of land cover. In a place with a rainy season, read a change date against the weather.
- **Layover and shadow.** Terrain correction evens out the radiometry of slopes, but it cannot recover what the radar did not see in mountains: check steep terrain before reading it.
- **The ENL.** RTC products are resampled, so their number of looks is not that of the original product. Estimate it for your data.

## See also

- [The FORCE time series analysis](force_tsa.md): a FORCE datacube with Sentinel-1 ARD (`..._SIG.tif`) is read by [`load_force_ard`](../api/data.md#load_force_ard) and its `.prm` files run with `zeit.force_tsa`.
- [STAC Data Cubes](stac-downloads.md): the catalogs and options of `build_time_series`.
- [`compute_indices`](../api/data.md#compute_indices) and [`regularize_time_series`](../api/data.md#regularize_time_series).
