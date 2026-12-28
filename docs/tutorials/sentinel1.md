# Sentinel-1 Time Series

<p class="lead">Radar sees through clouds, so a Sentinel-1 series keeps coming where the optical one has months of gaps. This page works through three real cases, from the download to a map you can save: a forest clearing in the Amazon dated to the month, a year of crops in Mato Grosso, and the flood of May 2024 in Porto Alegre. It also shows a clearing that the radar mostly misses, and why.</p>

<div class="glance" markdown>
<div><span class="k">Answers</span><span class="v">When did a place change, and did it brighten or darken? How does the monthly series of a field look in radar, and which pixels behave alike? Where is there water that was not there before?</span></div>
<div><span class="k">Input</span><span class="v">VV and VH backscatter in linear power of one relative orbit, <code>(time, band, y, x)</code>, here from Planetary Computer's <code>sentinel-1-rtc</code> (free, no account)</span></div>
<div><span class="k">Output</span><span class="v">Maps and polygons of change with dates and directions; monthly composites in decibels with the number of observations; radar indices; clusters; flood maps</span></div>
<div><span class="k">Reference</span><span class="v">Conradsen et al. (2016) and Canty et al. (2020) for the omnibus test; Quegan and Yu (2001) and Lee (1981) for the speckle filters</span></div>
</div>

<figure markdown>
  ![VH backscatter before and after a clearing in Pará, the month of change found by Zeit and the month of the RADD alerts](../assets/figures/s1_change.webp)
  <figcaption><strong>Result of the first example.</strong> A 5.5 km square in the southwest of Pará, Brazil. Top: the mean VH backscatter before and after. The dark fields in the upper left are old pastures; the large block on the right was forest in 2020. Bottom left: the month of the first change of 2021 in what was forest, from <code>zeit.omnibus</code>. Bottom right: the RADD alerts, an independent radar alert system. Zeit dates 82% of its cells to August, and its median date is 6 days before the alert's.</figcaption>
</figure>

## Three rules of radar

1. **Linear power for arithmetic, decibels for looking.** Averages, filters, ratios and the change test need the power as it comes. Convert at the end with `zeit.to_db`.
2. **One orbit per series.** The backscatter depends on the direction the satellite looks from. Two orbits mixed in one series look like change.
3. **Every pixel is noisy.** The waves reflected inside a pixel interfere with each other, and the result is *speckle*: a uniform forest looks like salt and pepper. Everything below averages it away, or uses a test that knows how large it is.

## Load one orbit

```python
import zeit

s1 = zeit.build_time_series(
    source="planetary_computer", collection="sentinel-1-rtc", bands=["vv", "vh"],
    bbox=[-55.20, -8.40, -55.15, -8.35],            # southwest of Pará, Brazil
    start_date="2019-07-01", end_date="2022-06-30",
    epsg=32721, resolution=10,
    relative_orbit="auto",                          # the orbit and pass with the most dates
)
s1 = s1.load()                                      # a small area: read it once
s1.attrs["orbit"]                                   # which orbit and pass were kept
zeit.save_raster(s1, "s1.zarr")                     # next time: zeit.load_raster("s1.zarr").load()
```

`s1` is terrain-corrected gamma0 in **linear power**. The slices of one pass are joined into one date. To get the series from Google Earth Engine instead, see [`sensor="sentinel1"`](gee-downloads.md#sentinel-1-sensorsentinel1) (sigma0, without terrain flattening).

The reason to take this trouble is the calendar. In this place, seven months of 2021 have at most one clear Sentinel-2 observation, while one orbit of Sentinel-1 has four or five in every month:

<figure markdown>
  ![Observations per month of 2021 of one Sentinel-1 orbit and clear observations of Sentinel-2](../assets/figures/s1_clouds.png)
  <figcaption>Dates of one Sentinel-1 orbit, and Sentinel-2 observations that its scene classification calls clear in the median pixel, over the same square in 2021.</figcaption>
</figure>

Look at the data before anything else:

```python
before = zeit.to_db(s1.sel(time="2020").mean("time"))                      # average first, then decibels
after = zeit.to_db(s1.sel(time=slice("2022-01-01", None)).mean("time"))

zeit.plot(before.sel(band="vh"), vmin=-18, vmax=-10)
zeit.plot(after.sel(band="vh"), vmin=-18, vmax=-10)
```

The mean of a year has little speckle left. VH responds to volume, such as branches and leaves, so forest is bright and pasture is dark. VV responds more to the ground: its roughness and its moisture.

## Example 1: date a clearing

### Choose the cell size

The [omnibus test](change-bitemporal.md#the-omnibus-test) compares all the dates of a pixel and asks whether they differ by more than speckle explains. The more *looks* (independent measurements) in a pixel, the smaller the change it can tell from noise. Averaging 3 × 3 pixels trades resolution for looks:

```python
year = s1.sel(time="2021")
cells = year.coarsen(y=3, x=3, boundary="trim").mean()       # 30 m cells, linear power
```

This is worth more than any parameter of the test:

<figure markdown>
  ![Share of cleared cells found and of intact forest flagged with cells of 10, 20, 30 and 50 m](../assets/figures/s1_looks.png)
  <figcaption>The same test on cells of four sizes. Left: cells that Landsat maps as forest lost in 2021 (Hansen et al.) where the test finds a change. Right: cells of intact forest where it finds one too.</figcaption>
</figure>

At 10 m the test finds a quarter of the clearing. At 50 m it finds 92%, and flags 0.8% of the intact forest. Average as much as the size of what you are looking for allows.

### Estimate the number of looks

The test needs the equivalent number of looks (ENL) of the data you give it. Estimate it over a homogeneous area, such as a block of intact forest. `region` is a window in pixels of the cube, `(row0, row1, col0, col1)`. Pick yours on the image.

```python
enl = zeit.estimate_enl(cells, region=(95, 115, 70, 90))
enl["enl"]                                              # about 8 for VV; 4.1 for the 10 m pixels
```

Averaging 9 pixels does not give 9 times the looks, only twice, because the speckle of neighbouring pixels is correlated.

### Run the test

Give it the series **without a speckle filter**: it assumes the original speckle.

```python
change = zeit.omnibus(cells, enl=enl["enl"]["vv"], alpha=0.01)

change.sel(band="first_change").plot()      # decimal year, NaN where nothing changed
change.sel(band="first_direction").plot()   # 1 brightening, 2 darkening, 3 indefinite
change.sel(band="n_changes").plot()
```

### Keep the clearings

A change of backscatter is not yet deforestation. Pastures dry out in June and July and darken as well: without a mask, they are in this map too. Keep the cells that were forest and got darker, then drop the small patches:

```python
import numpy as np

vh_2020 = zeit.to_db(s1.sel(time="2020", band="vh").coarsen(y=3, x=3, boundary="trim").mean().mean("time"))
forest = vh_2020.values > -14.5                              # read this threshold on your own image
darker = change.sel(band="first_direction") == 2

clearing = (darker & forest).astype("uint8")
clearing = zeit.mmu_sieve(clearing, min_size=11, nodata=None)        # 11 cells of 30 m: 1 ha

date = change.sel(band="first_change").where(clearing == 1)
float(date.notnull().sum()) * 0.09                                   # hectares
```

This gives 575 ha. Of the cells that Landsat maps as lost in 2021 it keeps 58%, and it flags 0.02% of the intact forest. Some edges of the old pastures survive the mask, because trees stand there. Save the map, and the patches as polygons with their mean date:

```python
zeit.save_raster(date, "clearing_date.tif")
patches = zeit.polygonize(clearing, min_area_ha=5, mean_of=date, mean_name="date")
patches.to_file("clearings.gpkg")
```

### Look at one place

The map gives one date per cell. The series says what happened:

```python
change, per_date = zeit.omnibus(cells, enl=enl["enl"]["vv"], alpha=0.01, per_date=True)

cell = per_date.isel(y=128, x=160)
cell[cell > 0]                                               # the dates of its changes and their direction
zeit.to_db(cells.isel(y=128, x=160)).plot.line(x="time")
```

<figure markdown>
  ![VV and VH series of a cleared cell from July 2020 to June 2022 with the two changes of the omnibus test](../assets/figures/s1_pixel.png)
  <figcaption>One 30 m cell of the clearing. The test finds a darkening on 9 August 2021 and a brightening on 1 November, at the start of the rainy season. By December the VH is back at the level of the forest.</figcaption>
</figure>

A comparison of two dates, one before and one after, could have missed this clearing. The dip lasts three months, and a dense series catches it.

### Watch it as it happens

[BFAST Monitor](bfast_monitor.md) learns the seasonal cycle of the past and flags the first month that leaves it. Unlike the omnibus test it knows about seasons, so it suits places with a marked dry season. It wants a regular series and at least a year of history:

```python
history = s1.coarsen(y=3, x=3, boundary="trim").mean()
regular = zeit.regularize_time_series(zeit.speckle_filter(history), "MS", method="mean", count=True)

alert = zeit.bfast_monitor(zeit.to_db(regular), "2021-01-01", band="vh", order=1)
alert.breakpoint.where(alert.magnitude < -0.5).plot()
```

In this example it is the weaker of the two: it finds 34% of the cleared cells and flags 0.4% of the intact forest. Eighteen months of history are little for a seasonal model, and a monthly mean smooths a short dip.

To follow new images as they come, from a saved state and without monthly means, use [`zeit.monitor`](monitoring.md#sentinel-1-radar-through-the-clouds): on this clearing it confirmed 95% of the cells of 50 m lost in 2021, with 0.2% of the intact forest.

### When the radar misses a clearing

The same recipe on a clearing in Rondônia, also of 2021, finds only 24% of it at 30 m, against 63% in Pará:

<figure markdown>
  ![A clearing in Rondônia: VH at the end of 2021, the forest loss mapped by Landsat and the cells where the omnibus test finds a change](../assets/figures/s1_slash.webp)
  <figcaption>A 5.5 km square in Rondônia (<code>bbox=[-62.90, -8.80, -62.85, -8.75]</code>, <code>epsg=32720</code>). Left: VH in the last quarter of 2021. Middle: forest lost in 2021 according to Landsat. Right: where the omnibus test finds a change in 2021.</figcaption>
</figure>

The RADD alerts of 2021 miss it as well: they cover 10% of these cells, against 91% in Pará. From 2020 to the last quarter of 2021 the VH of the cleared pixels drops by 0.8 dB here and by 1.3 dB there. A likely reason is that felled trees left on the ground still scatter the short waves of Sentinel-1 (5.6 cm) much as standing ones do, until they are burned or removed. So read "no change" in radar with care: **it does not prove that the forest is standing**. Where the sky clears in the dry season, check with an optical series.

## Example 2: a year of crops

For a season you want a regular series, not a change date. Here the speckle filter is the first step.

### Choose the speckle filter

```python
smooth = zeit.speckle_filter(s1)                             # Quegan and Yu: uses all the dates
alone = zeit.speckle_filter(s1, "refined_lee")               # each date by itself
```

<figure markdown>
  ![The same date without a filter, with the refined Lee filter and with the Quegan and Yu filter](../assets/figures/s1_speckle.webp)
  <figcaption>VH of 10 August 2020 over the old pastures of the first example. The multitemporal filter goes from 4.5 to 13.8 looks and keeps the strips of trees, because it borrows from the 155 other dates. The refined Lee reaches 8.0 with one date alone.</figcaption>
</figure>

Use the default for a series. Use `"refined_lee"` when you have few dates or when one date must not borrow from the others, as in a flood.

### Monthly composites

```python
crops = zeit.build_time_series(
    source="planetary_computer", collection="sentinel-1-rtc", bands=["vv", "vh"],
    bbox=[-55.86, -12.80, -55.80, -12.74],          # Mato Grosso, Brazil
    start_date="2020-09-01", end_date="2021-08-31",
    epsg=32721, resolution=10, relative_orbit="auto",
).load()

crops = crops.coarsen(y=2, x=2, boundary="trim").mean()      # 20 m
smooth = zeit.speckle_filter(crops)
monthly = zeit.regularize_time_series(smooth, "MS", method="mean", count=True)
monthly_db = zeit.to_db(monthly)

monthly.n_obs.sel(band="vv").isel(time=0).plot()             # dates behind each pixel of the first month
zeit.save_raster(monthly_db, "s1_monthly_db.tif")            # one band per month and polarization
```

`method="mean"` refuses a cube in decibels: the mean of logarithms is not the logarithm of the mean power. `n_obs` tells a month of five dates from a month of one.

### See the season in one image

Put three months in the red, green and blue channels. A pixel that does not change is grey, and the colour says when a field was covered:

```python
vh = monthly_db.sel(band="vh")
rgb = np.stack([vh.sel(time=m).squeeze() for m in ("2020-10", "2021-01", "2021-05")], axis=-1)
rgb = np.clip((rgb + 23) / 12, 0, 1)                         # -23 dB is black, -11 dB is full

import matplotlib.pyplot as plt
plt.imshow(rgb)
```

### Group the fields that behave alike

A [self-organizing map](som.md) groups the pixels whose whole VV and VH trajectories are alike:

```python
classes = zeit.som(monthly_db, x=2, y=2)

classes.label.plot()
classes.prototypes.sel(neuron=1, band="vh").plot()           # a typical year of VH
zeit.save_raster(classes.label, "s1_classes.tif")
```

<figure markdown>
  ![Crops in Mato Grosso: VH of three months as RGB, four clusters and the mean VH of each cluster](../assets/figures/s1_crops.webp)
  <figcaption>A 6.5 km square of Mato Grosso from September 2020 to August 2021. Left: VH of October, January and May as red, green and blue. Turquoise fields are bare in October and covered in January and May; green ones are covered in January only; the white strips are trees. Right: the mean VH of the clusters.</figcaption>
</figure>

Cluster 1, two thirds of the area, rises from −21 dB in September to −13 dB in January, stays high until May and falls back in July: a long season, as two crops in a row would give. Cluster 4 is woodland, near −12 dB all year. The clusters are groups of similar radar behaviour, not crop names: name them with what you know of the place, or [train a classifier](../api/post-processing.md#train_classifier) with your own samples.

### Radar indices

```python
index = zeit.compute_indices(monthly, ["RVI", "VHVV"])       # 4 VH / (VV + VH) and VH / VV
```

Compute them from the monthly mean power, not date by date: the ratio of two means is less noisy than the mean of ratios. And plot them before you trust them. In this area the RVI of cluster 1 stays between 0.56 and 0.77 all year, with its lowest value in November while the crop is growing, because VV and VH rise together. The VH alone tells the season better here.

## Example 3: map a flood

Calm water reflects the radar away from the satellite and looks black. In May 2024 the rivers around Porto Alegre flooded, under clouds. Take the same orbit before and during:

```python
flood = zeit.build_time_series(
    source="planetary_computer", collection="sentinel-1-rtc", bands=["vv", "vh"],
    bbox=[-51.40, -30.08, -51.20, -29.90],          # Porto Alegre and the Jacuí delta
    start_date="2023-09-01", end_date="2024-06-30",
    epsg=32722, resolution=20, relative_orbit="auto",
).load()
flood.time.values                                            # five dates; the flood is 2024-05-11

vv = zeit.to_db(zeit.speckle_filter(flood, "refined_lee")).sel(band="vv")
before = vv.sel(time="2023-11-25").squeeze(drop=True)
during = vv.sel(time="2024-05-11").squeeze(drop=True)
```

Land and water make two peaks in the histogram of VV. Put the threshold in the valley between them:

```python
during.plot.hist(bins=200)
water = -14                                                  # dB, the valley in these two dates

new_water = (during < water) & ~(before < water)
float(new_water.sum()) * 20 * 20 / 1e6                       # km²

flood_map = new_water.astype("uint8").rio.write_crs(32722)
zeit.save_raster(flood_map, "flood.tif")
zeit.polygonize(flood_map, min_area_ha=1).to_file("flood.gpkg")
```

<figure markdown>
  ![The Jacuí delta in November 2023 and on 11 May 2024, the new water and the histograms of VV](../assets/figures/s1_flood.webp)
  <figcaption>The Jacuí delta and Porto Alegre (bright, on the right). Water covers 133 km² of this 387 km² scene in November 2023 and 193 km² on 11 May 2024, of which 66 km² are new. On 4 June only 9 km² of the new water are still there.</figcaption>
</figure>

Three things to check in a flood map:

- **Wind.** Waves make water bright. On 26 September 2023 the same rivers read −10 dB instead of −17 dB, and no threshold separates them from land. Look at the histogram of each date, and choose a calm one as the reference.
- **What was wet before.** The fields that were already dark in November, some of them probably flooded for rice, do not count as new water. The reference date decides what "new" means.
- **What radar does not see.** Streets under water between buildings, and water under trees, can look *brighter*, not darker. This map misses them, so the flooded area in the city is an underestimate.

## What to keep in mind

- **Linear power or decibels.** Filter, average and take ratios in linear power. Decibels are for looking and for methods that want a more symmetric distribution: [`zeit.to_db`](../api/change-detection.md#to_db), [`zeit.from_db`](../api/change-detection.md#from_db).
- **One orbit.** Keep one relative orbit and pass in a series (`relative_orbit=`, `orbit_state=`).
- **No filter before the omnibus test.** Its false alarm rate holds for the original speckle only. Average blocks of pixels instead, and estimate the ENL again.
- **Moisture and rain.** Wet soil and wet canopies change the backscatter without any change of land cover. In a place with a rainy season, read a change date against the weather.
- **Layover and shadow.** Terrain correction evens out the radiometry of slopes, but it cannot recover what the radar did not see in mountains.
- **The number of dates.** Sentinel-1B stopped in December 2021. Depending on the place, a series has fewer dates from then on.

## See also

- [Change Between Two Dates and in Sentinel-1 Series](change-bitemporal.md): how the omnibus test works and what each band means.
- [The FORCE time series analysis](force_tsa.md): a FORCE datacube with Sentinel-1 ARD (`..._SIG.tif`) is read by [`load_force_ard`](../api/data.md#load_force_ard) and its `.prm` files run with `zeit.force_tsa`.
- [STAC Data Cubes](stac-downloads.md): the catalogs and options of `build_time_series`.
- [`compute_indices`](../api/data.md#compute_indices) and [`regularize_time_series`](../api/data.md#regularize_time_series).

The figures and numbers of this page come from `docs/scripts/make_sentinel1_figures.py`. The reference maps are the forest loss of Hansen et al. (2013), version 1.13, and the RADD alerts of Reiche et al. (2021).
