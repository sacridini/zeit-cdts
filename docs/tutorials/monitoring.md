# Continuous monitoring

<p class="lead">Analysing an archive answers what happened. Monitoring answers what has changed since the last image. <code>zeit.monitor</code> trains EWMACD once on a few stable years, saves the state of every pixel, and then takes each new image on its own: the past is never read again, so an update costs a fraction of a second. This tutorial watches a forest in the dry Chaco of Paraguay through 2026, the year a block of about 500 ha in it was cleared.</p>

<div class="glance" markdown>
<div><span class="k">Answers</span><span class="v">Which pixels have just left their normal behaviour, since when, and by how much?</span></div>
<div><span class="k">Input</span><span class="v">A history of one vegetation index, then each new image of it: <code>(time, y, x)</code></span></div>
<div><span class="k">Output</span><span class="v">After every update, maps of the alert, its dates, its magnitude and what is new</span></div>
<div><span class="k">Method</span><span class="v">EWMACD (Brooks et al., 2014), with its state saved between runs. See <a href="../ewmacd/">Monitoring with EWMACD</a></span></div>
</div>

!!! warning "Experimental"
    `zeit.monitor` is experimental: the interface, the maps and the format of the state folder may still change.

<figure markdown>
  ![NDVI of a Chaco forest window in late 2025 and late 2026, the alert map after the last image of 2026, and the date of the first observation of the loss inside the cleared block](../assets/figures/monitor_maps.webp)
  <figcaption><strong>What monitoring gives.</strong> A window of 12.5 x 12.5 km in Boquerón, Paraguay (HLS, 30 m), with the forest monitored through 2026 after training on 2023 to 2025. Top: the median NDVI of October to December, before and after. The box holds the block that was cleared in strips. Bottom left: the alert after the last image; the block and a few lines are still confirmed, and many scattered pixels had a confirmed loss that has since ended. Bottom right: the date of the first observation of the loss in the block, from April to September 2026.</figcaption>
</figure>

## How it works

1. **Train once.** For each pixel of the mask, a harmonic model of the day of the year is fitted to the training years, and the control limits are set from its residuals. This is [EWMACD](ewmacd.md).
2. **Save the state.** The model, the running average of the residuals and the pending alert of every pixel go to a folder.
3. **Update.** Each new image is compared with the model and added to the average. A departure that goes beyond the limits is `provisional`; one that lasts `persistence` (3) observations is `confirmed`; when it ends, it is `recovered`.

After any split of the dates into updates, the alerts are the same as with all the dates at once.

## Step by step

The data are HLS, the harmonized Landsat (L30) and Sentinel-2 (S30) reflectance at 30 m, from the Planetary Computer. No account is needed.

### 1. Download the history

```python
import dask
import zeit

dask.config.set(scheduler="threads", num_workers=8)
BBOX = [-60.357737, -22.546262, -60.239102, -22.436020]

def hls_ndvi(start, end):
    cube = zeit.build_time_series(
        source="planetary_computer", collection=["hls2-l30", "hls2-s30"], bbox=BBOX,
        start_date=start, end_date=end, cloud_cover_max=80, bands=["red", "nir"],
        resolution=30, epsg=32720, chunksize=512)
    red, nir = cube.sel(band="red", drop=True), cube.sel(band="nir", drop=True)
    return ((nir - red) / (nir + red)).where((red > 0) & (nir > 0)).compute()

history = hls_ndvi("2023-01-01", "2025-12-31")
```

The history here is 217 images on 197 days, 416 x 416 pixels, with clouds, shadows and snow already masked by `build_time_series`. Keep every image and do not composite.

**Keep `BBOX`, `resolution` and `epsg` exactly as they are.** They fix the grid, and an update on another grid is refused. Rounding the box to four decimals here moves its edge by one column.

`compute` loads the images here because several steps below use them again. For an area too large for the memory, leave it out: the monitor reads a lazy cube block by block.

### 2. Mask what is not forest

A monitor of forest loss should not watch crops, whose harvests are losses of NDVI. ESA WorldCover 2021 (class 10, tree cover) gives the mask, resampled to the grid of the data:

```python
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

url = ("/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
       "ESA_WorldCover_10m_2021_v200_S24W063_Map.tif")
with rasterio.open(url) as src, WarpedVRT(src, crs=history.rio.crs, transform=history.rio.transform(),
                                          width=history.sizes["x"], height=history.sizes["y"],
                                          resampling=Resampling.mode, nodata=0) as vrt:
    forest = vrt.read(1) == 10          # 54% of the window: 93,790 pixels
```

### 3. Train and close

```python
zeit.monitor(history, train_end=2026, mask=forest, path="state/chaco", keep=5)
```

`train_end=2026` is the first year after the training period. `path` is the folder of the state, one per area. `keep=5` keeps the last five generations of the state, to go back if an image arrives late.

Nothing else needs to stay in memory: the script can end here.

### 4. Open and update

Every later run opens the folder and gives it the new images:

```python
mon = zeit.open_monitor("state/chaco")
alerts = mon.update(hls_ndvi("2026-01-01", "2026-12-21")).compute()
```

The images can arrive in one update, as here, or one day at a time. On this window, an update of one day (open, update, read the maps) takes less than 0.1 s at the median and 0.13 s at most on 8 threads, without counting the download. The training takes 0.7 s, and the folder holds 5.7 MB after the year, with two generations.

### 5. Read the maps

`alerts` is an `xarray.Dataset` `(y, x)`:

| Variable | Meaning |
| :--- | :--- |
| `alert` | `0` none, `1` provisional (too short to count yet), `2` confirmed and still on, `3` recovered (the latest loss is over), `255` outside the mask or without a model. |
| `alert_date` | The first observation of the latest loss (of the pending one, when provisional). |
| `confirm_date` | The observation that confirmed it (`NaT` while provisional). |
| `last_observation` | The last clear observation used: tells "nothing happened" from "cloudy for a long time". |
| `new` | A loss was confirmed in this update. |
| `n_anomalies` | Observations of the provisional loss so far. |
| `magnitude` | The most extreme flag of the loss, in multiples of the control limit (negative). |

`new` is the list of the week: what this run found that the previous one had not.

```python
fresh = alerts.alert_date.where(alerts.new)            # when each new loss started
hectares = int(alerts.new.sum()) * 0.09                # a 30 m pixel is 0.09 ha

zeit.save_raster(alerts, "alerts/2026-12-21")          # one GeoTIFF per variable
```

<figure markdown>
  ![One pixel of the cleared block: its observations, the harmonic model of the training years, and its EWMA control chart, with the dates of the first observation of the loss and of its confirmation](../assets/figures/monitor_pixel.png)
  <figcaption><strong>One pixel of the block.</strong> Top: the NDVI observations and the model of the training years (shaded). Bottom: the average of the residuals and its control limits. The clearing is first seen on 1 August 2026 (provisional) and confirmed on 6 August. The same pixel also left its limits in April and May 2026 and came back: a temporary alert, which the maps replaced with the later one.</figcaption>
</figure>

In this run, the block is confirmed: every pixel of its core, with a median first observation on 1 August. The block used to say so was drawn from the NDVI itself (forest whose October to December median fell by more than 0.3 from 2025 to 2026, without small patches), so it is **not an independent validation**.

### 6. From pixels to events

A clearing is many pixels, alerted on several dates. [`AlertLog`](../api/change-detection.md#alertlog) records the new losses of each update and joins those that touch and are near in time into events, with an area, dates and an `id` that stays while the event grows:

```python
log = zeit.AlertLog("state/chaco.parquet")
log.add(alerts)                                        # after every update
events = log.events(days=120, min_area_ha=1)           # a GeoDataFrame
events.to_file("events.gpkg")
```

`days` and `min_area_ha` can be changed at any time: the log keeps every pixel. A minimum area takes out most of the false alerts. In the Sentinel-1 series of [the section below](#sentinel-1-radar-through-the-clouds), the mean of the areas:

| Smallest event | Humid Amazon (8 areas): found / false | Dry Chaco (4 areas): found / false |
| :--- | ---: | ---: |
| none | 73.3% / 0.21% | 92.3% / 2.91% |
| 0.5 ha | 72.3% / 0.03% | 91.6% / 2.49% |
| 1 ha | 71.8% / 0.00% | 91.3% / 2.32% |
| 5 ha | 69.8% / 0.00% | 89.5% / 1.97% |

Update with one or a few images at a time. There, one by one and five by five gave the same events, but 73 images in a single update changed the outline by up to 11%: of several losses of a pixel in one update, only the latest is recorded.

If you go back with `zeit.open_monitor(at=)` to take a late image, call `log.rewind(mon.last_date)` before adding the new alerts, or the losses of the abandoned updates stay in the log. From the command line, `zeit monitor update ... --log state/chaco.parquet` records each update (and rewinds with `--at`), and `zeit monitor events state/chaco.parquet events.gpkg` writes the polygons.

## From the command line

The same three steps are [`zeit monitor start`, `update` and `status`](../cli.md#27-continuous-monitoring-zeit-monitor), for a scheduler. The inputs are rasters with one band per image and the dates in the band names, as `save_raster` writes them:

```python
zeit.save_raster(history, "ndvi_history.tif")
zeit.save_raster(forest.astype("uint8"), "forest.tif", like=history.isel(time=0))
zeit.save_raster(hls_ndvi("2026-01-01", "2026-12-24"), "ndvi_new.tif")
```

```bash
zeit monitor start ndvi_history.tif state/cli --train-end 2026 --mask forest.tif --keep 5 --jobs 8
zeit monitor update state/cli ndvi_new.tif --alerts alerts_cli --jobs 8
zeit monitor status state/cli
```

The update prints the counts and areas. With the images to 24 December: 7,539 pixels confirmed (678.51 ha), 20,458 recovered and 37 provisional.

## A routine

Run this every week:

```python
import pandas as pd

mon = zeit.open_monitor("state/chaco")
start = mon.last_date - pd.Timedelta(days=20)                        # looks back
end = pd.Timestamp.today().normalize() - pd.Timedelta(days=5)        # waits for late images
new = hls_ndvi(str(start.date()), str(end.date()))
alerts = mon.update(new, late="skip").compute()
zeit.save_raster(alerts, f"alerts/{end.date()}")
```

**Why wait.** Images are not published in the order they were taken. For the HLS acquisitions of 20 November to 14 December 2026 over this part of the Chaco (418 granules in NASA's catalog), half were published within 36 hours, 9 in 10 within 91 hours, and the slowest after 10 days. The Planetary Computer followed closely: on 26 December it had all but one of the 208 granules that NASA listed there since 15 December.

A monitor cannot take a date older than the last one it used, and a day already used takes no more images, so a Landsat image of a day whose Sentinel-2 image was used is left out. Stopping 5 days before today avoids most of both.

**Looking back** 20 days makes sure that the period holds images and shows the late ones. The dates already used are ignored, so **running the routine twice changes nothing**. `late="skip"` leaves out the late images with a warning that lists them; the default, `late="error"`, stops instead.

**To take a late image after all**, open the latest generation kept that ends before it, and give it every date since:

```python
mon = zeit.open_monitor("state/chaco", at="2026-12-10")
mon.update(hls_ndvi(str(mon.last_date.date()), str(end.date())))
```

With `keep=5` and one run a week, you can go back about a month.

**If a run stops in the middle**, the folder keeps its previous state: a new generation counts only once it is complete. **Use one process per folder**: a second writer is refused, and a monitor opened before another run updated the folder must be opened again.

## Choosing `sigmas` and `persistence`

The defaults are sensitive. Before you trust the alerts of a region, run the monitor over a recent period and see how many alerts forest that you know is intact gets. Here, training on 2023 to 2025 and monitoring 2026 one day at a time:

| Parameters | Cleared block confirmed at the end | Other forest confirmed at the end | Other forest confirmed at some time in 2026 |
| :--- | ---: | ---: | ---: |
| defaults (`sigmas=3`, `persistence=3`) | 100% | 1.4% | 24.6% |
| `sigmas=4` | 100% | 0.9% | 11.9% |
| `persistence=5` | 100% | 1.1% | 15.0% |
| `sigmas=4, persistence=5` | 99.8% | 0.8% | 8.2% |
| `sigmas=5, persistence=5` | 99.2% | 0.5% | 4.3% |

"Block" is its core, without its edge. "Other forest" is the WorldCover forest more than 4 pixels away from the block. It includes narrow windbreaks and edges, and some of its alerts may be real changes.

With a routine, every alert of the last column reaches someone, even if it ends later. With the defaults, 79% of them were first confirmed between April and September (58% in April alone). The likely reason is that this forest is deciduous and drops its leaves on different dates each year, while the model is an average of three years.

**These numbers change a lot from year to year.** 2026 was not an extreme year here. In 2024, the NDVI of this whole forest fell up to 0.19 below its level in the three years before. Trained on 2021 to 2023 and run over 2024 with the defaults, the monitor confirmed an alert at some time in 98.6% of a sample of pixels inside the forest. In 2025, a greener year, it was 0%. The model of each pixel cannot tell a loss from a decline of the whole forest, so test your settings on a dry year too, and look at the map: alerts over all the forest at once are not clearings.

To try settings on your own forest, one update of the whole period is enough:

```python
recent = hls_ndvi("2026-01-01", "2026-12-24")
for options in ({}, {"sigmas": 4}, {"sigmas": 4, "persistence": 5}):
    mon = zeit.monitor(history, train_end=2026, mask=forest, **options)   # in memory
    alert = mon.update(recent).alert
    share = float(((alert == 2) | (alert == 3)).sum() / forest.sum())
    print(options, f"{share:.1%}")                                        # 29.9%, 17.8%, 14.3%
```

These shares cover all the forest, the cleared block included.

**Train on stable and complete years.** A loss inside the training years raises the limits and is never alerted. A short history is as bad: trained on September to December 2025 alone, 99.5% of the other forest got a confirmed alert in 2026, because the model had never seen the rest of the seasonal cycle.

## Dry years: compare each pixel with the forest around it

A drought lowers the NDVI of the whole forest, a clearing lowers a part of it. [`spatial_normalize`](../api/change-detection.md#spatial_normalize) subtracts, on each date, a high percentile of the forest in a window around the pixel (here 101 pixels, 3 km), so that what the whole forest shares leaves the series:

```python
def normalized(ndvi):
    return zeit.spatial_normalize(ndvi, mask=forest)   # a window of 3 km

mon = zeit.monitor(normalized(history), train_end=2026, mask=forest)   # sigmas=11
alerts = mon.update(normalized(recent))
```

**`sigmas` goes up with it.** The monitor uses 11 by default for a normalized series, and 3 for any other. `sigmas` counts standard deviations of the pixel's own series, and the normalized series has a much smaller one: with `sigmas=4` it gave more false alerts than the plain NDVI in 2025 and 2026. We trained on three years, monitored the next one, and simulated clearings of 40% of a pixel on 1 June. Each cell is 2024 / 2025 / 2026:

| Series | `sigmas` | Intact forest confirmed at some time | Simulated clearings confirmed at the end |
| :--- | ---: | ---: | ---: |
| NDVI | 8 | 29% / 0% / 0.5% | 32% / 0% / 3% |
| normalized NDVI | 11 | 1.8% / 0.1% / 3.0% | 97% / 99% / 95% |
| normalized NDVI | 15 | 0.2% / 0% / 1.0% | 91% / 95% / 86% |

The real block of this tutorial is still found: 99.5% of its core with `sigmas=11`. A second window, in the humid Chaco, gave the same picture (at `sigmas=11`, 5.6% / 0.8% / 0.3% and 88% / 90% / 97%). These are two windows of about 12 km and simulated clearings, so test the values on your own forest.

Give the history and every update the same `spatial_normalize`: the monitor keeps its parameters and refuses images normalized in another way. A clearing larger than the window lowers its own reference; then use a larger `window`, or `region`.

### Partial clearings

A loss of a small part of the pixel needs a lower `sigmas`, and a higher `persistence` to pay for it. This is the mean of the two windows and of 2024, 2025 and 2026, with bare soil mixed into 10 to 40% of the pixel on 1 June:

| Normalized NDVI | Intact forest confirmed at some time | 10% | 20% | 30% | 40% | Days to confirm (20%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sigmas=11, persistence=3` (default) | 2.1% | 24% | 68% | 88% | 95% | 38 |
| `sigmas=8, persistence=3` | 6.2% | 44% | 83% | 95% | 99% | 29 |
| `sigmas=8, persistence=10` | 1.6% | 42% | 81% | 93% | 97% | 73 |

The simulated losses stay to the end of the year. Selective logging closes within months and leaves less bare soil, so expect less of it to be found.

#### `method="cusum"`: small losses that add up

[`method="cusum"`](../api/change-detection.md#monitor-cusum) adds up the residuals date after date, less a `slack`, and confirms a loss when the sum passes `limit`. A small loss that lasts is found with fewer false alerts, mostly in radar:

```python
zeit.monitor(ndvi_normalized, method="cusum", train_end=2026, slack=2, limit=13)            # HLS
zeit.monitor(prepare(history), method="cusum", train_end=2021, mask=forest,                 # Sentinel-1, with
             order=1, slack=1, limit=8)                                                     # prepare() from below
```

Both numbers are required, because no single pair works for every kind of data. We let both methods run for several years, with losses of 20% of the cell put in on one date of each year and looked for until its end. The false alerts are those of all the years together:

| | EWMACD: found / false | CUSUM: found / false |
| :--- | ---: | ---: |
| Sentinel-1, humid Amazon (4 areas, 2021 to 2024) | 44% / 1.2% | 59% / 0.6% |
| Sentinel-1, dry Chaco (4 areas, 2021 and 2025) | 50% / 4.9% | 54% / 4.0% |
| HLS NDVI, dry Chaco (1 area, 2024 to 2026) | 76% / 2.5% | 76% / 2.1% |
| HLS NDVI, humid Chaco (1 area, 2024 to 2026) | 80% / 8.9% | 79% / 4.8% |

EWMACD has the settings of this page (`sigmas=6, order=1` for radar, the default for the NDVI). The settings of CUSUM for the NDVI were chosen on the dry area of the table. In radar CUSUM confirms these losses about 10 days later, and clear-cuts are found equally often by both, so EWMACD stays the default.

## S-CCD: on every pixel, or only on the alerts

The steps above use EWMACD on one index. [`monitor`](../api/change-detection.md#monitor) also runs **S-CCD**, on every pixel, with several bands together and no training period:

```python
mon = zeit.monitor(bands, method="sccd", qa="fmask", train_end=2026, mask=forest, path="state_sccd")
alerts = zeit.open_monitor("state_sccd").update(new_bands, qa="fmask")
```

`bands` is reflectance × 10,000 with Blue, Green, Red, NIR, SWIR1 and SWIR2 and a band of Fmask codes ([`qa_to_fmask`](../api/data.md#qa_to_fmask) makes them). The maps are the same, with two differences: `magnitude` has one map per band, and `mode` says which pixels are being watched. After a break, S-CCD waits about a year for a new model, and sees nothing there meanwhile (`mode` 0).

A third way is optional: EWMACD on every pixel, and S-CCD only on the pixels it alerted, as a second opinion.

```python
checked = zeit.confirm_alerts(alerts, bands, qa="fmask")
checked.agreement          # 2 S-CCD found the change too, 0 it did not, 3 it could not tell
```

We compared them on real HLS series of forest pixels, with simulated clearings of 40% of a pixel on 1 June. The first number is the clearings in alert at the end of the year, the second the other forest pixels in alert:

| | Humid Chaco 2024 | Humid Chaco 2026 | Dry Chaco 2024 | Dry Chaco 2026 |
| :--- | ---: | ---: | ---: | ---: |
| EWMACD, normalized NDVI, `sigmas=11` | 86% / 0.3% | 93% / 0.0% | 76% / 0.1% | 69% / 7.9% |
| the same, confirmed by S-CCD | 57% / 0.0% | 88% / 0.0% | 43% / 0.0% | 65% / 7.5% |
| EWMACD, plain NDVI, `sigmas=3` | 100% / 0.9% | 100% / 0.1% | 82% / 1.6% | 75% / 8.2% |
| the same, confirmed by S-CCD | 75% / 0.0% | 92% / 0.0% | 72% / 0.0% | 58% / 7.6% |
| S-CCD on every pixel | 76% / 6.6% | 93% / 0.4% | 77% / 1.9% | 73% / 8.3% |

In the dry Chaco of 2026 some 8% of the other pixels are the real clearing of this tutorial, which all of them find. The figures are of the last date: the alerts that came and went during the year, many with the plain NDVI, are in the section above.

- **EWMACD on a normalized index** is the lightest (one band, about 40 bytes per pixel against 900) and had the fewest false alerts.
- **S-CCD on every pixel** needs no normalization and says how each band changed.
- **The check** removes nearly every false alert, and real clearings with them. Use it to rank the alerts, not to delete those it does not confirm.

## Sentinel-1: radar, through the clouds

Radar sees through clouds, so in the wet season it may be the only regular source of images (see [which one to use](#optical-or-radar-which-one-to-use)). The same monitor takes it, but not with the settings of the NDVI. This example is the clearing in Pará of the [Sentinel-1 tutorial](sentinel1.md):

```python
S1 = dict(source="planetary_computer", collection="sentinel-1-rtc", bands=["vv", "vh"],
          bbox=[-55.20, -8.40, -55.15, -8.35], epsg=32721, resolution=10,
          relative_orbit=141, orbit_state="descending")          # one orbit, always the same

def cells(s1):
    s1 = zeit.speckle_filter(s1, "lee")                          # each date by itself
    return s1.coarsen(y=5, x=5, boundary="trim").mean()          # 50 m

history = zeit.build_time_series(start_date="2019-07-01", end_date="2020-12-31", **S1).compute()
forest = zeit.to_db(cells(history).sel(band="vh").mean("time")).values > -14.5

def prepare(s1):
    db = zeit.to_db(cells(s1)).mean("band")                      # VV and VH together
    return zeit.spatial_normalize(db, region=max(forest.shape), percentile=50, mask=forest)

zeit.monitor(prepare(history), train_end=2021, mask=forest, order=1, sigmas=6, path="state/s1")
```

Then, for every new image:

```python
new = zeit.build_time_series(start_date="2021-01-01", end_date="2021-01-31", **S1).compute()
alerts = zeit.open_monitor("state/s1").update(prepare(new))
lost = alerts.new                                                # keep it: lost |= alerts.new at the next update
```

What differs from the NDVI:

- **The filter sees one date at a time.** The default of `speckle_filter`, `"quegan"`, uses the other dates of the series, which a new image does not have.
- **Decibels, and both bands.** Their mean found more of the clearings than VH alone.
- **The median of the forest is removed on each date**, here with the whole image as one `region`. Rain and drought change the backscatter of all the forest at once.
- **`sigmas=6` and `order=1`.** With `sigmas=3` about a third of the intact forest got an alert.
- **The threshold of -14.5 dB** separates forest from pasture in this place only. A forest map is better.

!!! warning "Add up the alerts of every update"
    In radar a clearing fades. Here the signal of the cleared cells was 1.3 dB lower in the third quarter of 2021 and only 0.4 dB lower in the second quarter of 2022, probably because the vegetation grew back. After 18 months only 22% of the cleared cells were still `confirmed`, and 62% were `recovered`. Adding up `alerts.new` at each update gives 95%.

We tested it with one image at a time from January 2021 to June 2022. The settings were chosen on the two clearings of the Sentinel-1 tutorial, and the table is the mean of six other squares of 5.5 km, drawn at random in the Amazon:

| | Lost in 2021 (Hansen), confirmed in 2021 | Intact forest confirmed at some time |
| :--- | ---: | ---: |
| VH alone, `order=2, sigmas=3` | 80% | 31% |
| VH alone, `order=1, sigmas=6` | 54% | 0.2% |
| **the recipe above** | **67%** | **0.2%** |
| RADD alerts | 41% | see below |

Intact is what neither Hansen's map nor RADD has as lost, so RADD has no false alert by definition. The reference is a map made from Landsat, which gives the year of the loss only, not a sample checked by eye.

- **It depends on the place.** The six squares go from 27% to 89%. Where [felled trees stay on the ground](sentinel1.md#when-the-radar-misses-a-clearing) the backscatter hardly changes: no alert does not mean that the forest is standing.
- **The delay** was about 12 days after the date of the RADD alert, one or two images. A confirmation takes at least three.
- **In the dry Chaco the same settings work better.** In four squares drawn in the same way, with 2021 monitored, they confirmed 92% (84% to 100%) of the loss. The backscatter falls more there, by 2 to 5 dB. They also confirmed 2.9% of the intact forest (0.1% to 8.5%), much of it in cells next to a clearing, where the filter and the 50 m cells mix the two. `sigmas=8` gives 87% and 1.8%. The forest of this test is Hansen's tree cover, not a threshold of VH.

The numbers come from [`s1_monitor.py`](https://github.com/sacridini/zeit-cdts/blob/main/benchmarks/vs_references/s1_monitor.py).

## Optical or radar: which one to use

Count the clear optical observations of the place in a year. **With a few tens of them, use the optical series. With only a handful, use radar.**

We compared the two in the areas of the section above, with HLS (NDVI, 2020 for training) and Sentinel-1 on the same 50 m cells, and 2021 monitored. The detector is the same for both, a simple cumulative sum (CUSUM), **not `zeit.monitor`**, so the numbers compare the sensors and are not those of the recipe above. The settings used in each area were chosen on the other areas of its region, for at most 1% of false alerts there:

| | Humid Amazon (8 areas): found / false | Dry Chaco (4 areas): found / false |
| :--- | ---: | ---: |
| Sentinel-1 | 75.9% / 0.38% | 71.3% / 2.25% |
| HLS, NDVI | 87.0% / 1.07% | 78.9% / 1.51% |
| both, in one sum | 91.0% / 1.32% | 82.3% / 2.20% |

- **Where there were 25 or more clear observations in the year** (seven of the eight areas of the Amazon), the NDVI alone found 97% to 100% of the loss, and adding radar changed nothing on average.
- **In the cloudiest area, with 7**, the NDVI found 4%, radar 56% and both together 37%. The limit between the two cases is somewhere between 7 and 25: one cloudy area is not enough to place it.
- **In the dry Chaco** all the areas had 50 or more, and it still depends on the place: the NDVI found more in two of the four areas, radar in the other two.
- **Both together** did not clearly beat the better of the two in any area, so Zeit has no monitor that joins them. To watch a place with both, keep two monitors, each with its own state.

The reference is again Hansen's map, which is made from optical images and may favour the NDVI, and one year of training is short. The numbers come from [`s1_hls_fusion.py`](https://github.com/sacridini/zeit-cdts/blob/main/benchmarks/vs_references/s1_hls_fusion.py).

## Sharp clearings

With EWMACD, a clear-cut of a very stable forest can be so far from the model that the screen for unmasked clouds (`xbar_monitor`) would take it for one. [`monitor`](../api/change-detection.md#monitor) has `xbar_sustained=True` on by default: such a value enters the chart once it lasts `persistence` observations, while an isolated one is still left out.

## Limits

- The interface is **experimental**.
- An alert says that the index **fell**, not that there was deforestation. Drought, fire, harvest and leaf fall also lower it. Check the alerts before acting on them.
- Cropland must be left out with the mask.
- The cloud mask is not perfect: three clouds or shadows in a row that it misses look like a loss.
- The area of the alerts is **not an area estimate** of deforestation. To estimate areas with their uncertainty, sample the map and check the sample, as in [Accuracy assessment](accuracy.md).

## Next steps

- [`monitor`, `open_monitor` and `Monitor`](../api/change-detection.md#monitor): every parameter.
- [Monitoring with EWMACD](ewmacd.md): the method and its parameters on a whole series.
- [`extract_events`](../api/change-detection.md#extract_events): the confirmed losses as events, to compare with other methods.
- The figures and numbers of this page come from [`make_monitor_figures.py`](https://github.com/sacridini/zeit-cdts/blob/main/docs/scripts/make_monitor_figures.py).

## References

- Brooks, E. B., Wynne, R. H., Thomas, V. A., Blinn, C. E., & Coulston, J. W. (2014). On-the-fly massively multitemporal change detection using statistical quality control charts and Landsat data. *IEEE Transactions on Geoscience and Remote Sensing*, 52(6), 3316–3332. [doi:10.1109/TGRS.2013.2272545](https://doi.org/10.1109/TGRS.2013.2272545)
- Hansen, M. C., et al. (2013). High-resolution global maps of 21st-century forest cover change. *Science*, 342(6160), 850–853. [doi:10.1126/science.1244693](https://doi.org/10.1126/science.1244693)
- Reiche, J., et al. (2021). Forest disturbance alerts for the Congo Basin using Sentinel-1. *Environmental Research Letters*, 16(2), 024005. [doi:10.1088/1748-9326/abd0a8](https://doi.org/10.1088/1748-9326/abd0a8)
- Harmonized Landsat and Sentinel-2 (HLS) v2.0, NASA LP DAAC. ESA WorldCover 10 m 2021 v200.
