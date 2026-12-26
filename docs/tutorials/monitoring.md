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
- Harmonized Landsat and Sentinel-2 (HLS) v2.0, NASA LP DAAC. ESA WorldCover 10 m 2021 v200.
