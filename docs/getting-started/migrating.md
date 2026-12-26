# Upgrading

<p class="lead">Notes on the releases that change what a call returns. Each section lists the old and the new behaviour and how to get the old one back.</p>

## Zeit 3.17

- **Landsat and HLS count each overpass once:** neighbouring WRS rows of a Landsat pass and neighbouring MGRS tiles of HLS overlap, so the same acquisition counted two or more times there. They are now one date, joined before the cloud mask, as Sentinel-1 and Sentinel-2 are. Series have fewer dates, and medians, percentiles, `count` and `n_clear` change only in the overlaps. HLS L30 and S30 are not joined to each other.
- **STAC:** `build_time_series`, `build_annual_composites`, `build_spectral_temporal_metrics` and `stac_tiles`; the `granules` coordinate lists the ids of each date. **Old result:** `merge_granules=False`.
- **Earth Engine:** `get_harmonized_collection`, `get_hls_collection` and the downloads that use them (`download_gee_timeseries`, `download_gee_timeseries_drive`, `gee_tiles`); `"dense"` stacks and their dates files have one entry per overpass. **Old result:** `merge_granules=False` in `get_harmonized_collection` and `get_hls_collection` (the download functions have no such option).
- **Very bright pixels in `level2` and `level2_series`:** in Sentinel-2, a pixel with a TOA reflectance above 3.2767 (the saturated ones) came out negative, as in FORCE. It is now read as 3.2767. The adjacency correction, of Sentinel-2 and Landsat, had the same overflow from a TOA reflectance of about 2, so the pixels up to a few kilometres around such a target change too. Scenes without such pixels give the same result as before.
- **`load_raster` with two images on one date:** a `"dense"` download from Earth Engine with, for example, Landsat 7 and 9 on the same day opened almost all NaN, and a GeoTIFF written by `save_raster` with a repeated date did not open. Now each image is a time step, and the date repeats. The downloaded files are fine: only read them again.

## Zeit 3.16

- **Sentinel-1 and MODIS from STAC are no longer empty:** `build_time_series` applied `cloud_cover_max` (default 30) to collections without `eo:cloud_cover`, so every scene was dropped ("No images found"). Sentinel-1 now skips the filter, and a collection whose items lack the property (MODIS) is searched again without it.
- **Sentinel-1 slices of a pass are one date:** items with the same platform and `s1:datatake_id` are joined, as Sentinel-2 granules are. **Old result:** `merge_granules=False`.
- **Sentinel-1 orbits:** new `relative_orbit=` (a number or `"auto"`) and `orbit_state=`. Without them, a series that mixes orbits warns.
- **Sentinel-1 has no SCL band:** the default mask asked for Sentinel-2's `scl` / `SCL`; it no longer does.
- **Clear errors:** an integer `dtype` or `tiles=` with Sentinel-1, and Sentinel-1 in `build_annual_composites` or `build_spectral_temporal_metrics`, are errors; the raw `sentinel-1-grd` warns.
- **`zeit.to_db` and `zeit.from_db`:** linear power to decibels and back.
- **`zeit.speckle_filter`:** the multitemporal filter of Quegan and Yu, Lee and refined Lee, on linear power. `zeit.omnibus` warns if its input was filtered.
- **Radar indices:** `compute_indices` has `VHVV` (`VH / VV`) and `RVI` (`4 VH / (VV + VH)`), on linear power. Asking for them from optical sources (the optical sensors of Earth Engine, `build_spectral_temporal_metrics`) is a `ValueError`.
- **Mean composites and counts:** `regularize_time_series` has `method="mean"` (refuses decibels) and `count=True`, which adds `n_obs`. The other methods give the same results as before.
- **Sentinel-1 from Earth Engine:** `download_gee_timeseries`, `download_gee_timeseries_drive` and `compute_stm` take `sensor="sentinel1"` (`COPERNICUS/S1_GRD_FLOAT`, sigma0 in linear power without radiometric terrain flattening), with `relative_orbit=` and `orbit_state=`; `"annual"` is the mean in linear power. The other sensors do not change.
- **Dense stacks from Earth Engine in `load_raster`:** the id of the scene that Earth Engine puts in each band name is no longer read as part of the band. When the ids differ between dates, the stack opens as `(time, band, y, x)` with the bands of the sensor, instead of one band per scene and band, mostly NaN.
- **Radar ARD in FORCE's datacube:** `load_force_ard` and `force_tsa` read Sentinel-1 (`SIG`, no quality file), with new `product=` and `quality=`; `.prm` files with radar sensors or other `PRODUCT_TYPE_*` are no longer refused. Optical reads do not change.

## Zeit 3.15

- **Landsat in `level2`:** `zeit.level2` now takes a Landsat Collection 2 Level-1 folder as well as Sentinel-2. It equals FORCE's `force-l2ps` on synthetic scenes; it has not been tested on a real scene yet.
- **Annual medoid from Earth Engine, a bug fix:** `composite_type="annual"` in `download_gee_timeseries`, `download_gee_timeseries_drive`, `gee_tiles` and `create_annual_medoid` gave **the last clear observation of the year, not the medoid**, for every sensor. The images were sorted by a property that did not exist. On 3,600 pixels of Landsat (2023, 154 images), the old composite was the last clear image in all of them; the new one is the observation closest to Earth Engine's median in all of them. **Download annual composites made with 3.14 or earlier again.** There is no way back to the old result. `create_annual_medoid` now takes 31 December too. The `"stm"` and `"dense"` downloads and the STAC builders were not affected.
- **`end_date` from Earth Engine is included:** `download_gee_timeseries`, `download_gee_timeseries_drive`, `gee_tiles` and the `get_*_collection` functions used to stop the day before, so `end_date="2023-12-31"` left 31 December out. Now both days are in, as in the STAC builders. **If you pass the day after the period** (`"2024-01-01"` to end with 2023), pass `"2023-12-31"`: otherwise that day is read too, and `"annual"` and `"stm"` write a 2024 file from it.
- **Sentinel-2 from Earth Engine counts each overpass once:** where MGRS tiles overlap, an acquisition is in the collection two or three times. `"annual"` and `"stm"` now join the granules of the same date and orbit, as `"dense"` already did, and all three join them before the cloud mask, so a pixel has the mask of one granule. Results change only in the overlaps; `count` drops to the real number of dates.
- **Sentinel-2 `"dense"` from Earth Engine:** a year of images failed with "User memory limit exceeded". It now works.
- **`noise=` from Earth Engine:** it always failed on real data ("Invalid band name") and now works, for every sensor.
- **Sentinel-2 from STAC counts each overpass once:** `build_time_series`, `build_annual_composites`, `build_spectral_temporal_metrics` and `stac_tiles` read only the latest processing of each scene and join the overlapping granules of an overpass into one date. Before, the same acquisition could count up to four times. Cubes have fewer dates, and medians, percentiles, `count` and `n_clear` change. **Old result:** `merge_granules=False`. Landsat and HLS are not affected.
- **`cloud_cover_max=100` on the Planetary Computer:** the search failed on an empty query and now returns every scene.
- **Cirrus in `level2`:** `zeit.level2`, `level2_series` and `zeit level2` now flag cirrus (cloud state 3 of the `qai`) from the cirrus band, on Sentinel-2 and Landsat 8 and 9, as FORCE does. The default `qai` changes, and with it the masks of `load_level2_series`, `dst`, the aerosol's dark targets and `merge`. Without a DEM, high dry terrain is flagged too.
- **Old result:** `cirrus=False` (CLI: `--no-cirrus`). A `level2_series` folder written before is taken again with `level2_kw=dict(cirrus=False)`.

## Zeit 3.14

Zeit 3.14 is **backward-compatible with 3.13**: all new parameters default to `None` or the existing Landsat behavior, so existing calls return the same results.

- **Mask buffering (`buffer=`):** Available on `build_time_series`, `build_annual_composites`, `build_spectral_temporal_metrics`, `stac_tiles`, `download_gee_timeseries`, `download_gee_timeseries_drive`, and `gee_tiles`. Accepts a scalar distance in metres or a per-class dict. STAC uses FORCE's midpoint-circle truncation (`int(np.float32(m) / np.float32(res))`) with cross-chunk halos; Earth Engine applies `focalMax` server-side.
- **FORCE noise screening (`noise=(above, below)`):** Available on `build_time_series`, `build_annual_composites`, `build_spectral_temporal_metrics`, `stac_tiles`, and `download_gee_timeseries(..., composite_type="dense")`. Runs `zeit.screen_noise` on raw unmasked blue reflectance × 10000 after QA masking and `buffer=`, restoring coherent masked observations while dropping outliers (nodata is never restored).
- **Sentinel-2 and HLS v2.0 on Earth Engine:** `download_gee_timeseries`, `download_gee_timeseries_drive`, `compute_stm`, and `gee_tiles` now accept `sensor="sentinel2"` (`COPERNICUS/S2_SR_HARMONIZED` with Cloud Score+ `"cs_plus"`, `"scl"`, or `"both"`; `cs_band`, `cs_threshold`, `nir`) and `sensor="hls"` (`NASA/HLS/HLSL30/v002` + `NASA/HLS/HLSS30/v002` with `Fmask`). Optional `gee_tiles` keys are omitted from the tile recipe when unset / at default, so existing cache keys remain valid.
- **Rust speedups:** `buffer_mask` (`parallax::buffer`) now runs **229× / 193×** faster than FORCE 3.11.00 (18 ms / 6 ms vs 4,119 ms / 1,158 ms, 0 pixels differ), and zero-copy `screen_noise` tile scaling for STAC `u16` cubes runs in `0.507 s` at 6T (**1.15×** vs FORCE `0.582 s`) and `0.436 s` at 8T (**1.33×** vs FORCE 6T).

## Zeit 3.13: one cloud mask

Every function that masks observations with a quality band now follows one convention.

- **Default:** mask cloud, shadow, cirrus and snow, and the pixels without data. **Water is not masked.** Water masking hides burned areas that Fmask and Sen2Cor call water, reservoirs, floods, irrigated rice, rivers that move and the water indices. Add it with `mask=("cloud", "shadow", "cirrus", "snow", "water")`.
- **Opting out is explicit:** `mask="none"` (or an empty list) masks only the pixels without data. `apply_cloud_mask=False` in the STAC builders does not load the QA band at all.
- **Same classes and bits everywhere:** see the table in [`build_time_series`](../api/data.md#build_time_series).

The functions with their own QA logic keep it: `ccdc`, `sccd` and `run_ccdc*` (Fmask codes from `qa_to_fmask`), `tmask`, `coded` (`cloud_threshold`), the `"force"` rule, `level2` / `load_level2_series` / `level2_series` (FORCE's `SCREEN_QAI`), the `qc_*` weight functions, `sentinel2_resmerge`'s `clear=` and the `weights` of phenology and smoothing.

### What changed, function by function

| Function | Before (3.12 and earlier) | Now |
| :--- | :--- | :--- |
| `qa_mask(qa, "landsat_c2")` | fill, dilated cloud, cloud, shadow and snow bits clear | also cirrus (bit 2) and the clear bit (6) must be set |
| `qa_mask(qa, "scl")` | only 4, 5 and 6 kept | everything but 0, 1, 2, 3, 8, 9, 10 and 11 kept, so 7 (unclassified) is kept |
| `qa_mask(qa, "hls_fmask")` | bits 1 to 4 and 255 | also bit 0 (unused in HLS v2.0) |
| `qa_mask(qa, "fmask")` | 0 and 1 kept | unchanged, now with `mask=` |
| `load_raster(..., qa=)` | the rule of `qa_rule` | the same, plus `mask=` |
| `build_time_series` | did not mask unless `apply_cloud_mask=True` | masks by default when the collection has a known QA band; MODIS, Sentinel-1 and others are left as they are, without a warning |
| `build_time_series(dtype="uint16")` | an error with the mask | the masked digital numbers become 0, the integer cube's no data |
| `build_annual_composites`, `build_spectral_temporal_metrics`, `stac_tiles` | cloud, shadow, cirrus (and fill); snow clear | also snow |
| `download_gee_timeseries`, `download_gee_timeseries_drive`, `get_harmonized_collection`, `apply_cloud_mask`, `gee_tiles` | only bits 3 and 4 | the same rule as the STAC builders: also fill, dilated cloud, cirrus and snow |

### Getting the old results

| For | Use |
| :--- | :--- |
| The STAC builders of 3.12 and earlier (Landsat and Sentinel-2) | `mask=("cloud", "shadow", "cirrus")` |
| `build_time_series` without a mask | `apply_cloud_mask=False` |
| Only the pixels without data masked | `mask="none"` |
| LT-GEE's masks | `mask=("cloud", "shadow", "snow")` |

The Earth Engine downloads' old rule (bits 3 and 4 only) has no equivalent name. Use `mask=("cloud", "shadow")` for the nearest rule, which also masks the dilated cloud and the fill.

### Cached tiles

The tile recipe key includes the Zeit version, so the tiles cached by 3.12 or earlier are rebuilt on the first run.

### Python 3.11 or newer

Zeit 3.13 needs Python 3.11 or newer. Python 3.9 and 3.10 have reached their end of life, and no wheels are built for them. On an older Python, `pip` keeps installing Zeit 3.12.
