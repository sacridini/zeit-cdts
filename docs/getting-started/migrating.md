# Upgrading

<p class="lead">Notes on the releases that change what a call returns. Each section lists the old and the new behaviour and how to get the old one back.</p>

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
