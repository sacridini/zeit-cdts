# API Reference

<p class="lead">Every public function and class, with its signature, parameters and an example. Signatures on these pages are generated from the code, so they always match the installed version.</p>

!!! tip "How to import"
    `import zeit` gives you the most used functions at the top level (`zeit.landtrendr`, `zeit.save_raster`, …) and registers the `.zeit` xarray accessor. Everything else lives in submodules (`zeit.twdtw`, `zeit.segmentation`, `zeit.ai`, …), shown in each signature.

<div class="grid cards" markdown>

-   :material-database-arrow-down-outline:{ .lg .middle } **[Data & I/O](data.md)**

    ---

    STAC and Earth Engine cubes, local files, compositing, GeoTIFF I/O, QA weights.

-   :material-vector-combine:{ .lg .middle } **[Embeddings](embeddings.md)**

    ---

    TESSERA and AlphaEarth yearly embeddings as cubes; similarity search; change from year to year.

-   :material-auto-fix:{ .lg .middle } **[Pre-processing](preprocessing.md)**

    ---

    Tmask cloud masking, Whittaker and Savitzky-Golay smoothing, spike removal.

-   :material-chart-timeline-variant-shimmer:{ .lg .middle } **[Change Detection](change-detection.md)**

    ---

    LandTrendr, CCDC, BFAST, BFAST Monitor, BFAST Lite, CODED, event extraction and agreement; the Sentinel-1 omnibus test and speckle filters.

-   :material-chart-bell-curve-cumulative:{ .lg .middle } **[Time-Series Analysis](time-series.md)**

    ---

    Mann-Kendall trends, phenology, TWDTW, SNIC segmentation, SOM clustering.

-   :material-filter-outline:{ .lg .middle } **[Post-processing](post-processing.md)**

    ---

    Spatial and segment filters, active sampling, classification, AOA, water masks.

-   :material-check-decagram-outline:{ .lg .middle } **[Validation](validation.md)**

    ---

    Stratified samples, labelling points by eye, accuracies and error-adjusted areas with confidence intervals.

-   :material-map-search-outline:{ .lg .middle } **[Visualisation](plot.md)**

    ---

    `zeit.plot`: a fast time-series viewer, pixel inspector, basemaps and static figures.

-   :material-brain:{ .lg .middle } **[Deep Learning](ai.md)**

    ---

    TempCNN, LightTAE, Presto, U-TAE, Siamese and foundation models; datasets and losses.

-   :material-grid:{ .lg .middle } **[Xarray Accessor](xarray.md)**

    ---

    `DataArray.zeit.*`: every algorithm on lazy Dask cubes, and Zarr output.

-   :material-lan:{ .lg .middle } **[Many Tiles & Helpers](parallel.md)**

    ---

    A folder of tiles on this computer and on others of the local network, resumable.

-   :material-console:{ .lg .middle } **[Command Line](../cli.md)**

    ---

    The core algorithms as `zeit` subcommands, for scripts and HPC jobs.

</div>

## All functions

<div class="api-index" markdown>

| Function | What it does |
| :--- | :--- |
| **Data & I/O** | |
| [`build_time_series`](data.md#build_time_series) | Lazy cube from a STAC catalog |
| [`build_annual_composites`](data.md#build_annual_composites) | Cloud-masked annual composites from a STAC catalog (LandTrendr input) |
| [`download_gee_timeseries`](data.md#download_gee_timeseries) | Harmonised Landsat, Sentinel-2 (Cloud Score+/SCL), HLS v2.0 and Sentinel-1 composites from Earth Engine |
| [`download_gee_timeseries_drive`](data.md#download_gee_timeseries_drive) | Batch-export annual composites (medoid for Landsat, Sentinel-2 and HLS, mean for Sentinel-1) via Google Drive and download locally |
| [`compute_stm`](data.md#compute_stm) | Compute spectral temporal metrics on an Earth Engine `ee.ImageCollection` |
| [`download_gee_image`](data.md#download_gee_image) / [`resolve_roi`](data.md#resolve_roi) | Download any `ee.Image`; turn tile ids, files or boxes into an area |
| [`regularize_time_series`](data.md#regularize_time_series) | Median, medoid or clearest-date composites at a fixed step, gaps filled |
| [`load_raster`](data.md#load_raster) / [`save_raster`](data.md#save_raster) | Read any time series as a georeferenced cube (scale and offset, bands by role, quality band, pixel windows) / write GeoTIFFs (with class names and colours) |
| [`load_force_ard`](data.md#load_force_ard) | FORCE's Level 2 ARD datacube as one lazy cube: tiles (list, `.til` or ranges), sensors, date and day-of-year windows, bands by FORCE's names, the QAI screening and the noise filter in FORCE's order |
| [`build_spectral_temporal_metrics`](data.md#build_spectral_temporal_metrics) | Spectral-temporal metrics of a STAC collection for each year: percentiles, means and other statistics of bands and indices |
| [`compute_indices`](data.md#compute_indices) | Spectral indices (NDVI, NBR, EVI and others) and radar indices (`VHVV`, `RVI`) of a cube |
| [`datacube_grid`](data.md#datacube_grid) | The grid of a FORCE datacube: read from a folder or `datacube-definition.prj`, built from a projection, origin and tile size as `force-cube-init` does, or one of FORCE's GLANCE-7 continents (`datacube_continents` chooses them for a scene) |
| [`to_force_cube`](data.md#to_force_cube) | A Level 2 scene reprojected to a datacube grid and cut into FORCE's tiles (`DO_REPROJ`, `DO_TILE` of `force-l2ps`), GLANCE-7 continents, `MAX_CLOUD_COVER_TILE`, merge of the same day |
| [`save_force_tsa`](data.md#save_force_tsa) | Zeit's TSA products in FORCE's format: tiles of the datacube grid, `..._HL_TSA_<TARGET>_<INDEX>_<PRODUCT>.tif` names, int16 truncated as C, band descriptions and metadata of FORCE, ZSTD |
| [`force_tsa`](data.md#force_tsa) | A FORCE TSA `.prm` run by Zeit: each tile read, computed in blocks and written under FORCE's file names; parameters Zeit cannot run are refused by name before anything is written; `zeit force-tsa` |
| [`build_vrt`](data.md#build_vrt) | A VRT of tiles mosaicked and bands stacked, without GDAL's Python bindings |
| [`nd`](data.md#nd) / [`normalized_difference`](data.md#nd) | The normalized difference of two bands, NaN where their sum is 0 |
| [`qa_mask`](data.md#qa_mask) | The observations a quality band keeps (Fmask, Landsat C2, SCL, HLS, FORCE QAI, with the flags of a `SCREEN_QAI`) as a boolean mask |
| [`qa_to_fmask`](data.md#qa_to_fmask) | The Fmask codes of a quality band (Landsat C2, SCL, HLS, FORCE QAI), for the `qa=` of CCDC and S-CCD |
| [`get_georef`](data.md#get_georef) | CRS and transform of a raster or cube |
| [`qc_sentinel2_scl`](data.md#qc_sentinel2_scl), [`qc_modis_summary`](data.md#qc_modis_summary), [`qc_modis_state`](data.md#qc_modis_state) | QA bands to observation weights |
| **Embeddings** | |
| [`load_embeddings`](embeddings.md#load_embeddings) | TESSERA or AlphaEarth embeddings of a region as a `(time, band, y, x)` cube |
| [`similarity`](embeddings.md#similarity) | Where (and when) pixels look like reference samples |
| [`embedding_change`](embeddings.md#embedding_change) | How far each pixel's embedding moved from year to year (events with `extract_events`) |
| **Pre-processing** | |
| [`nbar`](preprocessing.md#nbar) | Nadir BRDF-adjusted reflectance by the c-factor (Roy et al. 2016, 2017), from the per-pixel sun and view angles: HLS's view-angle step, before `bandpass_adjust` |
| [`sentinel2_angles`](preprocessing.md#sentinel2_angles) | The sun and view angles of every pixel of a Sentinel-2 cube, for `nbar` |
| [`coregister`](preprocessing.md#coregister) | Moves each date of a cube to fit a reference image by the phase correlation of one window (AROSICS' global `COREG`, Scheffler et al. 2017), with each date's shift, reliability and similarity |
| [`coregister_local`](preprocessing.md#coregister_local) | Warps each date of a cube to fit a reference image by the shifts of a grid of tie points, filtered by reliability, similarity and RANSAC (AROSICS' `COREG_LOCAL`), with a thin plate spline or a polynomial from GDAL, and the table of the tie points |
| [`topographic_correction`](preprocessing.md#topographic_correction) | Takes the relief's illumination out of reflectance with a DEM and the sun: C-correction (Teillet et al. 1982) or SCS+C (Soenen et al. 2005), Horn's slope and aspect |
| [`bandpass_adjust`](preprocessing.md#bandpass_adjust) | Sentinel-2 (and Landsat 5/7) on Landsat 8's bands: HLS's bandpass step, for L2A cubes (HLS itself: [`build_time_series`](data.md#build_time_series)) |
| [`spectral_adjust`](preprocessing.md#spectral_adjust) | Landsat 4-9 and MODIS on Sentinel-2A's ten bands, the red edge predicted: FORCE's spectral adjustment |
| [`tasseled_cap`](preprocessing.md#tasseled_cap) | Tasseled Cap brightness, greenness, wetness (and FORCE's disturbance): Crist 1985 as FORCE, or each sensor's matrix |
| [`mnf`](preprocessing.md#mnf) | Minimum Noise Fraction components of a multiband image, highest SNR first, the noise from neighbouring pixels (Green et al. 1988; `mnf_fit`, `inverse_mnf`, `mnf_denoise` and `MNFTransform` fit, invert, denoise and keep it) |
| [`improphe`](preprocessing.md#improphe) | Sharpens a coarse field or the scenes of a coarser sensor with the finer sensor's seasonal means: FORCE's CF-ImproPhe and L2-ImproPhe (Frantz et al. 2016) |
| [`sentinel2_resmerge`](preprocessing.md#sentinel2_resmerge) | The 20 m bands of Sentinel-2 at 10 m, by a moving-window regression, an ImproPhe-like weighted mean or STARFM on the 10 m green, red and NIR: FORCE's resolution merge |
| [`starfm`](preprocessing.md#starfm) | STARFM spatiotemporal fusion (Gao et al. 2006, as FORCE's `starfm()`): the fine image of a date that only a coarse product covers, from pairs of fine and coarse images |
| [`fuse_starfm`](preprocessing.md#fuse_starfm) | STARFM fusion of a fine series (Landsat, HLS, Sentinel-2) and a coarse one in its own grid (MODIS), from the paper (Gao et al. 2006): the fine image of every coarse date, clouds filled on the fine dates
| [`fuse_estarfm`](preprocessing.md#fuse_estarfm) | ESTARFM fusion from two pairs (Zhu et al. 2010): neighbours similar on both dates, correlation weights, a conversion coefficient from a regression, temporal weights
| [`fusion_plan`](preprocessing.md#fusion_plan) | The pairs and the dates a fusion would use, as a table, without running it
| [`pansharpen`](preprocessing.md#pansharpen) | Multispectral bands on the grid of a finer panchromatic band, for any sensor and any ratio above 1 (CBERS-4A WPM, Landsat 8 band 8, ...): Brovey, Gram-Schmidt adaptive (GSA), high-pass filter and principal components, written from the papers |
| [`level2`](preprocessing.md#level2) | A Sentinel-2 Level 1C or Landsat 4-9 Level 1 scene to surface reflectance: FORCE's `force-l2ps` for one image, with Zeit's Fmask (Landsat: validated on synthetic scenes, not yet on a real one) |
| [`level2_series`](preprocessing.md#level2_series) | `find_l1c`, `download_l1c` and `level2` over the scenes of a tile, one at a time and resumable, as one lazy `(time, band, y, x)` reflectance cube |
| [`load_level2_series`](preprocessing.md#load_level2_series) | The scenes written by `level2_series` as that cube again: float32 reflectance x 10000, NaN for the fill and the QAI's default screening |
| [`find_l1c`](preprocessing.md#find_l1c) | Sentinel-2 Level 1C products of a tile or a box in Earth Search, as a table by date with cloud cover and baseline |
| [`download_l1c`](preprocessing.md#download_l1c) | The `.SAFE` of a product (what `level2` reads) from the public Google Cloud bucket, with MD5 checks and resume |
| [`download_dem`](preprocessing.md#download_dem) | The Copernicus GLO-30 DEM of a scene or a box as one GeoTIFF, mosaicked in the geometry of the source |
| [`find_landsat_l1`](preprocessing.md#find_landsat_l1) | Landsat 4-9 Collection 2 Level 1 products of a WRS-2 path and row or a box in the STAC of USGS LandsatLook, with FORCE's tier, as a table by date |
| [`download_landsat_l1`](preprocessing.md#download_landsat_l1) | The MTL and band files of a Landsat Level 1 product from the requester-pays AWS bucket `usgs-landsat` (needs `requester_pays=True` and AWS credentials), with checks and resume |
| [`read_landsat_l1`](preprocessing.md#read_landsat_l1) | A Landsat Level 1 folder as FORCE reads it: the MTL descriptor, the DNs, the TOA reflectance and the brightness temperature as `int16` |
| [`tmask`](preprocessing.md#tmask) | Time-series cloud and shadow detection of a cube |
| [`parallax_clouds`](preprocessing.md#parallax_clouds) | Sentinel-2 clouds from the potential cloud pixels by the parallax test (Cloud Displacement Index): FORCE's `cloud_parallax` (Frantz et al. 2018) |
| [`cloud_displacement_index`](preprocessing.md#cloud_displacement_index) | The Cloud Displacement Index of Sentinel-2 on the 20 m grid |
| [`buffer_mask`](preprocessing.md#buffer_mask) | Buffers a boolean mask by a distance with FORCE's midpoint circle (its cloud buffer) |
| [`smooth`](preprocessing.md#smooth) | Whittaker (uneven dates, gaps, weights) or Savitzky-Golay smoothing of a cube or series |
| [`unmix`](preprocessing.md#unmix) | Fractions of green vegetation, NPV, soil, shade, cloud; the NDFI |
| [`desawtooth`](preprocessing.md#desawtooth) | LandTrendr spike removal |
| **Change detection** | |
| [`landtrendr`](change-detection.md#landtrendr) | LandTrendr on a file, cube, array or single pixel |
| [`extract_events`](change-detection.md#extract_events) | One event per pixel, the same maps for every change algorithm (and for embedding change) |
| [`recovery_metrics`](change-detection.md#recovery_metrics) | Recovery after a disturbance: Y2R, R80P, RRI, ARI, YrYr |
| [`agreement`](change-detection.md#agreement) | Where and when several change maps agree |
| [`apply_vertices`](change-detection.md#apply_vertices) | Fit another band to the same vertices |
| [`ccdc`](change-detection.md#ccdc) | CCDC on a file, cube, array or single pixel |
| [`sccd`](change-detection.md#sccd) | Stochastic CCDC (S-CCD): CCDC updated by a Kalman filter, with the near-real-time state of each pixel |
| [`predict_synthetic_image`](change-detection.md#predict_synthetic_image) | Evaluate CCDC (and S-CCD) models on any date |
| [`bfast_monitor`](change-detection.md#bfast_monitor) | Near-real-time monitoring, on a file, cube, array or single pixel |
| [`bfast_lite`](change-detection.md#bfast_lite) | Optimal multiple breakpoints |
| [`bfast`](change-detection.md#bfast) | Trend and seasonal breaks |
| [`coded`](change-detection.md#coded) | Forest degradation and deforestation from the NDFI (CODED) |
| [`ewmacd`](change-detection.md#ewmacd) | Monitoring of irregular series with EWMA control charts (EWMACD): disturbance, recovery, gain |
| [`monitor`](change-detection.md#monitor) | Continuous monitoring from a saved state, with EWMACD, S-CCD or CUSUM on every pixel: each new image gives the map of alerts (experimental) |
| [`open_monitor`](change-detection.md#open_monitor) | The monitor saved in a folder, at its last state or an earlier one |
| [`Monitor`](change-detection.md#monitor-class) | The saved state: `update`, `save`, `alerts` |
| [`start_monitors`](change-detection.md#start_monitors) | One monitor per tile, over a folder of tiles (experimental) |
| [`update_monitors`](change-detection.md#update_monitors) | The new images of many tiles given to their monitors, catching up what was missed (experimental) |
| [`AlertLog`](change-detection.md#alertlog), [`alert_events`](change-detection.md#alert_events) | The alerts of a monitor as events: polygons with a lasting id, that grow from one update to the next (experimental) |
| [`confirm_alerts`](change-detection.md#confirm_alerts) | S-CCD on the alerted pixels alone, a second opinion on the alerts of a cheaper monitor (experimental) |
| [`spatial_normalize`](change-detection.md#spatial_normalize) | Each date compared with the forest around each pixel, to run before a detector: a common drought or season disappears, a clearing stays |
| [`beast`](change-detection.md#beast) | Bayesian changepoints, season and trend (BEAST): their probabilities and credible intervals |
| [`cva`](change-detection.md#cva) | Change vector analysis of two dates: magnitude and direction (compressed, polar or sign sectors), fixed, Otsu or EM threshold |
| [`imad`](change-detection.md#imad) | Iteratively re-weighted MAD (iMAD) between two dates: change images and the probability of no change, no radiometric normalization needed |
| [`radcal`](change-detection.md#radcal) | Relative radiometric normalization to a reference date by the invariant pixels of iMAD, with the tests of the fit |
| [`omnibus`](change-detection.md#omnibus) / [`estimate_enl`](change-detection.md#estimate_enl) | The omnibus change test for Sentinel-1 series: dates, directions and p-values of the changes; the equivalent number of looks |
| [`to_db`](change-detection.md#to_db) / [`from_db`](change-detection.md#from_db) | Radar backscatter from linear power to decibels and back |
| [`speckle_filter`](change-detection.md#speckle_filter) | Speckle filters for radar in linear power: Quegan and Yu over the series, Lee and refined Lee on each date |
| **Time-series analysis** | |
| [`mann_kendall`](time-series.md#mann_kendall) | Trend test and Theil-Sen slope |
| [`ar_trend`](time-series.md#ar_trend) | Trend with AR(1) errors and its t-test (remotePARTS) |
| [`parts`](time-series.md#parts) | Regional test of the trends: mean, classes, covariates (PARTS) |
| [`emerging_hotspots`](time-series.md#emerging_hotspots) | Emerging hot spot analysis: Getis-Ord Gi* of every date and its trend, ESRI's patterns |
| [`eof`](time-series.md#eof) | Temporal EOFs (principal components) of a cube: maps, PCs, North's test, varimax, for cubes larger than the memory |
| [`lagged_correlation`](time-series.md#lagged_correlation) / [`fdr`](time-series.md#fdr) | Correlation of every pixel with a driver at several lags, with the effective sample size, and the false discovery rate |
| [`temporal_metrics`](time-series.md#temporal_metrics) | Spectral-temporal metrics by year, quarter, month, week or day, as FORCE's STM and folds |
| [`linear_trend`](time-series.md#linear_trend) / [`cat`](time-series.md#cat) | FORCE's linear trend of each pixel's series, and its CAT: the greatest change and the trend around it |
| [`clear_observations`](time-series.md#clear_observations) | FORCE's CSO: the clear-sky observations of each pixel in windows of months, and the gaps between them |
| [`polar_metrics`](time-series.md#polar_metrics) | FORCE's polar metrics: the land surface phenology of each season |
| [`polar_coordinates`](time-series.md#polar_coordinates) | FORCE's PCT (PCX, PCY): each step of a series as a point on the circle of the polar metrics, `value * cos` and `sin` of the day of the year |
| [`screen_noise`](time-series.md#screen_noise) | FORCE's noise filter of the quality screening (`ABOVE_NOISE`, `BELOW_NOISE`): drops outliers of a series and restores the masked observations that fit it |
| [`phenology`](time-series.md#phenology) | 19 phenology metrics per year or season |
| [`twdtw`](time-series.md#twdtw) | Classification by time-weighted DTW, on a file, cube or single pixel |
| [`snic`](time-series.md#snic) / [`snic_to_polygons`](time-series.md#snic_to_polygons) / [`snic_grid`](time-series.md#snic_grid) | Superpixel segmentation of a map or cube, and its polygons |
| [`fields`](time-series.md#fields) / [`fields_tiled`](time-series.md#fields_tiled) / [`fields_to_polygons`](time-series.md#fields_to_polygons) / [`edge_gradient`](time-series.md#edge_gradient) / [`stochastic_watershed`](time-series.md#stochastic_watershed) / [`watershed`](time-series.md#watershed) | Field boundaries by the stochastic watershed (also by overlapping tiles, for rasters too large for one call), and their polygons |
| [`texture`](time-series.md#texture) | GLCM and window texture features of a map or a cube's summary |
| [`som`](time-series.md#som) | Self-organizing map clusters of a map or cube, with each neuron's prototype |
| [`clean_samples`](time-series.md#clean_samples) | Flag labelled samples whose class is not their SOM neuron's |
| [`SOM`](time-series.md#som_1) | The SOM engine, online and batch (bit-exact `minisom` port) |
| **Post-processing** | |
| [`apply_mmu_filter`](post-processing.md#apply_mmu_filter) | Remove patches below a minimum size |
| [`apply_majority_filter`](post-processing.md#apply_majority_filter) / [`apply_bayesian_filter`](post-processing.md#apply_bayesian_filter) | Smooth class maps |
| [`mmu_sieve`](post-processing.md#mmu_sieve) | Merge patches below a minimum size into their neighbours |
| [`smooth_probs`](post-processing.md#smooth_probs) | Bayesian smoothing of class probabilities (sits_smooth) |
| [`smooth_segments`](post-processing.md#smooth_segments) / [`segment_variance`](post-processing.md#segment_variance) / [`label_segments`](post-processing.md#label_segments) | Segment-based Bayesian smoothing, logit variance and object labelling (mean, median, majority, entropy) |
| [`desawtooth_classes`](post-processing.md#desawtooth_classes) | Remove short excursions from class series (A B A → A A A) |
| [`pixel_area`](post-processing.md#pixel_area) / [`rasterize`](post-processing.md#rasterize) / [`polygonize`](post-processing.md#polygonize) | The area of each pixel (geodesic), a layer burned on a grid, a map's patches as polygons |
| [`zonal_stats`](post-processing.md#zonal_stats) / [`zonal_areas`](post-processing.md#zonal_areas) | Statistics, class areas and transitions of maps in each zone of a layer |
| [`train_classifier`](post-processing.md#train_classifier) / [`classify`](post-processing.md#classify) | Train at sample points, classify any cube, metrics or CCDC models |
| [`aoa`](post-processing.md#aoa) / [`train_di`](post-processing.md#train_di) | Area of applicability of a model: dissimilarity index to the training data (CAST) |
| [`error_profile`](post-processing.md#error_profile) | A model's error against the DI and the map of the error to expect (CAST's errorProfiles) |
| [`sample_uncertainty`](post-processing.md#sample_uncertainty) / [`sample_confidence`](post-processing.md#sample_confidence) | 2-D spatial active sampling with Chebyshev spacing: uncertain/DI targets and per-class confident cores |
| [`spatial_folds`](post-processing.md#spatial_folds) / [`autocorrelation_range`](post-processing.md#autocorrelation_range) | Spatial cross-validation folds: blocks, buffer, clusters (blockCV); the range of a map's autocorrelation |
| [`extract_water_mask`](post-processing.md#extract_water_mask) | Water mask from CCDC |
| **Validation** | |
| [`sampling_design`](validation.md#sampling_design) | Sample size and allocation per stratum (Olofsson et al. 2014) |
| [`stratified_sample`](validation.md#stratified_sample) | Stratified random points of a map |
| [`interpret`](validation.md#interpret) | Label reference points by eye: chips, series, keyboard, review |
| [`accuracy`](validation.md#accuracy) | Accuracies and error-adjusted areas with confidence intervals (direct, difference or ratio estimator) |
| [`transitions`](validation.md#transitions) | The area of each transition between two dates of a map of classes, with its interval |
| [`segmentation_accuracy`](validation.md#segmentation_accuracy) | Boundary, object (over/under-segmentation, IoU) and size accuracy of a field segmentation against a reference |
| **Visualisation** | |
| [`plot`](plot.md#plot) | Any cube, map, result or pixel: interactive viewer in a notebook or window, or a matplotlib figure |
| **Deep learning** (`zeit.ai`) | |
| [`ai.samples`](ai.md#samples), [`ai.train`](ai.md#train), [`ai.predict`](ai.md#predict) | From a cube and labelled samples to a map with a deep learning model |
| [`ai.save`](ai.md#save), [`ai.load`](ai.md#load) | Keep a trained model with what prediction checks |
| [`TempCNN`](ai.md#tempcnn), [`LightTAE`](ai.md#lighttae), [`LTAE`](ai.md#ltae) | Pixel time-series classifiers |
| [`Presto`](ai.md#presto), [`presto_embeddings`](ai.md#presto_embeddings) | Pretrained pixel model; embeddings of a cube |
| [`UTAE`](ai.md#utae) | Spatio-temporal patch segmentation |
| [`SiameseChangeDetector`](ai.md#siamesechangedetector) | Two-date change detection |
| [`Prithvi`](ai.md#prithvi) | Prithvi-EO-2.0 foundation model, fine-tuned to a class per pixel |
| [`STACCubeDataset`](ai.md#staccubedataset) | Windows that cover a lazy cube, for a loop of your own |
| [`FocalLoss`](ai.md#focalloss), [`TverskyLoss`](ai.md#tverskyloss), [`ContrastiveSiameseLoss`](ai.md#contrastivesiameseloss) | Losses for imbalanced data |
| **Many tiles & helpers** | |
| [`run_tiles`](parallel.md#run_tiles) | A command on every tile of a folder, here and on helpers; resumes where it stopped |
| [`run_worker`](parallel.md#run_worker) | Lend this computer to the group: wait for tiles and process them |
| [`invite_helpers`](parallel.md#invite_helpers) | A code with which other computers join the group |
| [`fetch_tiles`](parallel.md#fetch_tiles) / [`fetch_weights`](parallel.md#fetch_weights) | Download tiles or model weights beforehand, for compute nodes without internet |
| [`doctor`](parallel.md#doctor) | What zeit finds on this computer: threads, batch job, caches, services and versions |
| [`tile_urls`](parallel.md#tile_urls), [`stac_tiles`](parallel.md#stac_tiles), [`gee_tiles`](parallel.md#gee_tiles) | Tiles each computer downloads or builds for itself |

</div>
