# Against the Original Implementations

This page compares Zeit's newer ports against their published reference implementations on the same inputs: the R and Python ports (emerging hot spots, recovery metrics, EWMACD, spectral unmixing, Bayesian smoothing, area of applicability, BEAST, AR(1) trends and PARTS, autocorrelation range, kNNDM spatial folds, error profiles, S-CCD, EOFs and lagged correlation, MNF vs SPy, topographic correction, global and local co-registration vs AROSICS, iMAD/radcal/omnibus vs Canty, and spatiotemporal fusion vs ESTARFM) **and the full suite of FORCE 3.11.00 ports** (Sentinel-2 Level 1C → Level 2 atmospheric correction, datacube tiling, TSA, `.prm` executor, noise filter, spectral adjustment, Tasseled Cap, ImproPhe, resolution merge and STARFM, and parallax clouds and buffers). The timing chart below and `benchmarks/results/vs-originals.json` cover the scripted timing runs in `benchmarks/vs_originals/`, while the C-harness and whole-scene FORCE parity tables are recorded directly in each section below.

---

## At a glance

<div class="bm-chart-card">
<p class="bm-chart-title">Time of the original and of Zeit, on the largest workload of each benchmark</p>
<p class="bm-chart-sub">Log scale. The originals are timed inside R (pyxccd inside Python), without loading R and its packages. Zeit is the best of three runs. Hover over (or tab to) a row for the exact numbers and the agreement.</p>
<div class="bm-chart-legend">
<span><i style="background:var(--bm-ref)"></i>Original</span>
<span><i style="background:var(--bm-gpu-lo)"></i>Zeit, 1 thread</span>
<span><i style="background:var(--bm-zeit)"></i>Zeit, 19 threads (8 for the AR(1) trends, PARTS and the spatial cross-validation)</span>
</div>
<div class="bm-chart-scroll">
--8<-- "docs/assets/charts/vs_originals.svg"
</div>
</div>

On one thread, Zeit is 3× (the area of applicability with 8 predictors) to 30,000× (emerging hot spots) faster than the original, and the outputs compared agree to floating-point rounding (for the unmixing, to the tolerance at which the original's solver stops). Compiled loops against R's per-pixel ones account for most of the gain on one thread; the threads multiply it where there is enough work to share. BEAST is the exception: its original is already C, multithreaded and vectorized, and Zeit, a port of its generic kernels, is 1.5× to 1.9× faster on a cube and slower on one series.

---

## Results

Times of the call alone (see [Protocol](#protocol)); "1 thread" and "19 threads" (8 for the AR(1) trends, PARTS and the spatial cross-validation) are Zeit's, and the speedups are the original's time over Zeit's. The agreement is checked by the script on every run, which fails if it does not hold.

### Emerging hot spots vs sfdep

`zeit.emerging_hotspots` against the R package **sfdep 0.2.5**'s `emerging_hotspot_analysis` (queen neighbours, a time lag of 1), on a grid of cells with 12 dates of values. A square of cells gets a trend added over the dates.

| Workload | sfdep | Zeit, 1 thread | Zeit, 19 threads | Speedup (1 / 19) | Agreement |
|:---|---:|---:|---:|:---:|:---|
| 20 × 20 cells, 199 permutations | 24.3 s | 1.2 ms | 1.8 ms | 20,883× / 13,308× | Gi* max diff 3.6e-15 |
| 50 × 50 cells, 199 permutations | 804 s (13.4 min) | 7.1 ms | 4.5 ms | 112,995× / 179,860× | Gi* max diff 1.8e-14 |
| 20 × 20 cells, 9 permutations | 1.39 s | 1.3 ms | 1.6 ms | 1,088× / 876× | Gi* max diff 3.6e-15 |
| 50 × 50 cells, 9 permutations | 28.4 s | 4.3 ms | 2.4 ms | 6,594× / 11,888× | Gi* max diff 1.8e-14 |
| 100 × 100 cells, 9 permutations | 520 s (8.7 min) | 17.1 ms | 6.0 ms | 30,481× / 86,056× | Gi* max diff 2.0e-14 |

**How they were checked.** The Getis-Ord Gi* of every cell and date, which sfdep returns with `include_gi = TRUE`, is compared with Zeit's (`zeit._core.hotspots.gi_star`, the same as `emerging_hotspots` computes); the script fails if they differ by more than 1e-10.

!!! warning "Not the same work"
    sfdep takes the significance of each Gi* from permutations (199 by default), and that is most of its time; Zeit takes it from the normal distribution of the Gi*, with no permutations. The two therefore classify some cells differently (sfdep also has rules of its own for the patterns; see [`emerging_hotspots`](../api/time-series.md#emerging_hotspots)), and the speedups compare two ways of answering the question, not one algorithm in two languages. With 9 permutations, sfdep's time is mostly its own. On the smallest grid, 19 threads are slower than one: there is too little work to share.

### Recovery metrics vs RecoverMetricsR

`zeit.recovery_metrics` against the R package **RecoverMetricsR 0.1.0** (GPL-3; run as a black box): `compute_recovery_metrics` (RRI, R80P, YrYr; pre-window 2, post-window 5) and `compute_recovery_time` (years to 80% of the pre-disturbance mean), on an annual series of 21 years (2000–2020), every pixel disturbed in 2010 and regrowing steadily.

| Workload | RecoverMetricsR | Zeit, 1 thread | Zeit, 19 threads | Speedup (1 / 19) | Agreement |
|:---|---:|---:|---:|:---:|:---|
| 200 × 200 px × 21 years | 1.81 s | 7.5 ms | 6.1 ms | 243× / 298× | max rel. diff 5.9e-8 |
| 1000 × 1000 px × 21 years | 52.4 s | 98 ms | 61 ms | 535× / 861× | max rel. diff 6.0e-8 |

**How they were checked.** The four layers (RRI, R80P, YrYr, years to recovery) of every pixel, with the same pixels missing in both, to a relative difference of 1e-6. RecoverMetricsR takes the best of the 5 years after the trough where Zeit (Frazier et al. 2018) takes years 4 and 5, and counts the years to recovery from the year after the trough: on steady regrowths these give the same values, so the series are built that way. The remaining difference is float32's precision, Zeit's output type. The time of RecoverMetricsR is of both calls together.

### EWMACD vs Brooks' script

Zeit's EWMACD against **Brooks' EWMACD v1.3.0 script** (Brooks et al. 2014; `EWMACD v1.3.0.r`, published without a licence: the benchmark runs it from a path you give and never copies it), its per-pixel function `EWMACD.pixel.for.rasterEngine` applied to every pixel, as its `rasterEngine` does. Irregular dates over 2005–2012, seasonal pixels with noise, clouds and, in a third of them, a disturbance; 2 harmonics, lambda 0.3, persistence 1, training 2005–2008.

| Workload | Brooks' script | Zeit, 1 thread | Zeit, 19 threads | Speedup (1 / 19) | Agreement |
|:---|---:|---:|---:|:---:|:---|
| 1,000 px × 75 dates | 0.30 s | 4.8 ms | 0.84 ms | 62× / 356× | the same flags |
| 10,000 px × 71 dates | 2.75 s | 55 ms | 6.6 ms | 50× / 417× | the same flags |

**How they were checked.** The flags of every pixel and date are identical (the script fails on any difference). The Zeit side is the Rust core that `zeit.ewmacd` runs (`_core.ewmacd.ewmacd_batch`), timed without the wrapper's handling of the cube. With a persistence above 1 the two differ on a few dates after the first disturbance (see [`ewmacd`](../api/change-detection.md#ewmacd)), so the benchmark uses 1. The two workloads have 75 and 71 dates because each draws its own irregular dates.

### S-CCD vs pyxccd

[`zeit.sccd`](../api/change-detection.md#sccd) against **pyxccd 1.1.0**'s `sccd_detect`, the implementation of S-CCD's authors (Ye et al. 2021; Apache-2.0; Zeit's S-CCD is written from the paper, and pyxccd is run as a black box in an environment of its own). pyxccd is called pixel by pixel, as its API does. Two workloads: 4096 pixels of a Landsat Collection 2 stack of Rondonia (2020–2026, the 61 dates of the path these pixels are on), and 1000 synthetic pixels of 35 years every 8 days, a third of the dates cloudy and a third of the pixels with a change: the long series S-CCD was made for. The same pixels also go through Zeit's own [`ccdc`](../api/change-detection.md#ccdc), to time S-CCD's claim, a Kalman update per observation instead of a lasso refit.

| Workload | pyxccd | Zeit, 1 thread | Zeit, 19 threads | Speedup (1 / 19) | Agreement |
|:---|---:|---:|---:|:---:|:---|
| 4096 px × 61 dates (Rondonia) | 10.1 s | 1.10 s | 0.196 s | 9× / 52× | same number of breaks 85%; pyxccd's breaks within 1 obs. 76% |
| 1000 px × 1598 dates (synthetic) | 22.0 s | 1.16 s | 0.142 s | 19× / 155× | same number of breaks 100%; breaks within 1 obs. 100% |

| Workload | Zeit's CCDC, 1 thread | Zeit's S-CCD, 1 thread | CCDC, 19 threads | S-CCD, 19 threads | S-CCD's speedup (1 / 19) |
|:---|---:|---:|---:|---:|:---:|
| 4096 px × 61 dates (Rondonia) | 1.50 s | 1.10 s | 0.208 s | 0.196 s | 1.4× / 1.1× |
| 1000 px × 1598 dates (synthetic) | 12.1 s | 1.16 s | 1.43 s | 0.142 s | 10× / 10× |

**How they were checked.** The script compares the break dates of every pixel: the share of pixels with as many breaks in both, and the share of pyxccd's breaks with one of Zeit's within one clear observation. On the synthetic changes the two agree on every break; on Rondonia, where many statistics are near the threshold, they agree on most, for reasons given in [Fidelity](fidelity.md#9-newer-ports-against-their-originals). The Zeit side is the Rust core that `zeit.sccd` runs (`_core.sccd.sccd_batch`). On the short Rondonia series most of the work is the initialisation that S-CCD shares with CCDC (the lasso fits of the stability test), so S-CCD is only a little faster; on 35 years of observations the Kalman updates replace CCDC's refits and S-CCD is ten times faster, more than the paper's 3–5×. These timings were taken while other builds ran on the machine: over three runs, pyxccd took 5.5–10.1 s on Rondonia and 15.8–22.0 s on the synthetic series, and Zeit varied by up to 2× too, so the speedups are good to a factor of about 2. The Rondonia stack interleaves two Landsat paths; the dates of the other path, with no data in these pixels, are left out, because CCDC refuses a pixel with data on less than half of the dates (S-CCD and pyxccd do not).

### Spectral unmixing vs RStoolbox

Zeit's unmixing against the R package **RStoolbox 1.0.2.2**'s `mesma` with its NNLS solver (`method = "NNLS"`, `sum_to_one = FALSE`), 4 endmembers (vegetation, soil, water, non-photosynthetic vegetation) and 6 bands, on pixels mixed from them with Dirichlet fractions and noise.

| Workload | RStoolbox | Zeit, 1 thread | Zeit, 19 threads | Speedup (1 / 19) | Agreement |
|:---|---:|---:|---:|:---:|:---|
| 200 × 200 px | 0.84 s | 47 ms | 5.4 ms | 18× / 157× | fractions max diff 3.7e-4; RMSE never larger |
| 1000 × 1000 px | 21.8 s | 1.25 s | 132 ms | 17× / 165× | fractions max diff 4.0e-4; RMSE never larger |

**How they were checked.** Both solve the same problem: non-negative fractions, free to sum to anything (mesma's `sum_to_one` only divides afterwards). mesma's NNLS stops at a tolerance, while Zeit's active set solves each pixel exactly, so the fractions agree to 1e-3 (a median of 7e-5) and Zeit's residual is never larger than mesma's (smaller by up to 5e-7); the script checks both. The Zeit side is the Rust core of [`zeit.unmix`](../api/preprocessing.md#unmix) (`_core.sma.unmix_batch`) with the same constraints, not `zeit.unmix`'s default fully constrained unmixing.

### Bayesian smoothing vs sits

`zeit.smooth_probs` is written from the paper (Camara et al. 2024, Remote Sensing 16(23):4572), no longer from the code of the R package **sits**. It agrees with bayesEO's `bayes_smooth` to about 2e-3, with the same class everywhere in the tests; the timings against sits and the agreement with its `sits_smooth` that were measured for the earlier implementation no longer apply, and are being measured again.

### Area of applicability vs CAST

`zeit.train_di` and `zeit.aoa` against the R package **CAST 1.0.4**'s `trainDI` and then `aoa` with it (with and without the local point density), on training points in 6 clusters (8 predictors, or 64, as the series of a deep learning model) and new points spread wider.

| Workload | CAST | Zeit, 1 thread | Zeit, 19 threads | Speedup (1 / 19) | Agreement |
|:---|---:|---:|---:|:---:|:---|
| 500 training × 10,000 new | 0.09 s | 12.5 ms | 1.8 ms | 7× / 50× | DI max diff 2.4e-15 |
| 500 × 10,000, with LPD | 0.84 s | 15.4 ms | 3.1 ms | 54× / 269× | DI max diff 2.4e-15 |
| 500 × 100,000 | 0.31 s | 105 ms | 10.8 ms | 3× / 29× | DI max diff 4.0e-15 |
| 2000 × 100,000 | 1.21 s | 447 ms | 41 ms | 3× / 30× | DI max diff 1.6e-15 |
| 2000 × 100,000, 64 predictors | 5.77 s | 990 ms | 319 ms | 6× / 18× | DI max diff 1.8e-15 |

**How they were checked.** The DI of every new point, to 1e-9 (the largest difference was below 1e-14). Both sides time the training's dissimilarity and the new points' together. CAST finds the nearest training points with FNN's k-d tree; Zeit uses a k-d tree up to 9 predictors and a matrix product beyond, the distances exact either way. With 8 predictors both search a tree, and the gain on one thread is smallest (3×); most of Zeit's advantage there is its threads.

### BEAST vs Rbeast

`zeit.beast` against the R package **Rbeast 1.0.2** (GPL ≥ 2), whose C code it ports: `beast()` on one series, and `beast123()`, its batch with threads of its own, on a cube. The series are monthly, with a season of period 12, noise, 5% missing values, and changes of level and of slope. Both use `beast()`'s defaults, from seed 42: on one series, 8,000 samples and 3 chains; on the cube, 2,000 samples and 2 chains. Rbeast runs its AVX2 kernels, the fastest on this processor; Zeit runs the port of its generic kernels.

| Workload | Rbeast | Zeit, 1 thread | Zeit, 19 threads | Speedup (1 / 19) | Agreement |
|:---|---:|---:|---:|:---:|:---|
| 1 series × 360 months | 0.13 s | 0.19 s | | 0.7× | the same chain as Rbeast's generic kernels |
| 10,000 px × 144 months | 328 s on 1 thread, 34.5 s on 19 | 217 s | 18.1 s | 1.5× / 1.9× | the same chain as Rbeast's generic kernels |

The cube's speedups compare each Zeit time with Rbeast on as many threads: Rbeast's `beast123()` is multithreaded too. On one series Zeit is slower than Rbeast's AVX2 kernels and as fast as its generic ones (0.19–0.21 s): it runs the same scalar arithmetic. On a cube it is faster, because `beast123()` costs Rbeast more per pixel than `beast()` does (33 ms against 21 ms here, on one thread).

**How they were checked.** With Rbeast's generic kernels (`cputype = "sse"`), Rbeast and Zeit run the same chain. The script checks that the trend and the number of changepoints of the series and of the cube's first pixel are identical to the last bit, and the tests compare every output on six series (see [Fidelity](fidelity.md)). The timed AVX2 runs sum in another order, so their chains drift apart, and the outputs agree only in distribution:

- the trends differ by a median of 2e-3 standard deviations of the series;
- Rbeast's mean number of trend changepoints is 0.31 higher on the cube.

Most of that gap is Rbeast's own. Zeit fits each pixel as `beast()` fits one series, from the seed, and its mean equals `beast()`'s exactly. `beast123()` carries its random stream from one pixel to the next and finds more changepoints: 0.06 more on average over 200 of these pixels, with the same generic kernels. Rbeast's 19-thread run also left one pixel unfitted (NaN).

!!! note "Windows' power throttling"
    Windows 11 slows down the processes it considers to be in the background (power throttling, or EcoQoS): after a few seconds of work, it moves them to the efficiency cores of a hybrid processor and lowers their clock. A benchmark run from a terminal is such a process. Zeit's unpinned threads ran 2.4 times slower for it. Rbeast's threads, which it pins to processors, were slowed less. The script takes both processes out of power throttling, so the times are of the computation. Zeit's one-thread runs are pinned to the first processor, as Rbeast pins its own.

### AR(1) trends and PARTS vs remotePARTS

`zeit.ar_trend` and `zeit.parts` against the R package **remotePARTS 1.0.4**: `fitAR_map`, the trend of every pixel's series with AR(1) errors, and `fitGLS_partition`, the test of the region's mean trend by generalized least squares on partitions of the pixels, with an exponential spatial correlation (range 8 pixels), its nugget estimated in each partition, and 6 pairs of partitions crossed. The series are annual, 30 years, with a slope that changes across the map and AR(1) errors whose innovations are spatially correlated. Zeit ran these on 1 thread and on 8 of the 20 logical processors, not on 19.

| Workload | fitAR_map | Zeit, 1 thread | Zeit, 8 threads | Speedup (1 / 8) | Agreement |
|:---|---:|---:|---:|:---:|:---|
| 50 × 50 px × 30 years | 4.09 s | 7.2 ms | 4.1 ms | 568× / 1,007× | slope max diff 5.3e-8 of the largest, ρ 1.0e-6 |
| 100 × 100 px × 30 years | 16.6 s | 20.2 ms | 8.5 ms | 821× / 1,960× | slope 6.9e-8, ρ 3.4e-6 |
| 200 × 200 px × 30 years | 66.8 s | 71.8 ms | 23.1 ms | 931× / 2,888× | slope 1.1e-7, ρ 7.7e-6 |

| Workload | fitGLS_partition | Zeit, 1 thread | Zeit, 8 threads | Speedup (1 / 8) | Agreement |
|:---|---:|---:|---:|:---:|:---|
| 2,500 px in 5 partitions of 500 | 2.47 s | 0.120 s | 0.030 s | 21× / 84× | partitions max rel. diff 2.7e-11; overall t 0.85% apart |
| 10,000 px in 6 partitions of 1500 | 72.5 s | 3.61 s | 1.15 s | 20× / 63× | partitions 1.6e-10; overall t 0.97% apart |
| 40,000 px in 26 partitions of 1500 | 262 s (4.4 min) | 12.8 s | 3.51 s | 20× / 75× | partitions 4.7e-15; overall t 0.028% apart |

Each partition is a GLS on a dense 1500 × 1500 correlation matrix, so the cost is the same linear algebra on both sides; Zeit's gain on one thread (20×) is smaller than on the per-pixel AR fits, and its threads share the partitions.

**How they were checked.** The AR(1) fits agree to the tolerance of the two optimizers (the script requires 1e-3 of the largest slope and 1e-2 on ρ; the largest differences were 1.1e-7 and 7.7e-6). The GLS is checked on remotePARTS' own slopes and partitions, read back from R (Zeit's timed runs draw their own partitions of the same size): every partition's estimate, standard error and nugget, and the overall estimate, must agree to 1e-6 (the largest difference was 1.6e-10). The overall t statistic is 0.03% to 1% apart because remotePARTS 1.0.4 computes the correlation between pairs of partitions after the first without their nugget, and Zeit with it (see [Fidelity](fidelity.md)).

### Spatial cross-validation vs blockCV and CAST

[`zeit.autocorrelation_range`](../api/post-processing.md#autocorrelation_range) against the R package **blockCV 4.0.1**'s `cv_spatial_autocor` (5000 pixels, which fits its variograms with automap); [`zeit.spatial_folds`](../api/post-processing.md#spatial_folds) with `method="knndm"` against **CAST 1.0.4**'s `knndm` (k = 5, its example's clustered points in a square of 100, 1000 regular prediction points); [`zeit.error_profile`](../api/post-processing.md#error_profile) against CAST's `errorProfiles` (with **scam 1.2.23**) of a linear model cross-validated in 5 folds by caret; and the Mahalanobis distance of `train_di` and `aoa` against CAST's `trainDI` and `aoa` with `method = "MD"`. The maps are white noise of 2 bands averaged over windows of 3, 7 and 15 pixels of 100 m, so correlated up to 300, 700 and 1500 m. Zeit ran on 1 thread and on 8.

| Workload | Original | Zeit, 1 thread | Zeit, 8 threads | Speedup (1 / 8) | Agreement |
|:---|---:|---:|---:|:---:|:---|
| `autocorrelation_range`, 300 × 300 px, range 300 m | 2.74 s | 287 ms | 50 ms | 10× / 55× | range 0.89–0.99 × blockCV's |
| `autocorrelation_range`, 300 × 300 px, range 700 m | 1.87 s | 282 ms | 49 ms | 7× / 38× | range 1.00–1.02 × blockCV's |
| `autocorrelation_range`, 300 × 300 px, range 1500 m | 1.63 s | 278 ms | 50 ms | 6× / 33× | range 0.98–1.01 × blockCV's |
| kNNDM, 1000 clustered points | 1.81 s | 80 ms | 73 ms | 23× / 25× | W 0.572 (CAST's folds: 0.685) |
| kNNDM, 5000 clustered points | 40.2 s | 565 ms | 529 ms | 71× / 76× | W 0.267 (CAST's folds: 0.269) |
| `error_profile`, 2000 points, 5 folds | 0.45 s | 22.7 ms | 10.2 ms | 20× / 44× | windows max diff 5.3e-15; curve within 1.2% |
| Mahalanobis DI, 500 training × 10,000 new | 20.8 s | 15.3 ms | 3.0 ms | 1,359× / 6,867× | DI max diff 3.0e-14 |
| Mahalanobis DI, 2000 × 100,000 | 909 s (15.1 min) | 437 ms | 68 ms | 2,082× / 13,294× | DI max diff 3.3e-13 |

**How they were checked.**

- **The range.** blockCV and Zeit each draw their own 5000 pixels, so the ranges agree only to the sample: within 2% at 700 and 1500 m, and 1–11% shorter at 300 m, three pixels. The bands are automap's on both sides (2% to 100% of 0.35 of the map's diagonal), and the model is the one that fits best of the spherical, exponential and Gaussian (automap also tries Stein's Matérn). blockCV chose the spherical on every map, Zeit the Gaussian at 300 m. With an exponential or a Gaussian, blockCV reports gstat's range parameter, Zeit's `scale`, where Zeit's `range` is the practical range.
- **kNNDM.** The two draw different folds (each side clusters its own candidates), so the folds are not compared one by one. The script measures CAST's own folds with Zeit's W, which must equal CAST's to 1e-9, and records the W of each side's folds: smaller is better, closer to the distances from the area to predict. 8 threads gain little: they share only the core's distances, not the clustering of the candidates.
- **The error profile.** The windows of the DI and their RMSE, from CAST's predictions and variable weights, must equal CAST's to 1e-9 (the largest difference was 5.3e-15). The monotone curve is Zeit's own P-spline, not scam's: within 1.2% of the range of the metric, on 200 DI values.
- **The Mahalanobis distance.** The DI of every new point, to 1e-9. CAST takes 750 times as long with the Mahalanobis distance as with the Euclidean on the same 2000 × 100,000 points (909 s against 1.2 s); Zeit whitens the predictors once and searches the same k-d tree as for the Euclidean distance.

The kNNDM rows are the best of two runs, not three.

### Areas of transitions vs survey

[`zeit.transitions`](../api/validation.md#transitions) against R's **survey 4.5** (Lumley), the reference for design-based estimators, with **terra** for the mapped areas. The landscape is made up: 2048 × 2048 pixels of 30 m with Forest, Pasture, Crop and Water at two dates; patches are cleared, cropped and regrown between the dates. Two maps of the dates have errors: 6% of the classes are wrong, 80% of the changes are found and 1.5% of the pixels are false change. The strata are not the transitions: they come from an older alert map (its alerts, a buffer of 2 pixels and the rest), with 250 + 200 + 150 points whose reference is the truth.

The R script counts the transitions inside the strata with terra's `freq`. It then builds `svydesign(ids = ~1, strata = ~h, weights = ~A_h / n_h)` and estimates each transition's area with:

- `svytotal` (direct);
- the mapped area plus `svytotal` of y − x (difference);
- `svyratio(~y, ~x)` times the mapped area (ratio).

The user's and producer's accuracies come from `svyratio` and the overall accuracy from `svymean`. Its timing covers reading the three rasters, so both sides read them from files.

| Workload | survey + terra | Zeit | Speedup | Agreement |
|:---|---:|---:|:---:|:---|
| direct, 2048 × 2048 px, 600 points, 16 transitions | 0.48 s | 0.18 s | 2.7× | max diff 5.7e-15 |
| difference | 0.40 s | 0.21 s | 1.9× | max diff 7.6e-15 |
| ratio | 0.41 s | 0.19 s | 2.2× | max diff 5.7e-15 |

**How they were checked.** For every transition, the script compares the mapped area, the estimate and its standard error, and the user's and producer's accuracies with their standard errors. It also compares the overall accuracy. Each must agree with survey's to 1e-9 of the value (or of 1 for values below 1). A value survey leaves undefined (NA) must be NaN in Zeit, for example the ratio estimate of a transition no point is mapped as. The fixtures of `tests/test_accuracy_survey.py` (`tests/data/make_survey_fixtures.R`) hold the same estimators to 1e-10 on a smaller landscape.

Most of the time on both sides is reading the rasters and counting the pairs, not the estimates. A map of integer classes of up to 2^26 pixels is read once into memory, and Zeit counts its classes, the pairs and the pixels of each stratum per row with a few `bincount`s; larger maps stay lazy and are counted through dask. Before this, Zeit read each raster several times through dask and took 0.73–0.85 s, 0.6× survey's speed. The Janus benchmark of the same estimators (its `tools/bench_validation_vs_survey.py`) has the count in Rust.

### FORCE 3.11.00 at a glance

Overview of every port from **FORCE 3.11.00** (David Frantz, GPL-3.0-or-later) documented in the sections below.

| Tool / Module | FORCE Reference | Accuracy / Parity | Speed vs. FORCE | Section |
|:---|:---|:---|:---:|:---|
| **Sentinel-2 Level 1C → Level 2** (`level2`) | `force-l2ps` + 7 C harnesses + ESA Sen2Cor L2A | **100% identical** (all 7 products, 120.6M px/band) with FORCE inputs; **0 diffs** across 245M+ C-harness values; **98.12%** cloud/shadow (IoU 0.910) with Zeit Fmask | 1.3×–2.1× (8 threads) | [L1C → L2](#sentinel-2-l1c-to-level-2-zeitlevel2) · [buffers](#the-mask-buffers-of-zeitlevel2-vs-force) · [core stages](#the-radiative-transfer-vs-force) |
| **Level 2 Datacube Tiling** (`to_force_cube`) | `force-l2ps` (`DO_REPROJ`, `DO_TILE`) | **99.76%–99.999%** BOA, **99.9999%** QAI; identical tiles/metadata (0.3 mm PROJ 9.8.1 vs 9.6.2 diff) | ~2×–3× slower (not clean) | [Datacube tiles](#the-level-2-tiles-on-a-datacube-grid-vs-force-zeitto_force_cube) |
| **Time Series Analysis** (`temporal_metrics`, `standardize`, `interpolate`, `linear_trend`, `cat`, `clear_observations`, `polar_metrics`, `polar_coordinates`) | `force-higher-level` & R `PolarMetrics` 0.1.0 | **100% equal** STM, folds, standardize, linear/moving, TRY/TRM, 39 polar, PCX/PCY & CSO counts; **99.98%–99.999%** RBF/harmonic/CAT | 1.4×–18× (1t) / 2.7×–14× (6t) | [FORCE (TSA)](#force-tsa) |
| **Noise Filter & TSA Writer** (`screen_noise`, `save_force_tsa`) | `quality-hl.c` & `force-higher-level` | **20,000/20,000** C-harness series; **100%** exact obs set in chain; 25/25 file groups identical | 1.0× (1t) / 1.2× (6t) | [Noise filter](#force-noise-filter) |
| **TSA `.prm` Executor** (`force_tsa`) | `force-higher-level` | **0 unexplained diffs** across 540.5M values (45 synthetic + 5 real `.prm`) | 0.2×–0.5× (100² px, I/O-bound) | [Executor](#the-executor-against-force-higher-level) |
| **Spectral Adjustment** (`spectral_adjust`) | `SPECTRAL_ADJUST` | **100% identical** (148M values, 0 off by 1) with `force_search=True` | 2.5× (1t & 6t) | [Spectral adjustment](#force-spectral-adjustment) |
| **Tasseled Cap** (`tasseled_cap`) | `TC-*` & R `RStoolbox` 1.0.2.2 | **100% identical** (70.9M values, 0 off by 1); ≤1e-7 vs RStoolbox (OLI/ETM+) | 3.6× (1t) / 2.4× (6t) | [Tasseled Cap](#tasseled-cap-vs-rstoolbox-and-force) |
| **ImproPhe** (`improphe`) | `CF-ImproPhe` & `L2-ImproPhe` | **100% identical** (`force=True`, GSL CBLAS); 99.997%–100% vs OpenBLAS | 1.5×–2.1× (1t) / 1.2×–2.4× (6t) | [ImproPhe](#improphe-vs-force) |
| **S2 Resolution Merge & STARFM** (`sentinel2_resmerge`, `starfm`) | `resmerge-ll.c` | **100% identical** (`force=True`, max \|diff\| = 0); **0 diffs** in general `starfm` | Reg 5.9×/7.0×; Imp 0.6×/0.8×; STARFM 0.7×/2.2× | [Resolution merge](#the-resolution-merge-vs-force) |
| **Parallax Cloud Test & Buffer** (`parallax_clouds`, `cloud_displacement_index`, `buffer_mask`) | `cloud_parallax` & `buffer_` | **100% identical** cloud mask, **bit-for-bit** CDI, **100% identical** buffer (`force=True`) | Core 1.0×; buffer **229×/193×** | [Parallax & buffer](#the-parallax-cloud-test-and-the-cloud-buffer-vs-force) |

### FORCE (TSA)

The time series analysis ported from **FORCE 3.11.00** (Frantz 2019; GPL-3.0-or-later): [`temporal_metrics`](../api/time-series.md#temporal_metrics), [`standardize`](../api/preprocessing.md#standardize), [`interpolate`](../api/preprocessing.md#interpolate), [`linear_trend`](../api/time-series.md#linear_trend), [`cat`](../api/time-series.md#cat), [`clear_observations`](../api/time-series.md#clear_observations) and [`polar_metrics`](../api/time-series.md#polar_metrics), against FORCE's own outputs on the same synthetic cube: 10,000 pixels, 325 dates over 2018-2022 interpolated to 114 dates (the script is `benchmarks/vs_originals/force_tsa.py`, which compares the outputs and reports every difference it cannot explain). Zeit's floats are truncated toward zero to int16 before comparing, as FORCE writes its outputs. "Equal" is the share of values identical after that, "within 1" the share that differ by at most 1.

| Product | Equal | Within 1 | Left out, and why |
|:---|---:|---:|:---|
| STM, 16 metrics (MIN, Q01-Q99, MAX, AVG, STD, RNG, IQR, SKW, KRT, NUM) | 100% (Q90: 98.97%) | 100% | nothing |
| Folds, 10 statistics × year, quarter, month, week and day (5, 4, 12, 52 and 365 bands) | 100% (KRT by week: 99.70%) | 100% | STD, SKW and KRT by day: 1,140,000 values each, a day with one or no observation (undefined in FORCE); SKW and KRT by week: 552 values of a constant series (NaN in Zeit) |
| Standardization: normalize of the interpolated series (114 bands), center of the yearly, quarterly and monthly folds | 100% | 100% | nothing |
| Interpolation, linear | 100% | 100% | nothing |
| Interpolation, moving average | 100% | 100% | nothing |
| Interpolation, RBF | 99.984% | 100% | nothing |
| Interpolation, harmonic fit to all the series | 99.999% | 100% | the pixels whose IRLS ran its 100 iterations without converging (98 of the 10,000, found by the core, none beyond 1) |
| Interpolation, harmonic fit to part of the series, and its near-real-time dates (120 bands) | 100% | 100% | the pixels whose IRLS does not converge (46 of the 10,000; one of them has values beyond 1, up to 6): it cycles and stops where the iteration cap, the rounding and the order of the sums happen to put it, which differs among FORCE, GSL and Zeit |
| TRY and TRM, the 12 trend variables of the yearly and monthly folds | 100% | 100% | nothing; `sig` matches although Zeit uses the exact t quantile |
| CAY, without the penalty (39 variables) | 99.995% | 100% | nothing; 21 values of `loss` differ by 1 (FORCE truncates the offset before dividing) |
| CAY, with the penalty | 99.995% | 100% | 58,149 values of the 1,491 pixels (15%) where the corrected comparison picks another step; `loss`: 18 values off by 1 |
| CAM, without the penalty | 99.980% | 100% | nothing; 78 values of `loss` off by 1 |
| CAM, with the penalty | 99.980% | 100% | 271,635 values of the 6,965 pixels (70%) where the corrected comparison picks another step; `loss`: 24 values off by 1 |
| POL, the 39 polar metrics × 5 years (RBF TSI, adaptive) | 100% | 100% | nothing; the year without a season is nodata in both |
| POL, not adaptive | 100% | 100% | `DPV`, 50,000 values (FORCE writes `-DPY`, Zeit 0) |
| POL, over a moving-average TSI with nodata (`MOVING_MAX` 8: 0.91% of the values, 71% of the pixels have a gap) | 100% | 100% | nothing |
| POL, thresholds 0.1, 0.4 and 0.9 | 100% | 100% | nothing |
| POL, a block of 100 pixels of zero index (the season's total is 0) | 100% | 100% | 15,600 values (400 per metric): `NaN` in Zeit, 0 in FORCE (an undefined float cast to int16) |
| POL, a series from 10 February (`DATE_RANGE` from the middle of the first year), where FORCE finds seasons | 100% | 100% | 26,016 values per metric (of 50,000) where FORCE finds no season (it writes 0): Zeit measures 19,777 of them, as the series covers them, and has `NaN` in the other 6,239; none where FORCE has a season and Zeit lacks it |
| PCX and PCY, the polar coordinates (`polar_coordinates`) of FORCE's RBF TSI, 114 dates (1,140,000 values each) | 100% | 100% | nothing |
| PCX and PCY over a moving-average TSI with nodata (0.91% of the values, filled by the line between the neighbours) | 100% | 100% | nothing |
| PCX and PCY over Zeit's own RBF TSI (it differs from FORCE's by at most 1 in the int16) | 99.990% | 100% | nothing; the 1-count differences come from the TSI |
| TRO of each of the 39 metrics (12 variables) | 100% (the 9 date metrics: 90.6-93.1%) | 100% | R-squared of constant series (2,810-4,336 values by run); the date metrics are checked below |
| CAO of each of the 39 metrics (39 variables) | 100% of what is compared | 100% | the 16 variables of the 9 date metrics that FORCE's `in_ce` alters (1,440,000 values) and the R-squared of constant parts (6,247-9,680 values by run) |
| CSO m1 (59 monthly windows), NUM, MIN, MAX, RNG, AVG | 100% | 100% | the last window (Zeit makes 60) |
| CSO m3 (20 quarterly windows), NUM, MIN, MAX, RNG, AVG | 100% | 100% | none |
| CSO m1 and m3, IQR, STD, SKW, KRT, Q25, Q50, Q75 | see below | | by design: FORCE's statistics mix `n` observations with `k` intervals |

**The polar coordinates.** `force_tsa.sh` with `ONLY="rbf_pct moving_pct"` runs FORCE with `OUTPUT_PCT = TRUE` over the RBF and over a `MOVING_MAX 8` interpolation, and `force_tsa.py --part pct` compares PCX and PCY with `zeit.polar_coordinates` of FORCE's TSI, truncated to int16: identical in every value, nodata of the moving average included. Over Zeit's own TSI (the RBF of FORCE's TSS) the values are equal in 99.990% and within 1 in 100%. FORCE's `OUTPUT_PCT` has a defect: `polar_ts` returns at once when no polar product (`OUTPUT_POL`, `OUTPUT_TRO`, `OUTPUT_CAO`) is requested, because no POL array is allocated, so PCX and PCY come out all 0; the runs here also write `OUTPUT_POL`. The cube has no pixel without a value in the TSI, so the case where FORCE writes 0 and Zeit has `NaN` is only covered by the unit tests.

**How they were checked.** For the metrics, folds, interpolation and standardization the comparison is value by value against FORCE's rasters. The two products that differ by design are checked in a second way. With the penalty, the pixels where Zeit's corrected comparison picks another change step than FORCE are all reproduced by a literal Python port of FORCE's comparison (penalized against the best one's unpenalized drop, in float32), and every other value is equal or within 1 as above; the values of those pixels are the ones counted as left out in the table. For CSO, the statistics that depend on `n` (STD, SKW, KRT and the quantiles) differ from FORCE's by design: on 1-month windows Zeit's STD equals FORCE's in 68.9% of the values, SKW in 29.2%, KRT in 21.1%, Q25 in 57.6%, Q50 in 86.2% and Q75 in 75.8%. A literal Python port of FORCE's n-for-k code reproduces FORCE's STD, quantiles and IQR exactly, and its SKW and KRT within 1 (97.9% equal for KRT on 1-month windows; 99.7% and 98.5% for SKW and KRT on 3-month ones), which is the check that the difference is the definition, not an error.

**The polar metrics.** The five runs are over FORCE's own TSI (the RBF's, or the moving average's, which has nodata), with the 39 metrics written, so the input is exactly FORCE's. The dates differ by design (Zeit counts from 1 January of each season's year, FORCE in continuous days: the comparison adds 365 per year), and FORCE's TRO and CAO of the dates treat them in continuous days (`in_ce`: the slope is reduced by 365 and scaled by 1000 before the test and the offset): for those, Zeit's trend is within 1 of FORCE's after the same conversion, and a literal Python port of FORCE's code on FORCE's own POL outputs reproduces its TRO and CAO exactly (all 39 metrics, every run). Where FORCE leaves a value undefined and writes 0 (a season of total 0), Zeit has `NaN`; those pixels are left out of the comparison of their trends. The run without `adaptive` has `DPV` left out for the reason above. A series that does not start on 1 January is a difference by design: FORCE looks for the first start of the year in a window after the long-term start in year 0 and, if the first step is past it, never finds it nor any later one (the start is only advanced when one is found), so every metric of the pixel is `NaN` cast to 0; Zeit skips a start with no step in its window (one day wider, as the days are truncated), numbers each season by the year it starts in and measures the seasons whose start is in the series. Three more runs (`DATE_RANGE` from 10 February, 1 June and 1 December 2018, `force_tsa.sh` `ONLY="rbf_polar_feb rbf_polar_jun rbf_polar_dec"`) show it: FORCE has no season in 52% (26,016 of 50,000 pixel-years), 79% (39,632) and 72% (35,840) of the pixel-years; where it has one, all 39 metrics are equal in every value, and Zeit lacks none of them; where it has none Zeit measures the seasons the series covers. `benchmarks/vs_originals/force_tsa.py --part polar` (the zero block needs `force_tsa.sh` with `ZERO=10`, a cube of its own).

**Radar ARD (Sentinel-1).** `force_radar.sh` makes a 60 × 60 pixel cube of `..._SIG.tif` files (S1AID and S1BID, each every 12 days over 2018-2019, 122 dates, VV and VH in int16 dB × 100, negative and positive values, no data in patches that differ between the bands) and runs `force-higher-level` with `PRODUCT_TYPE_MAIN = SIG` and `PRODUCT_TYPE_QUALITY = NULL`; `force_radar.py compare` runs the same `.prm` files with `zeit.force_tsa`. The file names, band names and metadata are the same, except `Scale`: FORCE writes 10000 in the radar products too, which is the scale of reflectance, and Zeit leaves it out.

| `.prm` | Products | Against FORCE |
|:---|:---|:---|
| `INDEX = VV VH`; `INDEX = VV` | TSS | identical |
| `INDEX = VV VH` and `INDEX = VH` with `ABOVE_NOISE = 3`, `BELOW_NOISE = 1` | TSS | identical |
| `INDEX = VV VH`, RBF | TSS | identical |
| | TSI (162,000 values per band) | 9 (VV) and 13 (VH) differ by 1: FORCE computes in float32; a port of its arithmetic gives its TSI exactly |
| | STM (50,400 per band) | 24 and 12 differ by 1. From FORCE's own TSI only Q90 differs (17 and 3, by 1: FORCE's float32 quantile); the rest come from the TSI |
| | FBM (43,200), FBY (7,200) | 2 and 3, 1 and 0 differ by 1; identical from FORCE's own TSI |

`zeit.load_force_ard` read directly equals FORCE's TSS in every case, with and without the noise filter. The cube has 13,588 observations with no data in VH only: with `INDEX = VV VH` FORCE (and Zeit) drops their VV, with `INDEX = VV` it keeps it. With the noise filter, which reads VV there, 7,953 of them come back in VV.

**Timings.** On a larger cube, 500 × 500 pixels (250,000) with the same 325 dates over 2018-2022, FORCE's compute stage against Zeit's core (`zeit._core.tsa.*_batch`, on FORCE's own series), with 1 and with 6 threads. Seconds; the gain is FORCE's time over Zeit's (below 1: FORCE is faster).

| Product | FORCE, 1 thread | FORCE, 6 threads | Zeit, 1 thread | Zeit, 6 threads | Gain, 1 thread | Gain, 6 threads |
|:---|---:|---:|---:|---:|---:|---:|
| Interpolation, linear (114 dates) | 0.11 | 0.01 | 0.089 | 0.027 | 1.2× | 0.5× |
| Interpolation, moving average | 0.06 | 0.05 | 0.140 | 0.037 | 0.4× | 1.3× |
| Interpolation, RBF | 1.75 | 0.50 | 0.89 | 0.18 | 2.0× | 2.7× |
| Interpolation, harmonic fit to all the series | 227.8 | 49.0 | 22.1 | 5.36 | 10× | 9.2× |
| STM, 16 metrics | 2.22 | 0.48 | 0.53 | 0.11 | 4.2× | 4.3× |
| Folds, AVG by year, quarter, month, week and day | 4.50 | 1.29 | 0.24 | 0.090 | 18× | 14× |
| TRY and CAY, no penalty (Zeit: yearly fold, trend and CAT) | 0.21 | 0.11 | 0.067 | 0.023 | 3.1× | 4.8× |
| CSO, 1-month windows (59) | 2.58 | 0.64 | 0.87 | 0.21 | 2.9× | 3.1× |
| Polar metrics, 6 (VSS VPS VES VSA RMR IGS), adaptive | 1.09 | 0.45 | 0.58 | 0.136 | 1.9× | 3.3× |
| Polar metrics, all 39, adaptive | 0.87 | 0.53 | 0.61 | 0.143 | 1.4× | 3.7× |

**How the FORCE time was isolated.** FORCE reads, computes and writes in separate threads and times the three stages itself (`progress-hl.c`, the "Virtual C-time" of its summary), but in whole seconds, too coarse for a stage of a second; the benchmark preloads a four-line library (`force_time_ms.c`) that makes `time()` count milliseconds, and FORCE's binary and code are untouched. What is timed is the compute stage alone (QAI screening, the NDVI and the analysis, no reading and no writing), the minimum of 10 runs with 6 threads, 5 with 1 (3 for the harmonic fit), one chunk, `NTHREAD_READ = NTHREAD_WRITE = 1`. Each configuration has the baseline's stage taken off, since every run also screens the QAI and computes the index (a run with no interpolation that writes the same TSS): the interpolations less the baseline's, the STM, the folds and TRY/CAY less the RBF run's (which has the baseline in it). The CSO has no baseline to take off: its input is the QAI alone and the screening is part of its stage (FORCE's own run with only NUM takes 1.61 s with 1 thread and 0.37 s with 6, the floor of its interval and moment loop). The Zeit side is the best of three after a warm-up, from the arrays already in memory (FORCE's int16 as float32, which the core reads as it is and works on in float64; the first measurements fed it a float64 copy, twice the memory traffic), on the same machine, one after the other, never together. FORCE computes the yearly fold inside the TRY/CAY run, so Zeit's time for that row includes it (the whole row: 0.067 s with 1 thread).

Where FORCE is still faster, the linear interpolation with 6 threads and the moving average with 1: FORCE's time there is the difference of two stages of 0.4-1.5 s whose runs vary by 0.1-0.2 s, so 0.01-0.2 s is its noise level and the gains of these rows are indicative only (FORCE's linear interpolation is at most about 0.1 s). What bounds Zeit there is memory, not the kernel: the output alone is 250,000 × 114 float64 values (228 MB, first touched, and so faulted in, by the threads), against FORCE's int16 (57 MB), and the input is 325 MB of float32 against FORCE's 162 MB of int16; with 6 threads Zeit's linear interpolation moves some 550 MB in 0.027 s, about 20 GB/s. What was done: the per-pixel pass is a single branch-free compaction that counts the valid steps as it goes (instead of a compaction and 114 bisections per pixel: from 2.4-3.2 µs per pixel with 1 thread to 0.36 for the linear interpolation), the moving average takes its sums from integer prefix sums when the series is integer-valued (as FORCE's are; any other series is added in order, as before), the output is not filled with NaN first, and the yearly fold runs four pixels at once, since the recurrence of a mean is a chain of a subtraction, a division and an addition (about 20 cycles a value) that independent series overlap. All results are bit for bit those of before (tested against the previous algorithms).

The polar rows are FORCE's POL stage over the RBF's (the run with the metrics written, less the RBF run's): 0.4-1.1 s from the difference of two stages of 1-4 s whose runs vary by 0.1-0.3 s, so FORCE's 1-thread time for the 39 metrics comes out below that of the 6 (noise, not a cost) and the gains of these two rows are indicative. Zeit's `polar_batch` takes FORCE's TSI as float32, 250,000 pixels × 114 dates; the 6 metrics cost nearly as much as the 39 (0.58 s against 0.61 s with 1 thread), so most of the time is the pass over the series that every metric shares.

The accuracy holds on this cube (`force_tsa.py --part stm,interp --ref <bench folder>`): STM 100% within 1 (Q90 98.98% equal, the rest equal), linear and moving interpolation 100% equal, RBF 99.983% equal and 100% within 1. The harmonic fit: 301 of 28.5 million values differ by more than 1 (at most 11), all in 13 of the 250,000 pixels (0.005%), and all 13 are pixels whose iteratively reweighted fit does not converge: the core reports the iterations (`zeit._core.tsa.harmonic_iterations`: 65535 for a fit that ran its 100 without settling), 2,219 pixels (0.9%) are like that, and the 13 are among them; the converged ones (99.1%) are all within 1 of FORCE, which is what `force_tsa.py` checks, counting the others instead of listing them. Such a series cycles between a few predictions and stops where the cap, the rounding and the order of the sums put it, so its value is not reproducible between FORCE, GSL and Zeit.

**Against the method's own code.** FORCE's polar metrics extend the **PolarMetrics** R package of Brooks, Lee, Hargrove and Pomara (0.1.0, GPL (>= 3), installed from GitHub). `benchmarks/vs_originals/polar.py` runs its `calc_metrics` and Zeit's core (`adaptive=False`) on 5,000 synthetic pixels, a sample every 5 days over 5 years (the package needs a whole number of samples per cycle; 30% of the pixels peak near the new year), and compares the eight metrics they share: `es`/DSS, `ls`/DES, `s_intv`/LGS, `ms`/DAV, `s_avg`/VGM, `s_sd`/VGV, `s_mag`/VAV and `a_avg`/IBT. A literal Python port of `calc_metrics` reproduces the package (the dates identical, the values to 1e-9) and isolates the three places where the definitions differ:

1. **The start of the year.** The package starts at the sample `ceiling(av_ang * spc / 2 pi)`; FORCE, so Zeit, at the first sample on or after the angle's day. They pick the same sample in 40% of the pixels and the next one in the rest.
2. **The steps it reads.** The package dates the season on the rotated year, but reads `v`, `VX` and `VY` at the same positions of the unrotated series (`v[es2ls]`, `calc_metrics.R` lines 165 and 290-295). Its `s_avg`, `s_sd`, `s_mag`, `a_avg` and the angle behind `ms` are therefore of other steps than the season it dates. This is the behavior of 0.1.0's code as run, not confirmed with the authors.
3. **The dates.** The package gives the position's day plus the angle's day, up to a step (4 days here) from the sample's own.

Where the year starts agree, `es` and `ls` are within 4 days of Zeit's (2 observed) and `s_intv` within 1; the values differ, because of (2). With the port reading the rotated steps from Zeit's start, all eight agree on all 20,000 pixel-years: `ms` equal, the values within 2e-7, and `es`, `ls` and `s_intv` within 1 day (95%, 98% and 93% equal; FORCE truncates a day from a float32 angle). On 5,000 pixels × 365 dates the package takes 5.0 s (one thread); Zeit's core 0.032 s with 1 thread (156×) and 0.0069 s with 8 (730×).

### FORCE (spectral adjustment)

[`spectral_adjust`](../api/preprocessing.md#spectral_adjust) takes Landsat and MODIS reflectance to the ten bands of Sentinel-2A (the red edge and the broad NIR predicted), as **FORCE 3.11.00**'s `SPECTRAL_ADJUST` does (Scheffler, Frantz and Segl 2020; FORCE's tables, GPL-3.0-or-later). It is compared with FORCE's own TSA on synthetic Landsat cubes of 200 x 200 pixels and 136 dates over 2018-2019 (`SENSORS = LND08`, `TARGET_SENSOR = SEN2A`, `SPECTRAL_ADJUST = TRUE`, each of the ten bands as an index, no interpolation, no noise filter; 4,937,286 of the 5,440,000 observations pass FORCE's QAI screening). FORCE writes a band used as an index as it is, in int16 (`index_band` in `index-compute-hl.c` copies `ard.dat`, without the 10,000 factor of the indices), so the comparison is of the integer outputs: Zeit's floats are truncated toward zero and wrapped to 16 bits, as FORCE's `(short)` does. The spectra are mixtures of green and dry vegetation, soil, water, snow and urban endmembers (Dirichlet abundances, a seasonal vegetation share, a brightness factor, noise), and the first row of every date holds edge cases: all zero, small negatives, high values, one band high, tiny values, flat grey, near-saturated (28,000-32,000), a negative band and pure endmembers. The three sensors have the same spectra and each its own table.

Two runs of the core against FORCE per sensor. In the first (`force_search=True`) the core makes FORCE's first search of the nearest cluster, which skips cluster 9 and may pick the global cluster (in FORCE's code `s != N_SIM-1` where the other searches test `s < N_CLS-1`); in the second, Zeit's default, the global cluster is never the first pick and cluster 9 competes. "Equal" is the share of observations whose ten bands are all identical.

| Sensor | Core's mode | Equal, all ten bands | Within 1, all ten bands | Values beyond 1 | Observations beyond 1 |
|:---|:---|---:|---:|---:|---:|
| Landsat 8 (LND08; LND09 shares its table) | FORCE's first search | 100% | 100% | 0 | 0 |
| Landsat 8 | Zeit's default | 97.711% | 97.711% | 725,874 of 49.4 million | 113,004 (2.289%) |
| Landsat 7 (LND07) | FORCE's first search | 100% | 100% | 0 | 0 |
| Landsat 7 | Zeit's default | 98.127% | 98.127% | 734,087 | 92,498 (1.873%) |
| Landsat 5 (LND05) | FORCE's first search | 100% | 100% | 0 | 0 |
| Landsat 5 | Zeit's default | 98.400% | 98.400% | 636,703 | 78,994 (1.600%) |

With FORCE's search the integer outputs are identical in all 49.4 million values of every sensor, the edge-case row included (the wrap in 16 bits of the saturated spectra too); not one value is off by 1, so the `acos` of the C library and Rust's agree on all of them. With Zeit's default, the observations beyond 1 of FORCE are exactly those where the two modes differ beyond 1 (113,004, 92,498 and 78,994 of them; none beyond 1 in one and not in the other), and the largest differences are in the predicted red edge bands (up to 521 in REDEDGE3 for Landsat 8, and 9,027 for Landsat 5, in its edge-case row), where a pixel whose first pick is another cluster gets another regression. By band, Zeit's default equals FORCE's in 97.7-99.0% of the values (Landsat 8); 234,098 values of the 49.4 million differ by exactly 1. The size of this difference is that of the synthetic spectra, which favor pure endmembers and so clusters near 9 and the global one; on 4,000 pixels of other spectra it was 1.3% (52). `benchmarks/vs_originals/force_tsa.py --part specadjust` (the cube: `force_tsa.sh` with `SENSOR=LND08 ONLY="spec_on spec_off"`, `YEARS="2018 2019"`, `SIZE=200`; also `LND07`, `LND05`). MODIS (MOD01, MOD02) is not compared: FORCE's TSA refuses it with `SPECTRAL_ADJUST` (`check_target_sensor` in `sensor-hl.c`: the union of MODIS's seven bands with Sentinel-2A's ten has 11, and the target sensor must have as many bands as the union), so there is no FORCE output to read; its tables are generated from FORCE's source, with the 50 `-1` of Aqua's SWIR1 and its implicit zero checked, and compared by checksum in the core's tests.

**Timings.** The same kind of cube, 500 x 500 pixels (250,000) with 136 dates over 2018-2019 (Landsat 8; 31.2 million observations pass the QAI screening), FORCE's compute stage with `SPECTRAL_ADJUST = TRUE` less the same run with `FALSE` (six bands as indices, the same QAI screening and index copy; the minimum of 3 runs each, with `force_time_ms.c` as above), against Zeit's core (`zeit._core.specadjust.specadjust_batch`, float32 input of the 31.2 million unmasked observations, the output of 31.2 million x 10 float64 values allocated in the timed call), 1 and 6 threads. Seconds.

| | FORCE | Zeit | Gain | Zeit, million observations/s |
|:---|---:|---:|---:|---:|
| 1 thread | 35.5 | 14.0 | 2.5× | 2.23 |
| 6 threads | 7.53 | 3.03 | 2.5× | 10.3 |

(FORCE's `spec_on` stage with 10 band indices copies four bands more than `spec_off` with 6: a few tenths of a second that stay in its time, which favors Zeit by under 3%.) FORCE's per-pixel code is a plain C loop over 51 clusters and 10 bands in OpenMP; Zeit's is the same arithmetic with the squared norm of each centre precomputed, the cosine compared with that of 15 degrees to skip `acos` on the far clusters, and a partial selection of the ten nearest, which is why the results are equal where FORCE's search is used. The gain is smaller than for the other FORCE products because the work is a regression on every observation (about 0.4 microseconds a pixel with one thread) and Zeit also pays for allocating 2.5 GB of float64 output; in the core's own profile (`examples/specadjust_profile.rs`, output reused) it is 2.9 million observations a second with 1 thread and 14.6 million with 8.

**Against the authors' code.** The method's authors' own code, **SpecHomo** (Scheffler, Apache-2.0), is not run: its trained classifiers are downloaded on first use as 218 MB (linear) and 504 MB (quantile) `dill` files, which execute arbitrary code when loaded, and their license is not declared anywhere in the package or its documentation. It would not reproduce FORCE's outputs anyway: SpecHomo uses seven Landsat 8 bands with the coastal band and eleven Sentinel-2A bands, a different weighting and threshold of the global cluster, and works in float32; FORCE's tables are a simplification of its own training. FORCE's code, written with the help of the paper's first author, is what the port follows.

### FORCE (noise filter)

[`screen_noise`](../api/time-series.md#screen_noise) is the noise filter of FORCE 3.11.00's quality screening (`ABOVE_NOISE` and `BELOW_NOISE`; Frantz, GPL-3.0-or-later): it drops the outliers of a series and restores the observations the QAI masked that fit it. FORCE runs it only inside `force-higher-level`, so it is checked twice.

**The function alone.** `benchmarks/vs_originals/force_noise.py` compiles lines 156-372 of FORCE's `quality-hl.c` as they are (`screen_noise`, behind shims that replace the ARD and brick types with arrays; gcc 13.3, one thread) and runs it on 20,000 synthetic series of 3 to 80 dates (blue reflectance times 10,000 with clouds, shadows, spikes, dips, holes, no-data, repeated days, 29 February and 1 March, flat series). Zeit's mask equals the C function's in **20,000 of 20,000 series** (16,973 of them changed by the filter); 2,000 of the cases and the C masks are kept in `tests/data/force_noise_c.npz`, so that the equality is a test that runs without FORCE.

**In the chain, against `force-higher-level`.** `force_tsa.sh` with `NOISE=1` makes a 100 x 100 pixel cube (325 dates over 2018-2022) with `force_tsa_cube.py --noise-cases` and runs FORCE with the values of the real `.prm` files (`ABOVE_NOISE = 3`, `BELOW_NOISE = 1`) and with the filter off. The cube has what the filter acts on, drawn apart from the default cube's numbers (which are unchanged): spikes and dips the QAI lets through (in 2-6% of the observations of two thirds of the pixels) and observations the QAI masks as shadow, cloud buffer or snow whose values are untouched (5-15% of the observations of two thirds of the pixels). Zeit goes through FORCE's order, `qa_mask(qai, "force")`, then `screen_noise` on the raw band, then the index, then `.where(keep)`, and its own TSS goes on to the interpolation, the folds and the polar metrics (`benchmarks/vs_originals/force_tsa.py --part noise`). FORCE and Zeit start from the same BOA and QAI files, and Zeit's side now reads them with [`load_force_ard`](../api/data.md#load_force_ard) over the cube's `ard` folder (the grid from `datacube-definition.prj`, the QAI mask, the filter on the band FORCE reads and the NaN in one call, with `bands=["RED", "NIR"]` for `INDEX = NDVI` and `["BLUE", "RED", "NIR"]` for `INDEX = BLUE NDVI`); its TSS equals, in every observation, the one made by calling `qa_mask`, `screen_noise` and `.where` by hand on the files, and the numbers below are unchanged.

| Product | Cube | Equal | Within 1 | Note |
|:---|:---|---:|---:|:---|
| TSS, the observations kept (`ABOVE_NOISE = 3`, `BELOW_NOISE = 1`) | Sentinel-2A | the same set in **100%** of the pixels (10,000 of 10,000) | | 3,250,000 observations, none differs; FORCE and Zeit both keep 2,806,275 |
| Removed / restored, Zeit and FORCE | Sentinel-2A | 98,122 / 183,744 and 98,122 / 183,744 | | the filter drops 3.6% of the observations the QAI keeps and returns 34.7% of the ones it masks |
| TSS values, NDVI x 10,000 | Sentinel-2A | 100% | 100% | |
| TSI, RBF (114 bands) | Sentinel-2A | 99.984% | 100% | the same difference as without the filter (99.985%): the RBF's rounding |
| FBY and FBM, average (5 and 12 bands) | Sentinel-2A | 99.97-100% | 100% | |
| POL, the 39 metrics x 5 years, over FORCE's TSI | Sentinel-2A | 100% | 100% | |
| POL, over Zeit's own TSI | Sentinel-2A | 99.95-100% | 99.95-100% | the +-1 of the TSI moves a metric of a few pixels (up to 2); without the filter the same |
| TSS, the observations kept | Landsat 8 | the same set in **100%** of the pixels | | 2,806,717 kept by both; removed / restored 86,803 / 178,207 in both |
| TSS values; TSI, FBY, FBM | Landsat 8 | 100%; 99.991%; 99.97-99.98% | 100% | |
| POL, over FORCE's TSI | Landsat 8 | 100% | 100% | 233,720 values of the edge-case row (zeros and negatives: no season) left out, as without the filter |
| TSS with the filter off (to take the QAI and the index out of the question) | both | 100% of the pixels | | |

FORCE's TSI with the filter differs from the one without it in 100% of the pixels (Sentinel-2A) and 99.7% (Landsat 8), so the agreement is not that of a filter that does nothing.

**Two things the comparison taught that are FORCE's, not Zeit's.** (1) The filter reads "band 0, the shortest wavelength" (`b = 0` in `screen_noise`) of the bands FORCE loaded, and FORCE drops the bands the requested indices do not need (`remove_unused_bands`, `index-parse-hl.c`): with `INDEX = NDVI` the band it reads is **red**, not blue, and only with a blue band among the indices (`EVI`, or `BLUE`) is it blue. The comparison runs both (`noise_tss`: `NDVI`, Zeit with `band="red"`; `noise_tss_blue`: `BLUE NDVI`, `band="blue"`), 100% of the pixels in each, 91,537 / 172,437 removed / restored for blue and 98,122 / 183,744 for red; Zeit run on the blue band of the NDVI run keeps the same set in 0.7% of the pixels (Sentinel-2A). (2) FORCE's index (`index_differenced`) is nodata where the sum is 0 or the index is outside -1 and 1; the first row of the Landsat cube has edge cases (zeros, small negatives) that make 4,862 observations nodata that way, which the filter counts as valid observations (it runs before the index), so the TSS of Zeit has to be the same after `.where(keep)` and that rule.

**The writer, against the files of `force-higher-level`.** `force_tsa.sh` with `NOISE=1` runs the `noise_writer` configuration (the RBF TSI, STM, the five folds, the five trends, the five changes, the 39 polar metrics with `POL_ADAPTIVE`, `OUTPUT_TRO`, `OUTPUT_CAO` and `OUTPUT_PCT`; 137 files per sensor) and `force_tsa.py --part writer` writes the same products with [`save_force_tsa`](../api/data.md#save_force_tsa) and opens each of Zeit's files by FORCE's file name. The trend and the change read FORCE's own folds and polar metrics (as the parts `trend` and `polar` do), so what is measured is Zeit's function and the writer, not the propagation of a rounding.

| What is compared | Sentinel-2A | Landsat 8 |
|:---|:---|:---|
| Names, folders, shape, type, no data, CRS, geotransform, blocks, compression, interleave and band descriptions | equal in 25 of 25 product groups | equal in 25 of 25 |
| Band metadata (`Domain`, `Wavelength`, `Wavelength_unit`, `Scale`, `Sensor`, `Date`) | equal in every band | equal in every band |
| `datacube-definition.prj` | identical | identical |
| TSS, FBD, FBW, PCX, PCY | 100% within 1 (TSS 100% equal) | 100% within 1 |
| TSI, STM, FBY, FBQ, FBM | 98.8-99.98% equal, 100% within 1 | 98.8-99.99% equal, 100% within 1 |
| TRY..TRD, CAY..CAD | 98.7-99.97% equal, 100% within 1 | 98.2-99.96% equal, 99.999-100% within 1; 12 LOSS values beyond 1 (a total offset that differs by 1) |
| TRO (the 39 metrics) | 97.8% equal, 100% within 1 | 98.1% equal, 100% within 1 |
| CAO | 99.3% equal, 100% within 1 (58 LOSS values from an offset that differs by 1) | 99.4% equal, 99.99% within 1 |
| POL, over Zeit's own TSI | 99.968% equal, 41 values of 1,950,000 beyond 1 (max 2) | 87.98% equal: 233,720 edge-case values (zeros and negatives: no season) in which FORCE writes 0 and Zeit no data |
| POL, over FORCE's own TSI | 0 values beyond 1 of 1,560,000 | 0 of 1,324,408 |

After this comparison the writer gives `(short)` of an undefined value as FORCE does (0 where the pixel has its other values: the R-squared of a constant series, the standard deviation, skewness and kurtosis of one value), which removed the earlier disagreements of those bands. What remains and is known: the **bands the continuous days rescale** in the change of the nine polar dates (`CAO` of `DEM DLM DPS DSS DMS DES DEV DAV DLV`: the total and after trends' offset, slope, gains and test, and the loss that reads them; 13 of the 39 bands of 9 of the 39 files) are not FORCE's, because FORCE's `in_ce` rescales the slope and the offset of the series after the change is found; the script leaves them out and says how many. The `POL` of Landsat 8 differs only where the season is undefined (as in the `polar` part).

**The calendar of `zeit.interpolate`.** The public interpolation steps in real days, FORCE in its 365-day calendar (29 February and 1 March are one day), so from the first 29 February (2020) its dates are not FORCE's: of the 114 TSI bands, 50 are labelled as FORCE labels them, and the 64 after 29 February 2020 are 2.6% equal and 7.6% within 1 (Sentinel-2A; Landsat 8 6.1% and 17.5%), while the 50 before are 95.7% and 97.8% (95.1% and 97.4%). With `calendar="force"` (FORCE's `ce`, `year * 365 + doy`, a grid of `ce_min + i * step` and the dates printed by `ce2date`) `zeit.interpolate` labels **114 of 114** dates as FORCE does and its TSI is equal to FORCE's in 99.984% of the values and within 1 in 100% (Landsat 8: 99.991% and 100%; max |dif| 1, the RBF's rounding). The writer comparison above and the `noise` and `pct` parts use that public function (the TSI, and the polar metrics and coordinates that read `calendar="force"` from its `attrs`), and the numbers in the table are those of the run with it, the same as before with the core on the `ce`. The parts `interp` (linear and moving 100% equal, RBF 99.984% equal and 100% within 1, harmonic 100%) and `polar` (the POL, TRO and CAO of FORCE's own TSI) also go through the public functions, and their numbers are the same as with the core. One thing to know when calling `polar_metrics` on a float32 TSI: the result is float32, so a metric such as a mean of 4999.99999 is rounded to 5000 before FORCE's truncation; the comparison feeds float64, which reproduces the truncated values exactly. `temporal_metrics(by=...)` counts the day of the year, the week and the month in FORCE's calendar already and needs no argument.

**Timings.** The 500 x 500 pixel cube of the TSA timing (250,000 pixels, 325 dates; 90.1% of the observations pass the QAI; the filter removes 709,247 and restores 1,513,086). FORCE's compute stage with the filter on (`noise_on`) less the same run with it off (`baseline`), the minimum of 5 runs each, with `force_time_ms.c` as above; Zeit's `screen_noise` on the raw band and the QAI mask in memory, the best of 3 after a warm-up. Seconds.

| | FORCE (filter on less off) | Zeit, `screen_noise` | Gain | Zeit, the core's call alone |
|:---|---:|---:|---:|---:|
| 1 thread | 2.75 | 2.63 | 1.0x | 2.64 |
| 6 threads | 0.58 | 0.48 | 1.2x | 0.47 |
| 8 threads | | 0.38 | | 0.39 |

(FORCE's compute stage: 1.47 s without and 4.22 s with the filter with 1 thread, 0.40 and 0.98 s with 6.) **Zeit is as fast as FORCE here, and a little faster with 6 threads.** The same arithmetic as FORCE's loop in Rust, and the masks are the same (the tests above are unchanged). The core reads the cube as it is, (time, pixels), with no transposition by the caller: each thread copies a block of 64 pixels into series in a buffer that stays in its cache, screens them and writes the masks back; the residual runs in int32 where it cannot overflow (the int64 expression otherwise, a unit test compares the two on 200,000 draws), and the counts of removed and restored come from the core. Before that the call took 3.74 s with 1 thread and 1.08 s with 6 (the core alone 3.23 and 0.58 s: 0.5 s of the call went to the int16 conversion and to the transposes of a (325, 250,000) cube into series and back). `benchmarks/vs_originals/force_noise_timing.py`.

**Zero-copy tile scaling for STAC & GEE (`screen_noise_cube_u16`/`f32`/`f64`).** For unscaled `uint16`/`float32`/`float64` cubes with per-date `scale` and `offset`, the compiled core now pre-folds `s_t = scale[t] * mult` and `o_t = offset[t] * mult` once per date and evaluates `raw * s_t + o_t` directly inside the 64-pixel L1-cache tile loop (eliminating intermediate full-cube float64 allocation and avoiding the IEEE-754 `-0.1` ULP truncation error on Sentinel-2 PB 04.00, where `(5100 * 1e-4 - 0.5) * 10000.0 = 99.99999999999998` truncated to `99` instead of `100`). Validated against FORCE 3.11.00 `force-higher-level`: **0 pixels differ** vs `zeit.screen_noise` and **0 pixels differ** vs FORCE `noise_tss` on `noise-sen2a` (325 × 100 × 100 = 3.25M observations: `removed=98,122, restored=183,744`) for both STAC `u16 + scale/offset` and GEE `_filter_dense_stack_noise`; **0 pixels differ** vs `screen_noise` on `noise-lnd08` (`removed=86,845, restored=178,377`).

On `tsa-bench` (325 × 500 × 500, `no_power_throttling`), vs FORCE 3.11.00 (`2.750 s` at 1T / `0.582 s` at 6T): Zeit STAC `u16` (including on-the-fly `scale`/`offset` conversion) runs in **`2.737 s`** (1T, 1.00×) / **`0.507 s`** (6T, **1.15×**, down from `2.065 s`) / **`0.436 s`** (8T, **1.33× vs FORCE 6T**); raw `i16` runs in **`2.625 s`** (1T) / **`0.481 s`** (6T) / **`0.406 s`** (8T).

### The executor against `force-higher-level`

[`zeit.force_tsa`](../api/data.md#force_tsa) runs a TSA parameter file as it is. `benchmarks/vs_originals/force_tsa_run.py` takes every `.prm` FORCE 3.11.00 ran in the sections above (the 35 of the default cube, and the 10 of the noise filter's Sentinel-2A and Landsat 8 cubes), changes only `DIR_LOWER`, `DIR_HIGHER` and `DIR_PROVENANCE`, runs `zeit.force_tsa` on the same ARD and opens each of FORCE's files by its name in Zeit's folder. Here the whole chain is Zeit's (the reader, the index, the TSI, the folds, the polar metrics, and the trends and changes of Zeit's own folds and metrics), so a rounding propagates as it would in use.

| What is compared | Result |
|:---|:---|
| Runs, files | 45 `.prm` files, 1,401 files; every file of FORCE is in Zeit's folder and Zeit writes no other |
| Names, shape, type, no data, CRS, geotransform, band descriptions | equal in every file |
| Values | 481.4 million; **every value equal or within 1 of FORCE's**, or one of the differences below, which the script tells apart pixel by pixel |

How the script accounts for a value beyond 1, or a value only one side has (it exits with 1 on anything else):

- **The RBF's +-1 that propagates.** Zeit's RBF TSI is within 1 of FORCE's; in the 97-190 pixels (of 10,000) where one of its bands differs by 1, what is computed from the TSI can differ by more: a polar metric whose threshold is crossed one step later, and the trend and change of it. Of FORCE's TSI the same products are equal (the `polar` and `writer` parts above). The script takes the pixels from a run that writes the TSI with the same parameters; 365,232 values.
- **A season FORCE does not find.** FORCE writes 0 in every polar metric of a pixel-year with no season, Zeit no data, and FORCE's trend and change then fit over those zeros (1,764 pixels of the Landsat 8 cube's edge cases; most of the pixel-years of the runs whose `DATE_RANGE` starts on 10 February, 1 June or 1 December). 20.4 million values.
- **By design, as in the sections above:** the bands of the change of the nine polar dates that FORCE's `in_ce` rescales (5.6 million values), the `LOSS` whose total offset differs by 1, `CHANGE_PENALTY` (Zeit's corrected comparison), `DPV` without `POL_ADAPTIVE`, the harmonic pixels whose fit does not converge, the standardization and the skewness and kurtosis folds, which multiply the RBF's +-1.
- **A value within 1 of FORCE's that is the no data value** (Zeit's -9999 where FORCE has -10000, in a few gains of the trends) counts as within 1.

What this comparison found and fixed: the standard deviation, skewness and kurtosis of a fold period with **one** value are 0/0 in FORCE's double arithmetic, and its `(short)` writes 0 (only a period with no value is no data); the executor wrote no data (1,140,000 values of the day folds). It now computes the count with those statistics and writes 0 there, as FORCE does. And the percentage gain of a trend with no fit is no data, not 0.

**The time.** On these 100 x 100 pixel tiles `zeit.force_tsa` takes 4.4-5.4 s for a run (10 s for the 137 files of `noise_writer`), and FORCE's whole `force-higher-level` 0.8-2.7 s (3.4 s). The difference is a fixed cost per tile, not the computation: `load_force_ard` opens each of the 650 files (BOA and QAI of 325 dates) to build the cube (about 2 s), and they are read again for the block. On a tile of 3000 x 3000 pixels the computation is what counts; the timing of the TSA functions on a 500 x 500 cube is in [FORCE (TSA)](#force-tsa).

```bash
python benchmarks/vs_originals/force_tsa_run.py --jobs 8     # the folders of force_tsa.sh and NOISE=1 force_tsa.sh (SEN2A, LND08)
```

**A project's own parameter files.** Five TSA `.prm` files of a real project (Landsat 8 NIR monthly folds; Sentinel-2 indices with the RBF TSS and TSI; EVI polar metrics with their trends, changes and polar coordinates; EVI folds) were run as they are, with only what must change for the cube: the folders, the tile (`FILE_TILE`, `X_TILE_RANGE`, `Y_TILE_RANGE`), the threads, and `RESOLUTION` (the cube's pixels are 30 m). They were written for a FORCE before 3.11:

- `zeit.read_force_prm` reads four of them as they are, with a warning for the 14 keys of the older FORCE (off, without effect) and the 22 keys they lack, which take the template's defaults; it refuses the fifth, whose `DIR_HIGHER` and `DIR_PROVENANCE` are empty in the file;
- FORCE 3.11.00 refuses all five as they are ("parameter X was not set" for the 22 keys), so for the comparison those keys are added to both copies with the values of FORCE's own template (`force-parameter`), and `CHUNK_SIZE` is set to the tile (the template's `0 0` is refused by FORCE).

On the Sentinel-2A and Landsat 8 noise cubes (with a companion run writing the TSI for the three that do not, for the classification), every file of FORCE is in Zeit's folder with the same structure and every value is equal or within 1, apart from the known differences above: 56 files, 59.1 million values, 0 unexplained. The polar run is 95.97% equal and 96.49% within 1 because of the 275,213 values of the change of the polar dates that FORCE's `in_ce` rescales; the rest are 99.98-100% equal and 100% within 1. FORCE took 0.45-5.5 s a run and Zeit 2.7-9.5 s.

```bash
python benchmarks/vs_originals/force_prm_real.py prepare <folder>   # reads the originals, writes the adapted copies
wsl -e bash -lc 'bash benchmarks/vs_originals/force_prm_real.sh'   # FORCE on each copy
python benchmarks/vs_originals/force_prm_real.py compare --jobs 8
```

### Tasseled Cap vs RStoolbox and FORCE

[`tasseled_cap`](../api/preprocessing.md#tasseled_cap) is compared with **FORCE 3.11.00**'s `TC-BRIGHT`, `TC-GREEN`, `TC-WET` and `TC-DI` (one matrix, Crist 1985, for every sensor) and with the R package **RStoolbox 1.0.2.2**'s `tasseledCap` (a matrix per sensor).

**FORCE.** FORCE's TSA on the synthetic cubes of the other FORCE comparisons (`INDEX = TC-BRIGHT TC-GREEN TC-WET TC-DI`, no interpolation, no noise filter, `TSS` written), a Sentinel-2A cube of 100 x 100 pixels and 325 dates and Landsat 8, 7 and 5 cubes of 200 x 200 pixels and 136 dates, with edge-case spectra (zeros, negatives, saturated values) in the Landsat ones. The input is FORCE's own `TSS` of the six bands (a second run with `INDEX = BLUE GREEN RED NIR SWIR1 SWIR2`, which FORCE writes as the raw int16; for Sentinel-2A its `NIR` is B8A, the eighth of its ten bands, and not `BROADNIR`), so that only the arithmetic is compared, and Zeit's float32 result is truncated as FORCE's `(short)` does.

| Cube | Observations computed | Values compared | Equal | Off by 1 | Beyond 1 |
|:---|---:|---:|---:|---:|---:|
| Sentinel-2A | 2,915,375 of 3,250,000 | 11,661,500 | 100% | 0 | 0 |
| Landsat 8 | 4,937,286 of 5,440,000 | 19,749,144 | 100% | 0 | 0 |
| Landsat 7 | 4,937,286 of 5,440,000 | 19,749,144 | 100% | 0 | 0 |
| Landsat 5 | 4,937,286 of 5,440,000 | 19,749,144 | 100% | 0 | 0 |

All four components are equal in every observation FORCE computes (the disturbance, `TC-DI`, is `TC-BRIGHT - TC-GREEN - TC-WET` accumulated in float32 in that order, as Zeit does), and the observations FORCE leaves as nodata are nodata in all four of its products. The equality is exact because Zeit adds the six float32 products in FORCE's band order; a matrix product by BLAS, which fuses and reorders them, would be off by 1 now and then.

**Timings.** A Landsat 8 cube of 500 x 500 pixels with 136 dates (34 million pixel-dates, 91.7% of them kept by FORCE's QAI screening), FORCE's compute stage with the four components less the same run with the six bands as indices (the same screening; the minimum of 3 runs, `force_time_ms.c` as above), against `zeit.tasseled_cap` of the whole cube (int16 in, float32 out, four components, the 8.3% that FORCE screens out included). Seconds.

| | FORCE | Zeit | Gain | Zeit, million pixel-dates/s |
|:---|---:|---:|---:|---:|
| 1 thread | 0.567 | 0.158 | 3.6× | 215 |
| 6 threads | 0.156 | 0.065 | 2.4× | 520 |

(FORCE's run with four indices keeps four bands in its time series and the other six, which favors FORCE's difference being too small; with the whole run FORCE takes 1.61 s with 1 thread and 0.39 s with 6.) The work is a few multiply-adds a value and memory-bound. Zeit's compiled core converts tiles of 4096 pixels of the six bands to float32 in a buffer that stays in the cache, adds the products in FORCE's order (no fused multiply-add) and writes each output value once; it reads 0.4 GB and writes 0.5 GB of float32, where FORCE writes 16 bits. A numpy version of the same arithmetic took 0.267 s and 0.189 s (0.8× FORCE on six threads).

**RStoolbox.** `tasseledCap(img, sat)` on a synthetic image of 1000 x 1000 pixels and six bands (mixtures of vegetation, soil and water with noise, reflectance 0-1), one thread.

| Sensor | Matrix | RStoolbox | Zeit, 1 thread | Speedup | Largest difference |
|:---|:---|---:|---:|---:|:---|
| Landsat 8 OLI | Baig et al. 2014 | 2.57 s | 24 ms | 107× | 8e-8 |
| Landsat 7 ETM+ | Huang et al. 2002 | 2.54 s | 51 ms | 50× | 7e-8 |
| Landsat 5 TM | Crist 1985 | 2.42 s | 28 ms | 88× | brightness 8e-8; greenness 1.5e-4; wetness 0.52 |

The OLI and ETM+ matrices are equal to 1e-7, the float32 rounding of Zeit against the double of R. For TM the brightness is equal and greenness and wetness are not, because RStoolbox's table has `+0.0002` and `+0.6806` for the SWIR1 weight of greenness and wetness, where Crist (1985) and FORCE have `-0.0002` and `-0.6806`: with those two numbers given to Zeit as `coefficients=`, all three components are equal to 8e-8. Zeit follows the paper. RStoolbox has no matrix for Sentinel-2, and Zeit gives Sentinel-2 Crist's, as FORCE does (the comparison with FORCE above).

### MNF vs SPy

[`mnf`](../api/preprocessing.md#mnf) is compared with **SPy 0.26** (Spectral Python, `spectral` on PyPI, MIT): `calc_stats`, `noise_from_diffs`, `mnf`, `reduce` and `denoise`. The comparison is by outputs only: SPy's source was not read for the implementation (Zeit's MNF was written from the papers), and SPy is called as a black box, its conventions measured below. There is no ENVI here; only its documented conventions (noise whitening, then a PCA; eigenvalues above 1 are signal; the inverse with the first components) are matched. The data are a synthetic image (512 x 512 x 50 bands, 6 smooth latent fields mixed into the bands, white noise of a standard deviation that grows from 0.5 to 5 across the bands, float32; also written as a GeoTIFF), SPy's own example **92AV3C** (AVIRIS Indian Pines, 145 x 145 x 220, int16, with the documented noise subregion `[117:137, 85:122]`, `noise_region=(85, 117, 122, 137)`) and the 350 x 350 window of the **EnMAP** L2A scene of the [unmixing tutorial](../tutorials/unmixing.md) (218 bands: the 6 that the scene leaves empty are dropped; int16, no NoData in the window). SPy takes `float64` `(rows, cols, bands)`; Zeit takes the file's own dtype.

**SPy's conventions, measured** (each by comparing its output with the definition, one convention matching to 1e-10 and every other to 1e-6 or worse):

| SPy | What it does |
|:---|:---|
| `calc_stats(X)` | The mean and the covariance with divisor n - 1 (the divisor n differs by 4e-6 to 5e-5); `nsamples` is n. It is the **total** covariance of the image, signal plus noise. |
| `noise_from_diffs(X, direction)` | **Half** the covariance of the differences `z(p) - z(q)` of the pairs, **centred** on the mean difference, divisor m - 1, for each of `right`, `lower`, `lowerright` and `lowerleft`; its `mean` is the mean difference. It matches Zeit's `diff_h`, `diff_v`, `diff_diag` and `diff_antidiag` to 3e-17 to 1e-15 relative. |
| `mnf(signal, noise)` | The eigenvalues and eigenvectors are `complex128` (numpy's `eig`) with an imaginary part of exactly 0. |
| `reduce(X, num)` | The components of the noise-whitened, **centred** data, noise of unit variance: Zeit's `scale="noise"` components to a scale of 1 +- 7e-9 and an offset under 2e-8. |
| `denoise(X, num)` | Restores the mean (the bands rebuilt from the first `num` components, plus the image's mean), as Zeit's `mnf_denoise`; without it the difference would be 1e-3 to 170 band standard deviations. |
| `diff_hv` | SPy has no pooled estimator: Zeit's is the pooled covariance of the two directions, compared by building `GaussianStats` from SPy's two covariances with the pooled formula. |

**Agreement.** Every number is asserted by `benchmarks/vs_originals/mnf.py`, which stops with an error otherwise.

| | Synthetic 512 x 512 x 50 | 92AV3C | EnMAP 350 x 350 x 218 |
|:---|---:|---:|---:|
| Eigenvalues from the same statistics (`from_covariances` against `spy.mnf`), largest relative difference | 1.5e-14 | 7.5e-13 | 4.4e-12 |
| Components `reduce(num=all)` against `zeit.mnf`, largest difference over a component's standard deviation, components with separated eigenvalues | 2.4e-7 (48 of 50) | 5.4e-7 (220 of 220) | 6.7e-6 (216 of 218) |
| Clusters of near-equal eigenvalues (relative gap under 1e-4), compared as subspaces: largest principal angle | 0 (1 cluster of 2) | none | 2.1e-5 rad (1 cluster of 2) |
| `denoise(num=k)` against `mnf_denoise(k)`, over a band's standard deviation | 2.1e-7 (k = 6) | 8.6e-6 (k = 82) | 2.0e-6 (k = 40) |
| Noise covariance of Zeit's `diff_h`, `diff_v`, `diff_diag`, `diff_antidiag` against `noise_from_diffs`, relative | 2.3e-16 to 4.7e-16 | 7.5e-16 to 1.2e-15 | 3.5e-16 to 4.7e-16 |
| Eigenvalues of those four end to end, and of the pooled `diff_hv` | 2.6e-14 at most | 1.2e-12 | 5.4e-11 |

(Zeit's components are float32, so their agreement with SPy's float64 is limited to about 6e-8 of their magnitude: the 8.6e-6 of 92AV3C is that rounding of values of several thousand digital numbers over a band standard deviation of tens.) The eigenvalues are `1 + SNR`; for 92AV3C 82 have an SNR of at least 1, for the EnMAP window 40, and the synthetic image's 6 are the 6 latent fields.

**Timings.** The best of 3 runs after a warm-up, SPy with 4 BLAS threads (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` = 4) against Zeit with `n_jobs=4`, and both with 1; the work at most 4 processors. Seconds. *Statistics* is `calc_stats` and `noise_from_diffs` in one direction (`lowerright`) against Zeit's pass over the image with `diff_diag`; Zeit's default `diff_hv` takes two directions and 0.095 s, 0.034 s and 0.351 s on 4 threads. *Fit* is `mnf(signal, noise)` against the eigenproblem. *Forward* is `reduce(X, num=k)` against `zeit.mnf(cube, k, transform=...)`, *denoise* `denoise(X, num=k)` against `zeit.mnf_denoise`, with k the components with an SNR of at least 1 (6, 82, 40). *Whole* is the statistics, the fit and the denoising together.

| Image | Step | SPy, 4 threads | Zeit, 4 threads | | SPy, 1 thread | Zeit, 1 thread | |
|:---|:---|---:|---:|---:|---:|---:|---:|
| Synthetic 512 x 512 x 50 | Statistics | 0.147 | 0.073 | 2.0x | 0.189 | 0.133 | 1.4x |
| | Fit | 0.0003 | 0.0004 | 0.8x | 0.0003 | 0.0004 | 0.6x |
| | Forward | 0.078 | 0.014 | 5.5x | 0.091 | 0.030 | 3.1x |
| | Denoise | 0.182 | 0.031 | 6.0x | 0.231 | 0.054 | 4.3x |
| | Whole | 0.347 | 0.109 | 3.2x | 0.392 | 0.174 | 2.3x |
| 92AV3C 145 x 145 x 220 | Statistics | 0.036 | 0.033 | 1.1x | 0.043 | 0.054 | 0.8x |
| | Fit | 0.016 | 0.012 | 1.3x | 0.010 | 0.012 | 0.8x |
| | Forward | 0.059 | 0.031 | 1.9x | 0.079 | 0.059 | 1.3x |
| | Denoise | 0.116 | 0.057 | 2.0x | 0.170 | 0.109 | 1.6x |
| | Whole | 0.179 | 0.100 | 1.8x | 0.224 | 0.175 | 1.3x |
| EnMAP 350 x 350 x 218 | Statistics | 0.363 | 0.234 | 1.6x | 0.448 | 0.497 | 0.9x |
| | Fit | 0.014 | 0.012 | 1.1x | 0.010 | 0.012 | 0.8x |
| | Forward | 0.221 | 0.080 | 2.8x | 0.287 | 0.168 | 1.7x |
| | Denoise | 0.616 | 0.170 | 3.6x | 0.922 | 0.331 | 2.8x |
| | Whole | 1.054 | 0.506 | 2.1x | 1.390 | 0.834 | 1.7x |

The statistics and the fit are dense linear algebra, which SPy (on numpy) leaves to its BLAS and LAPACK, so Zeit is no faster there with one thread (0.8x to 1.4x); with 4 it wins by splitting the image in blocks. The transforms are where the gain is: Zeit applies the matrices to tiles that stay in the cache, writes float32, and for `denoise` fuses the forward and inverse transforms (`2 B k` operations a pixel).

**Memory.** The extra working set at the peak of the whole denoise (statistics, fit, `k = 8`), each library in its own process, above what the process holds once the image is loaded (SPy's float64 copy of the image counted in that base), 4 threads, MB:

| Image | SPy | Zeit |
|:---|---:|---:|
| Synthetic 512 x 512 x 50 | 504 | 224 |
| 92AV3C | 227 | 123 |
| EnMAP 350 x 350 x 218 | 1071 | 350 |

Zeit's include its float32 output (52, 19 and 107 MB) and the blocks of 8 MiB it holds per thread.

**Notes.**

- **Missing values.** SPy's `noise_from_diffs` has no mask, so the comparison uses windows without NoData, and Zeit is run with `nodata=None` (its default for integers without a NoData value is 0, which the EnMAP window has as a reflectance in water).
- **Few pairs.** 92AV3C's noise subregion has 740 pixels and 684 to 720 pairs for 220 bands, under the ten times the bands that Zeit warns below (the script silences it); SPy's result is the same, and as poor.
- **Eigenvalue order.** SPy sorts the eigenvalues descending, like Zeit; its eigenvectors have an arbitrary sign, Zeit's the rule of the correlation with the band it is most correlated with, so components are compared up to a per-component sign.

### ImproPhe vs FORCE

[`improphe`](../api/preprocessing.md#improphe) is compared with **FORCE 3.11.00**'s CF-ImproPhe (`CFIMP`) and L2-ImproPhe (`L2IMP`), the code it is ported from (Frantz et al. 2016; GPL-3.0-or-later), on one synthetic tile (`force_improphe_cube.py`): a truth map of five classes in Voronoi patches (crop, forest, grass, water, urban, each a mix of two spectra with its own seasonal weight), a smooth gradient and a static brightness texture whose strength changes from patch to patch; **297 x 297 pixels of 10 m**. The fine data are 90 Sentinel-2A dates over 2018-2019 (10 bands; irregular revisit; clouds, shadows and swaths without data on 29 of them; the doys 1, 91, 181, 271 and 365 of 2018 among them, the limits of the seasonal windows; doys 91-250 of 2019 missing, so that a window is empty in that year; one column without any observation). L2's coarse scenes are 24 Landsat 8 dates at 30 m, block means (3 x 3) of the truth with noise, clouds and a hole of NoData; CF's is the year's peak NDVI of the truth at 30 m (int16, NoData -9999, a hole in each year). FORCE reads the 30 m files at 10 m by nearest neighbour, which for the integer factor is the replication of each pixel; Zeit's `reproject_match` onto the fine grid gives exactly that (checked). The fine cube Zeit gets is FORCE's own input, the BOA with the observations that FORCE's `SCREEN_QAI` drops set to NaN, so that only the method is compared. Parameters: `RESOLUTION = 10`, `KERNEL_SIZE` 100 and 200 (radii of 10 and 20 pixels, `mink` 1 and 6), `KERNEL_TEXT = 30`, `SEASONAL_WINDOW` `1 91 181 271 365` and `1 121 241 365`, both years predicted. `zeit.improphe(..., force=True)` truncated toward zero is compared with FORCE's int16 `_IMP` files over the pixels Zeit predicts.

**Two FORCE runs, and a trap in the conda package.** The principal components of FORCE take their eigenvectors from GSL's `gsl_eigen_symmv`, which calls a CBLAS, and Zeit's port follows GSL's own reference CBLAS. FORCE's reference build (conda-forge) is linked to OpenBLAS, so every configuration was run twice: **A**, as built (OpenBLAS with one thread), and **B**, with GSL's reference CBLAS preloaded (`LD_PRELOAD`). The file to preload is `libgslcblas.so.0.0.0`: conda-forge makes `libgslcblas.so.0` a symbolic link to `libcblas.so.3`, which is OpenBLAS again (a first "B" run with the link was A bit for bit; the check is that its `cblas_dnrm2` gives GSL's scaled sum of squares, not OpenBLAS's). FORCE's compute is deterministic in each run, and the two differ only in the last bits of the covariance and eigenvectors.

| FORCE run | Product | Radius | Seasons | Values compared | Equal | Within 1 | Largest difference |
|:---|:---|---:|:---|---:|---:|---:|---:|
| B (GSL's CBLAS) | CF 2018 and 2019 | 10, 20 | 4 and 3 windows | 8 x 88,065 | **100%** | 100% | 0 |
| B | L2, 24 scenes x 6 bands | 10, 20 | 4 and 3 windows | 4 x 12,516,660 | **100%** | 100% | 0 |
| A (OpenBLAS) | CF | 10 | 4 windows | 2 x 88,065 | 100% | 100% | 0 |
| A | CF | 10, 20 | 3 windows (and 20 with 4) | 6 x 88,065 | 99.998-99.999% | 100% | 1 |
| A | L2 | 10 | 4 and 3 windows | 2 x 12,516,660 | 99.9975-99.9977% | 100% | 1 |
| A | L2 | 20 | 4 windows | 12,516,660 | 99.9967% | 99.9997% | 11 |
| A | L2 | 20 | 3 windows | 12,516,660 | 99.9980% | 100% | 1 |

With FORCE built on GSL's own CBLAS the integer outputs are identical in every value, so are the intermediate arrays (the seasonal means, the principal components after the standardization and the texture of CF at radius 10 on the cube with band noise below, compared on a copy of FORCE's build that writes them: 100% of the pixels bit for bit, 3 and 2 components for the two years). With OpenBLAS the outputs differ in 0.002-0.003% of the values: the last bits of the eigenvectors move the standardized components by about one float32 unit, and a neighbour whose distance sits on one of the five thresholds goes in or out (perturbing the components of Zeit's own run by one unit in the last place moves the pixel with the largest difference between 3217.5 and 3221.5, FORCE's value being 3221). A second cube with a static noise of 10% of every band in every pixel (`--band-noise 0.1`, `NOISE=0.1` in the script; its seasonal means are nearly collinear in 2019, where one window is empty and takes the mean of all the scenes: the smallest eigenvalues are 0.12 against 2.9e7 for the largest, and the eigenvectors that FORCE's transposed projection uses depend on the rounding) gives the same B result, 100% equal (CF at radii 10 and 20, L2 at 10), and for A 99.98% equal in 2018 and 99.1-99.6% in 2019 (99.97% within 1, differences up to 644): in a rank-deficient case FORCE's own result depends on the BLAS it is linked to.

Where FORCE does not predict (screened by its QAI in the scene, or a NoData coarse value) it writes, in the L2 outputs, the coarse value as it is (the cloud reflectance of the scene) and the NoData value for the hole, and in the CF output a 0 (all 144 pixels of the 2018 hole); Zeit leaves them NaN. The pixels without any fine observation (a column) keep the coarse value in both.

**What the transposed projection costs.** `force=False` (the paper's PCA, float means, day 365 in the last window) is not meant to equal FORCE's output. Against FORCE's (B), on the first cube, it correlates 0.9996-0.99998, 30-91% of the values are within 1, 85-99% within 1% and 98-99.9% within 5% (on the cube with band noise the correlation is 0.9964-0.9995 and 2-44% are within 1). Against the truth of the cube (the RMSE, in the unit of the data, over the pixels Zeit predicts), with a third run that keeps FORCE's projection but uses float seasonal means (`pca="force"`, `force=False`): no projection is better throughout. FORCE's is much better in 2018 at radius 20 and somewhat worse elsewhere; the same projection on float means, whose eigenvectors come out with other signs, keeps part of that gain in 2018 and is 38% worse in 2019 at radius 10. The quality of FORCE's components depends on the signs GSL gives its eigenvectors, which the principal components do not; that is why they are Zeit's default. Nearest-neighbour upsampling of the coarse data is several times worse than any of them:

| Data, radius | FORCE (and Zeit `force=True`) | Zeit default (principal components) | FORCE's projection, float means | Nearest neighbour |
|:---|---:|---:|---:|---:|
| CF peak NDVI x 10000, 2018, 10 / 20 | 77.7 / 40.8 | 102.1 / 115.4 | 78.6 / 58.8 | 647.7 |
| CF, 2019, 10 / 20 | 67.5 / 43.7 | 64.2 / 47.7 | 93.2 / 42.3 | 632.7 |
| L2 reflectance x 10000, 10 / 20 | 60.2 / 59.2 | 61.6 / 61.5 | 58.4 / 55.5 | 133.5 |
| the cube with band noise: CF 2018 / 2019, 10 | 627 / 570 | 665 / 576 | 673 / 573 | 805 / 797 |
| the cube with band noise: CF 2018 / 2019, 20 | 496 / 533 | 494 / 527 | 495 / 549 | 805 / 797 |
| the cube with band noise: L2, 10 | 186 | 184 | 189 | 210 |

**FORCE 3.11.00's L2IMP does not start as released.** `param-hl.c` registers the target sensor, main product and quality product of `phl->sen` only; for the secondary sensors (`SENSORS_LOWRES`) they stay NULL, so `retrieve_sensor(&phl->sen2)` fails with "Item with key (null) not found in JSON" and, with that fixed, the reading of the Landsat scenes dereferences a NULL `main_product` and crashes. The L2 runs use a copy of FORCE's build tree in which `param-hl.c` fills in the target sensor (`LNDLG`, the six Landsat bands) and copies the two products (`force_improphe_l2fix.sh`; the original tree and the installed binaries are untouched, and nothing of the ImproPhe code is changed). CFIMP runs with the installed binary.

**How the first comparison found a flaw in Zeit.** The first run of Zeit's port of GSL's eigensolver against FORCE agreed to 99.1-99.99% and, with the two builds of FORCE then thought to be A and B (the symbolic link above), looked the same for both. A copy of FORCE's build that writes the covariance, the eigenvectors, the components and the texture (`force_improphe_dump.sh`) showed the seasonal means and the covariance equal and the eigenvectors different in the last bits; a small C program calling GSL's reduction and QR steps on that covariance (`gsl_stages.c`), against the same stages of the port (`examples/gsl_stages.rs`), put the first difference in the first Householder step: GSL calls the C library's `hypot`, which on glibc is correctly rounded, and Rust's `f64::hypot` on Windows is the C runtime's, which is not. The port now has a correctly rounded `hypot`, and its tridiagonal reduction, orthogonal factor, eigenvalues and eigenvectors equal GSL 2.7's with its reference CBLAS in every bit.

**Timings.** The 153 x 153 pixel tile of the same kind (84 Sentinel-2A dates; CF, two years; L2, four Landsat 8 scenes), `RESOLUTION = 10`, `KERNEL_TEXT = 30`, FORCE's compute stage (screening, seasonal means, PCA, standardization, textures, neighbourhood step; no reading and no writing, which FORCE does in other threads; the minimum of 3 runs, `force_time_ms.c` as above) against the whole `zeit.improphe(..., force=True)` call on the same files (the best of 3; it includes the regridding of the coarse data), with 1 and 6 threads. Seconds. A tile this small cuts the circle of radius 50 at its edges, which favors both.

| Product, radius | FORCE, 1 thread | Zeit | Gain | FORCE, 6 threads | Zeit | Gain |
|:---|---:|---:|---:|---:|---:|---:|
| CF, 10 | 0.479 | 0.329 | 1.5× | 0.115 | 0.093 | 1.2× |
| CF, 20 | 1.169 | 0.790 | 1.5× | 0.270 | 0.194 | 1.4× |
| CF, 50 | 3.773 | 2.224 | 1.7× | 1.296 | 0.534 | 2.4× |
| L2, 10 | 1.683 | 1.036 | 1.6× | 0.419 | 0.274 | 1.5× |
| L2, 20 | 4.371 | 2.689 | 1.6× | 1.131 | 0.646 | 1.8× |
| L2, 50 | 15.293 | 7.133 | 2.1× | 3.958 | 1.675 | 2.4× |

The cost is the neighbourhood step, as FORCE's (one year or scene at radius 10 on 1 thread: 34 ms for the means, components, standardization and texture, 120 ms for the neighbourhood step; radius 50: 34 and 1,124 ms). Zeit's gain comes from the two passes of the neighbourhood step (the first finds the threshold, with an early exit of the sum of differences once it exceeds the last threshold, and the weights are computed over the kept neighbours only), the rows of the circle precomputed, and the components laid out by band; the arithmetic and its order are FORCE's, which is why the results are equal. FORCE's step is O(`pi h^2`) per pixel with all its neighbours' distances computed in full.

### The resolution merge vs FORCE

[`sentinel2_resmerge`](../api/preprocessing.md#sentinel2_resmerge) is compared with **FORCE 3.11.00**'s resolution merge (`resmerge-ll.c`: `resolution_merge_1`, the regression, `resolution_merge_2`, the ImproPhe-like weighted mean, and `resolution_merge_3`, STARFM, whose code FORCE adopts from the USDA-ARS version of Feng Gao; Frantz; GPL-3.0-or-later), the code it is ported from. FORCE runs the merge only inside `force-l2ps`, between the coregistration and the radiometric correction, so there is no program to feed an ARD tile to. The comparison is therefore with a C harness (`benchmarks/vs_originals/force_resmerge/`, built by `make_harness.sh` in WSL) made of FORCE's own functions copied verbatim (`resolution_merge_1`, `_2` and `_3`, `starfm`, `improphe_resmerge`, `rescale_weight_resmerge`, `distance_kernel`, `gauss_kernel`) behind shims that replace the brick and QAI accessors with plain arrays and masks, and linked statically to the real GSL 2.7 (`libgsl.a` and the reference `libgslcblas.a` of the conda env `force-ref`: conda-forge's `libgslcblas.so.0` is OpenBLAS, as for ImproPhe). It runs on one OpenMP thread, where FORCE's regression is deterministic.

In `force-l2ps` the 20 m bands reach the 10 m grid when the digital numbers are read: `GDALRasterIO` into the 10 m buffer, whose default resampling is the nearest neighbour, so each 20 m pixel is four equal pixels. The scene made by `force_resmerge.py` has that structure: **500 x 500 pixels of 10 m**, int16 reflectance times 10000 of six land covers (blocks of 40 pixels, an illumination gradient, 5% noise in every band), the six 20 m bands as 2 x 2 blocks, a patch of constant spectra and a patch of zeros (rank deficient fits), a stripe and 1% scattered pixels of no data (4,466 in all), two clouds (2,946 pixels) and their shadows (1,000). Zeit gets it as float32 with NaN where FORCE has the "off" mask, and `clear` from the cloud and shadow masks. `force=True` is compared with FORCE's int16 output over the 245,534 pixels with data (241,660 of them predicted, the others left as they were).

| Method | Band | Identical | Max \|difference\| |
|:---|:---|---:|---:|
| regression | red edge 1, 2, 3, B8A, SWIR1, SWIR2 | 100% (all six) | 0 |
| ImproPhe | red edge 1, 2, 3, B8A, SWIR1, SWIR2 | 100% (all six) | 0 |
| STARFM | red edge 1, 2, 3, B8A, SWIR1, SWIR2 | 100% (all six, 250,000 pixels each) | 0 |

Every value of the six bands is the same, for the three methods (STARFM, which predicts every pixel that is not off and writes 0 at the ones that are, is compared over all 250,000 pixels: 1,500,000 values, 0 differences; the first comparison, on a 300 x 300 scene, was also identical). That needed GSL's `gsl_multifit_linear` ported to the operation (the column balancing, `gsl_linalg_SV_decomp_mod` and the Golub-Reinsch iteration, the reference CBLAS without fused multiply-adds, and the correctly rounded `hypot` of the eigensolver port, since Rust's `hypot` on Windows is not glibc's); the matrix is the same for the six bands, so Zeit decomposes it once per pixel, which gives the bits of GSL's six decompositions.

**STARFM.** FORCE's `resolution_merge_3` tests the "off" flag of the wrong pixel when it averages the coarse images over 2 x 2 blocks (its counter `p` is incremented once per block, not per pixel). `force=True` keeps that, and writes `(short)0` at the pixels that are off; `force=False` tests the block's first pixel and keeps the input at the off pixels, and differs from `force=True` by 1.2-1.6 digital numbers on average (93% of the values within 1; up to 620 where a block is averaged in one mode and not in the other). Neither FORCE nor Zeit looks at the cloud and shadow flags in this method.

**What `force=False` changes.** The regression of FORCE writes each prediction into the band before the next pixel's window reads it. With `force=False` every window reads the original values: on this scene the two differ by 11-20 digital numbers on average (up to 490) and only 4-11% of the values are within 1, because the in-place sweep reads smoothed predictions where the other reads the blocks of the 20 m bands; `force=False` agrees with an independent least squares (numpy's `lstsq` on the same windows, 216 pixels) to 1e-4. ImproPhe has no feedback: the two modes differ by the truncation (all values within 1, 0.49 on average).

**Timings** (the first three rows from the first run; the STARFM row was measured later, with another session's cargo process running). The same scene, the whole call (FORCE: the merge function inside the harness, gcc -O2, OpenMP; Zeit: `zeit.sentinel2_resmerge`, release build on Windows, with its conversions), the best of 3, milliseconds. **The machine was not quiet**: other builds ran throughout (load 93-96%), so these are indicative, and nothing was re-measured later. FORCE's regression with 4 threads is racy (its output differs from the one-thread run); only its time is of use.

| Method | FORCE, 1 thread | Zeit, 1 thread (`force=False`) | FORCE, 4 threads | Zeit, 4 threads (`force=False`) | Zeit `force=True`, 1 / 4 |
|:---|---:|---:|---:|---:|---:|
| regression | 3,691 | 627 | 1,292 | 185 | 630 / 617 (one thread by design) |
| ImproPhe | 86 | 140 | 39 | 50 | 139 / 50 |
| STARFM | 175 | 247 | 180 | 81 | 247 / 80 (FORCE's `starfm` is serial: its OpenMP threads change nothing) |

Zeit's regression is 5.9 times as fast as FORCE's on one thread (the SVD is done once per pixel and not six times, in fixed-size arrays) and 7.0 times with four; its ImproPhe is slower than FORCE's C (0.6 times), where the time includes Python's conversions of the cube and the masks, and the kernel itself is small (13 neighbours).

**`zeit.starfm` (the general path) vs FORCE's `starfm()`.** FORCE's function is copied verbatim into a harness (`force_resmerge/make_starfm_harness.sh`); only its hard-coded two pairs, `nclass = 40` and uncertainty 0.002 are turned into globals, so that other pairs and parameters can be compared. On a synthetic 200 x 200 scene (textured classes, coarse images made by 4 x 4 block means and a blur plus a temporal change, a patch and scattered pixels with no data), `zeit.starfm` equals FORCE's float32 output in every value (`benchmarks/vs_originals/force_starfm.py`): radius 1, 5 and 12 with two pairs and three dates (118,570 values each), one pair and three pairs at radius 5, and `nclass` 20 with uncertainties 0.01 and 0.004: 592,775 values, 0 differences, and the pixels with no data are NaN in Zeit where FORCE writes 0. FORCE's `starfm()` fixes the number of pairs, `nclass` and the uncertainties for the Sentinel-2 merge (only the radius is an argument); Zeit's takes them all.

### The parallax cloud test and the cloud buffer vs FORCE

[`parallax_clouds`](../api/preprocessing.md#parallax_clouds), [`cloud_displacement_index`](../api/preprocessing.md#cloud_displacement_index) and [`buffer_mask`](../api/preprocessing.md#buffer_mask) are compared with **FORCE 3.11.00**'s `cloud_parallax` (`cloud-ll.c`; Frantz's own parallax step, the Cloud Displacement Index of Frantz et al. 2018) and `buffer_` (`imagefuns-cl.c`), the code they are ported from (Frantz; GPL-3.0-or-later; `cloud-ll.c` as a whole derives from Zhu's Fmask, whose parts are not ported). `cloud_parallax` runs only inside `force-l2ps`, after the potential cloud pixels and the variability probability that Fmask's part computes, so the comparison is with a C harness (`benchmarks/vs_originals/force_parallax/`, built by `make_harness.sh` in WSL) made of FORCE's own functions copied verbatim (`cloud_parallax`, `gauss_kernel`, `covar_recurrence`, `variance`, the queue, `buffer_`) behind shims that replace the brick and QAI accessors with plain arrays; the one line added to `cloud_parallax` hands the CDI (which the function does not return) to the harness. The scene made by `force_parallax.py` is **512 x 512 pixels of 10 m**, int16 reflectance times 10000: a land surface whose red edge 3 and NIR vary smoothly and independently; four textured clouds seen at the same place in B07 and B8A and 6 pixels aside in B08; three bright built-up patches (all bands at the same place, ratios changing alike); a bright patch with a 1 pixel offset and a variability probability of 0.93 (the second way into the cloud class); a variability field; 53,252 potential cloud pixels; 4,510 off pixels (a stripe, scattered ones, a block, the top rows); 798 saturated pixels; and a bright-pixel mask that excludes 13% of the scene. Zeit gets the same arrays (float32 with NaN at the off pixels, the masks as boolean arrays, the variability as float).

| Comparison | Identical |
|:---|---:|
| Cloud mask (42,709 cloud pixels in FORCE), `parallax_clouds` vs `cloud_parallax` | 100% (0 of 262,144 pixels differ) |
| CDI on the 20 m grid (14,050 blocks with one; 10,541 at or below -0.5; 659 above 0), bit for bit | 100% (0 of 65,536 blocks) |
| Four more scenes (other seeds; variability times 0.5 and 1.15), the mask and the CDI | 100% |
| `buffer_mask(force=True)` vs `buffer_`: FORCE's cloud mask at 30 and 15 pixels (300 m at 10 and 20 m), random masks at radii 1, 2, 3, 7, 12 and 30, blocks at the edges | 100% (0 pixels in 9 cases) |

One thread and four threads of Zeit give the same mask (FORCE's threads do not race either). The scene exercises both ways into the cloud class (CDI of -0.5 or less, and CDI below 0 with a high variability), the erosion, both region-growing passes, the off blocks, the saturated and the non-bright gate; the comparison does not isolate each path.

**What `force=False` changes in the buffer.** FORCE's loop skips the pixels within `r` of the image's borders and then replaces the mask by what it drew, so a True pixel near an edge is lost (and its disc with it); `force=True` reproduces that. By default Zeit keeps every pixel and clips the discs at the edge: it differs from FORCE only where a source within `r` of an edge would have drawn (17,943 of 262,144 pixels at `r = 30` on the cloud mask; 40 pixels for blocks touching the edges at `r = 5`).

**Timings.** A 2048 x 2048 scene of the same kind, milliseconds, best of 3 (FORCE: `cloud_parallax` inside the harness, gcc -O2, OpenMP; Zeit: release build on Windows). **The machine was not quiet**: other builds ran throughout (load near 100%), so these are indicative, and nothing was re-measured later. Zeit's "whole call" includes the conversions of the cube and the masks to FORCE's int16 units and booleans in numpy.

| | FORCE, 1 thread | Zeit, 1 thread | FORCE, 4 threads | Zeit, 4 threads |
|:---|---:|---:|---:|---:|
| `cloud_parallax` / `parallax_clouds`, the whole call | 246 | 449 | 85 | 257 |
| the same, the compiled core alone | 246 | 253 | 85 | 80 |
| `buffer_` / `buffer_mask`, radius 30, the cloud mask | 4,119 | **18** (229×) | 1,158 | **6** (193×) |

The parallax test costs the same in Zeit's core as in FORCE's C; Python's conversions of the cube are the rest. For the buffer, `BufferPlan` precomputes each active row's capped horizontal distance to the nearest true pixel (`hdist: Vec<u16>`) **once** per image (skipping empty rows) and applies a branchless auto-vectorizable `*dst |= d <= b` pass per row offset, bringing 2048 × 2048 at `r = 30` from `772 ms / 194 ms` down to **`18 ms`** (1T, **229× vs FORCE**) / **`6 ms`** (4T, **193× vs FORCE**) with 0 pixels differing across all 9 mask/radius cases (`r = 1, 2, 3, 5, 7, 12, 15, 30`). For 3D STAC `clear_buffered` (60 × 512 × 512, SCL), fusing same-radius classes via `dilate(A ∪ B) = dilate(A) ∪ dilate(B)` and calling `_core.parallax.buffer_cube` once per distinct radius cut uniform `r = 9` (4 classes) from `2.077 s → 0.142 s` (1T, 14.6×) and `0.452 s → 0.105 s` (6T, 4.3×), and multi-class `30/9/3` from `1.872 s → 0.243 s` (1T, 7.7×) and `0.408 s → 0.120 s` (6T, 3.4×).

### Topographic correction vs RStoolbox, GDAL and terra

[`topographic_correction`](../api/preprocessing.md#topographic_correction) is written from the published formulas (Horn 1981; Teillet et al. 1982; Soenen et al. 2005), so it is compared by outputs only: slope and aspect with `gdaldem slope` / `gdaldem aspect` (GDAL, `-compute_edges`) and `terra::terrain` (R, 8 neighbours = Horn), and the C-correction with **RStoolbox 1.0.2.2**'s `topCor(method = "C")` (the formula `rho (cos sz + c) / (cos i + c)`, `c = b / m` of the line `rho = b + m cos i`). `benchmarks/vs_originals/topocorr.py` (and `topocorr.R`) runs on synthetic terrain (hills of 1-6 km, slopes up to 62 degrees, median 22, 30 m pixels; no DEM ships with the repository) and a six-band scene made of a smooth vegetation/soil mix times `0.7 cos i / cos sz + 0.3` plus noise (sun zenith 38, azimuth 140).

**Slope and aspect**, 1000 x 1000 cells, maximum differences:

| | slope (degrees) | aspect (degrees) |
|:---|---:|---:|
| `terra::terrain`, inside (its edge is NA) | 8.1e-6 | 4.8e-5 |
| `gdaldem`, inside | 2.5e-4 (GDAL writes float32) | 0.089 (cells of almost no slope) |
| `gdaldem -compute_edges`, edge cells | 7.1 | 157 |

The edge cells are the one convention that differs: Zeit replicates the nearest cell and takes the difference over the single cell it spans (a plane's slope comes out exact on the edge); GDAL's `-compute_edges` does something else, and RStoolbox/terra leave the edge NA.

**C-correction.** RStoolbox is given Zeit's slope and aspect (radians), so that only the correction is compared. It fits the line on a sample of at most 10000 pixels of the image (random, with `spatSample`; all the pixels when the image has 10000), with no slope limit for `method = "C"`; Zeit on every pixel with a slope of at least `min_slope` (set to 0 here, to have the same pixels):

| Image | Zeit's `c` (six bands) | Max relative difference | Mean \|difference\| (reflectance 0-1) |
|:---|:---|---:|---:|
| 100 x 100 (RStoolbox fits on all the pixels) | 0.37, 0.36, 0.38, 0.32, 0.35, 0.37 | 4.3e-7 | 8.6e-9 |
| 1000 x 1000 (RStoolbox fits on 10000 of them) | 0.34 in every band | 3e-3 to 4.5e-2 (three runs) | 2e-5 to 1.7e-4 |

On the same pixels the two are the same computation (float32 against float64). With a sample the line, and so `c`, moves with the pixels RStoolbox happens to draw, and the correction by the same amount; the 1000 x 1000 figures change from run to run (RStoolbox draws a different sample each time). With RStoolbox's own `terrain` slope and aspect (NA on the edge) on the 100 x 100 image the maximum difference is 1.1e-4 in reflectance, from the slopes (float32 and edge cells).

**Timings.** Seconds, the best of 3, one thread, whole calls (Zeit's: slope and aspect, illumination, six regressions and the correction, with Python's conversions; RStoolbox's `topCor` of six bands, its sample of 10000): slope and aspect 1000 x 1000: `terra::terrain` 0.05, Zeit 0.037; the correction of 1000 x 1000 x 6: RStoolbox 0.41, Zeit 0.087 (4.7 times); 100 x 100 x 6: 0.06 and 0.003. RStoolbox fits on 10000 pixels where Zeit uses all of them (a million per band), so the correction itself is more work in Zeit. **One 2000 x 2000 x 6 date**, the whole call, Zeit only: 0.353 s with 1 thread and 0.117 s with 4 (SCS+C the same). The machine was not idle (other sessions' processes were running, load under 10% before the runs), so the times are indicative.

### The radiative transfer vs FORCE

The radiative transfer pieces of Zeit's core (`zeit_core::radtran`; the public atmospheric correction comes later) are a port of **FORCE 3.11.00** (David Frantz; GPL-3.0-or-later): all of `radtran-ll.c`, `wavelength` and `E0` of `table-ll.c` with the tables they read (the Thuillier irradiance, the HITRAN 2016 water vapour and the Bird and Riordan ozone absorption, the relative spectral response of Landsat 4, 5, 7, 8 and Sentinel-2A and B, 56 bands), `ozone_amount` of `gas-ll.c` and `localtime2gmt` of `sunview-ll.c`, with the overpass time of `standard_sunzenith`. The sun position (`sunpos`, and the zenith of `standard_sunzenith`) is not FORCE's `sun-cl.c` (adopted by FORCE from the NOAA calculator, whose license is not verified): it is `zeit_core::solpos`, a clean-room implementation from Meeus' *Astronomical Algorithms* (ch. 7, 25, 28) and NOAA's published documentation, so it is compared by the difference in degrees. The C harness (`force_radtran/`) compiles FORCE's `radtran-ll.c`, `table-ll.c` and `date-cl.c` as they are (and `sun-cl.c`, only as the reference of the sun position), with FORCE's flags (`gcc -O3 -fopenmp`, no `-ffast-math`), and copies the three functions of `gas-ll.c` and `sunview-ll.c` that cannot be compiled alone; both sides evaluate each function on the same float32 columns, and the bits of the outputs are compared.

| Function | Values | Bit for bit | 1 ulp | More |
| --- | --- | --- | --- | --- |
| The 23 functions of `radtran-ll.c` (grid of angles, AOD, MOD, elevation, the 56 bands with water vapour and ozone paths) | 5,477,447 | 5,477,447 | 0 | 0 |
| `wavelength`, `E0` (the 56 bands) | 112 | 112 | 0 | 0 |
| `ozone_amount` | 200,004 | 200,004 | 0 | 0 |
| `localtime2gmt` (year, month, day, day of year, hour, minute, second) | 1,400,000 | 1,400,000 | 0 | 0 |

The functions above are equal bit for bit (7,077,563 values of 27 functions). The sun position is not, and is reported in degrees against FORCE's `sunpos` (float32; 200,000 random places, dates and times, in 1984-2030, latitudes within 90 degrees; `standard_sunzenith` 200,000 with latitudes within 80):

| | Subset | Values | Mean | Maximum |
| --- | --- | --- | --- | --- |
| `sunpos` zenith | day (zenith < 90) | 101,593 | 0.0120 | 0.068 |
| `sunpos` zenith | night | 98,407 | 0.0124 | 0.088 |
| `sunpos` azimuth | day | 101,593 | 0.066 | 177 (sun within a fraction of a degree of the zenith) |
| `standard_sunzenith` | day | 170,711 | 0.0126 | 0.051 |
| `standard_sunzenith` | night | 29,289 | 0.0118 | 0.078 |

The difference is FORCE's: its Julian day is a float32, so it moves in steps of a quarter of a day (the error of the declination is a sawtooth of period 6 h, as large as 0.049 degrees at the equinoxes and 0.003 at the solstices, and is zero at 0, 6, 12 and 18 h UT); with the time at a multiple of 6 h the zeniths agree to 1e-4 degrees, and the signed difference has mean zero in every zenith band. Zeit's is the more accurate one (Meeus' method is 0.01 degrees against an ephemeris). Beyond about 82 degrees of latitude the overpass time of `standard_sunzenith` is NaN and the C turns it into `INT_MIN` hours: both sides then compute a sun position at an absurd instant and differ (402 cases), which has no meaning.

The other values are equal bit for bit: the arithmetic is the C's (`float` in `f32`, `double` where the C promotes, each float variable rounded where the C stores it; the products of two floats stay floats), and Windows' UCRT and glibc 2.39 give the same `sin`, `cos`, `tan`, `exp`, `pow`, `asin` and `acos` on these inputs. The first port of `wavelength` and `E0` summed `RSR*WVL` and `RSR*E0` in double where the C multiplies two floats, and was 1 ulp off in 5 bands: the harness found it. The relative spectral response is stored as the span between the first and last non-zero value of each band (the zeros add nothing to the sums). `python benchmarks/vs_originals/force_radtran.py`.


### Water vapour and gas transmittance vs FORCE

The rest of `gas-ll.c` of **FORCE 3.11.00** (David Frantz; GPL-3.0-or-later) is in Zeit's core (`zeit_core::gas`; the public atmospheric correction comes later): `wvp_transmitt_lut` (the transmittance of each band for 701 water vapour amounts and 101 air masses), `water_vapor` (the water vapour of each 60 m block of a Sentinel-2 image, found by a Nelder-Mead simplex so that the surface reflectances of the NIR band and of the water vapour band agree; GSL 2.7's `nmsimplex2` is ported in one dimension), `gas_transmittance` and `water_vapor_from_lut` (FORCE's daily and climatological `WVP_*.txt` files). The C harness (`force_gas/`) compiles FORCE's `gas-ll.c` as it is (but for its first include), with `radtran-ll.c` and `table-ll.c`, behind minimal stand-ins for FORCE's brick, `atc`, metadata and parameter structures, against the real GSL 2.7 linked statically with its own reference CBLAS (conda's `libgslcblas.so` is OpenBLAS, whose `dnrm2` rounds differently); the functions of `quality-cl.c`, `brick_base-cl.c`, `utils-cl.c`, `dir-cl.c` and `atc-ll.c` it uses are copied verbatim. FORCE's retrieval carries the last estimate of each OpenMP thread to its next pixel, so it depends on the number of threads; the harness runs with one thread, and Zeit's is that one-thread order (row-major blocks, one running sum).

| Scene (pixels, coarse cell) | LUT floats | Water vapour (`short`) | QAI after the fill | Gas transmittance, 13 bands | Blocks retrieved |
| --- | --- | --- | --- | --- | --- |
| 36 x 30, 120 m | 920,413 | 1,080 | 1,080 | 14,040 | 25 |
| 120 x 96, 120 m | 920,413 | 11,520 | 11,520 | 149,760 | 279 |
| 120 x 96, 60 m | 920,413 | 11,520 | 11,520 | 149,760 | 294 |
| 102 x 72, 300 m, low sun | 920,413 | 7,344 | 7,344 | 95,472 | 165 |
| 300 x 240, 300 m | 920,413 | 72,000 | 72,000 | 936,000 | 1,751 |
| 12 x 12, all water | 920,413 | 144 | 144 | 1,872 | 0 |

All 7,076,598 values are equal bit for bit (the LUT in float32, 0 ulp; the others whole numbers, 0 differences), and so are 300 of 300 `water_vapor_from_lut` scenarios on synthetic LUT files (random centres near and far from the sites, dates with and without a daily file, a month without a climatology, nodata 9999 and negative values, comments, doubled blanks and CRLF line ends, strict mode; 99 of them return -1). The scenes have a smooth water vapour field from 0.4 to 5 cm with a patch of 9 cm that cannot be retrieved, a sun and view geometry with cells outside the swath, an elevation for the 256 bins, TOA reflectances from the forward model plus noise, and a QAI with off pixels, shadow, water (some whole 60 m blocks) and other flags.

FORCE with 4 threads against FORCE with 1, on the large scene: 8,208 of 72,000 pixels differ, by 0.010 cm on average and 2.09 cm at most (the start value of the minimizer). Timings of the first run, one thread on both sides and not in a verified quiet window (so indicative only): FORCE 12.7 to 20.6 s per scene, almost all of it the LUT, Zeit 0.57 to 0.89 s for the whole call. `python benchmarks/vs_originals/force_gas.py`.

### Dark targets and the AOD vs FORCE

The first half of `aod-ll.c` of **FORCE 3.11.00** (David Frantz; GPL-3.0-or-later) is in Zeit's core (`zeit_core::aod`; the public atmospheric correction comes later). `extract_dark_target` finds the candidate dark targets of a type (water: SWIR2 under 2.5%, red under 20%, blue above NIR, a slope limit that depends on the elevation; vegetation: SWIR2 under 5%, red under 20%, blue below NIR, NDVI above 0.4, slope under 15 degrees), cuts them along the coarse grid so that none runs through the image, labels the 8-connected patches (Chang et al. 2004), measures their distance to the shore (Meijster et al. 2006), keeps the pixels whose spectrum decreases with the wavelength, and tabulates each target (bounding box, size, radius, mean illumination, sky view and elevation, the reflectance of the target and of its environment, three radii around it). `aod_lib_to_target` finds, for each spectrum of FORCE's water library (26 spectra, convolved with the spectral response of each band) or vegetation library (81), the AOD in each band at which the contaminated reference matches the target best (from -0.2 to 3 in steps of 0.001); `aod_from_target` fits a 2nd order polynomial (the Nelder-Mead simplex `nmsimplex2` of GSL 2.7, now ported in three dimensions) or an Angstrom power law to those AODs, and keeps the library spectrum with the highest R2; `aod_elev_dependency` finds the scale height of the aerosols with GSL 2.7's Brent minimizer. The shadow targets are disabled in FORCE 3.11.00 and are here. The C harness (`force_aod/`) compiles FORCE's `aod-ll.c` as it is (from its start to the end of `aod_polynomial_fit`, but for its first include), with `radtran-ll.c` and `table-ll.c`, behind minimal stand-ins for FORCE's brick, `atc`, metadata, parameter and topography structures, against the real GSL 2.7 linked statically with its own reference CBLAS; the functions of `quality-cl.c`, `brick_base-cl.c`, `utils-cl.c` and `imagefuns-cl.c` it uses are copied verbatim. The topography (`top_t`: binned DEM, slope, illumination, sky view; FORCE computes it in `topo-ll.c`, ported in [the next sections](#the-topography-vs-force)) is an input here, the same on both sides.

The scenes are Sentinel-2 at 10 m (13 bands of the spectral response table) on a land background with lakes (ellipses, one with an island), a river across the image that the grid cuts, ponds and streams too small or too narrow, salt-and-pepper water pixels, dark vegetation patches (some touching), cloud, cirrus, shadow and no-data regions, steep and high targets; the target spectra come from the forward model of the radiative transfer for a smooth AOD field and the libraries of FORCE, so that many targets pass the estimation.

| Scene (pixels, coarse cell) | Candidates (water / vegetation) | Valid after the fit | Values compared | Equal bit for bit |
| --- | --- | --- | --- | --- |
| 120 x 90, 150 m | 42 / 31 | 16 / 7 | 18,598 | 18,598 |
| 240 x 200, 300 m | 148 / 62 | 21 / 3 | 26,907 | 26,907 |
| 240 x 200, 200 m, noisy | 166 / 44 | 26 / 6 | 31,820 | 31,820 |
| 480 x 440, 300 m | 741 / 29 | 39 / 7 | 81,627 | 81,627 |
| 90 x 60, all cloud | 25 / 10 | 0 / 0 | 2,793 | 2,793 |
| 90 x 60, no candidates | 0 / 0 | 0 / 0 | 28 | 28 |

Per scene the values are the integers of the target lists (position, size, radius, grid cell), their floats (elevation, illumination, sky view, the reflectances of target and environment), the library AOD of every valid target, the fit (library spectrum, type of fit, R2, coefficients, fitted and estimated AOD) and the elevation factors (the scale height, the factor of the scene, of each coarse cell and of each target). In the four scenes with fits, 10 to 24 of the water targets have a successful 2nd order fit and the others, and all the vegetation targets, the Angstrom fit. Besides the scenes: `aod_elev_dependency` on 300 random lists of targets (9,703 values; in 89 of the cases Brent's method finds a minimum, in the others the AOD is taken as flat), `aodfileread` on 200 scenarios of synthetic `AOD_DDD.txt` files (nearest site, doubled blanks, CRLF, a file without a final newline, a day without a file: 200 of 200), and `dist_transform_` and `connectedcomponents_` on 7 random and smoothed images (104,133 values): all equal. In total 275,809 values, 0 differences.

FORCE runs its loops with OpenMP; the scene-average environment reflectance is a sum of doubles per thread, and the loop over the targets of `aod_from_target` gives each thread one `aodest`, `aodlog` and `aodfit` array that the next target it processes finds as the last one left it, so FORCE's output depends on the number of threads. The harness runs with one thread and Zeit's is that order (sums in pixel order, the arrays carried from target to target); with 4 threads FORCE gave the same targets and AOD on the large scene. Timings (one thread, not in a verified quiet window, so indicative only): extraction on the large scene FORCE 7 ms, Zeit 11 ms; estimation 27 ms and 24 ms. `python benchmarks/vs_originals/force_aod.py`.

### The AOD map vs FORCE and GDAL

The second half of `aod-ll.c` of **FORCE 3.11.00** is in Zeit's core too (`zeit_core::aod`, and `zeit_core::gdal_grid` for the interpolation; still no public function). `aod_map` adds the AOD of every valid target (water, shadow, vegetation), scaled from the target's elevation to the scene average, to its coarse grid cell with the squared R2 of its fit as weight, and divides; the cells without a target are marked (`xy_interp`). `interpolate_aod_map` interpolates the cells that have a green-band estimate with GDAL's `GDALGridCreate` and then smooths the result with a 3 x 3 mean in the cells with view data; `compile_aod` is the entry point: the AOD file or the global fallback, the bands of the estimation (visible and SWIR2), the extraction, the AOD per target, the elevation dependency, and the map, or the fallback if no target is valid.

What FORCE passes to GDAL: `GDALGridCreate(GGA_InverseDistanceToAPower, <"invdist" with its defaults: power 2, smoothing 0, no search radius, no limit of points, nodata 0>, k points, 0, nf-1, 0, ne-1, nf, ne, GDT_Float64, ...)`, once per band, over the whole grid (the nodes are at `(i + 0.5) * (nf - 1) / nf`, not at the cell centres; reproduced). With those options `GDALGridContextCreate` selects `GDALGridInverseDistanceToAPower2NoSmoothingNoSearchAVX` (`alg/gdalgridavx.cpp` of GDAL 3.9.3, the version of the conda env `force-ref`): the coordinates and values are rounded to `float`, 16 points at a time go into 8 `float` lanes (each lane adds the term of the first vector and then that of the second), the lanes are added from left to right, the remaining points are added one at a time (against a `double` threshold; the vector loop uses a `float` one), and `1 / r2` in the vector loop is the CPU's approximation `_mm256_rcp_ps`, not a division. Zeit's `gdal_grid.rs` does that operation by operation and calls `_mm_rcp_ss`, the scalar form of the same instruction. GDAL splits the rows among `GDAL_NUM_THREADS` threads and each cell is computed whole by one, so the thread count does not change the result.

Compared against the real `GDALGridCreate` (the harness links libgdal 3.9.3 of `force-ref`) and FORCE's `compile_aod` as it is (`OMP_NUM_THREADS=1`, `GDAL_NUM_THREADS=1`), on an Intel i5-13600K:

| | values | bit for bit | differ |
| :--- | ---: | ---: | ---: |
| `GDALGridCreate invdist`, 240 random grids (0 to 600 points, 1 x 1 to 60 x 50) | 143,903 | 143,903 | 0 |
| `compile_aod`, 16 runs on 11 scenes: AOD map, `xy_interp`, `atc->aod`, `Hp`, `Ha`, `xy_Ha`, `aod_bands`, return value | 51,690 | 51,690 | 0 |

The scenes: four ordinary ones (120 x 90 to 400 x 340 pixels of 10 m, up to 1,360 coarse cells of 100 m), one target (a lake) on an 8 x 6 grid and on a 2 x 2 grid, only water, only vegetation, targets that all fail the fit (no map, the fallback), no candidate target and all cloud (the fallback), the first scene again with an AOD file and with the AOD estimation switched off (with and without the file); the cells outside the swath keep no AOD. **The `rcpps` approximation depends on the CPU** (Intel's and AMD's tables differ: FORCE's own maps differ by about 1e-3 between the two), so "bit for bit" is on the same CPU; on a non-x86 target Zeit divides exactly. Only the AVX path of GDAL is ported; with `GDAL_USE_AVX=NO`, or on a CPU without AVX, GDAL uses its SSE path (four lanes, another order of the sums). Timings (one thread, not in a verified quiet window, so indicative only): `compile_aod` on the 400 x 340 scene, extraction through map, FORCE 78 ms, Zeit 73 ms; the 120 x 90 scene 13 ms and 12 ms. `python benchmarks/vs_originals/force_aod.py` (`--only-map` runs only this part).

### The topography vs FORCE

`topo-ll.c` of **FORCE 3.11.00** is in Zeit's core (`zeit_core::topo`; the public atmospheric correction comes later), and it is the `Top` that `compile_aod` reads. It is not `zeit.topographic_correction` (which corrects reflectance with the C and SCS+C methods from the papers, Horn's kernel in metres, and is unchanged): this is what FORCE's atmospheric correction derives from the DEM. `compile_topography` takes the DEM on the grid of the scene (FORCE warps the file with GDAL's `GDALWarpOperation`: resampling `DEM_RESAMPLING`, bilinear by default, nodata `DEM_NODATA`, -32767; no file means a flat DEM at 0 m; the warp is outside the core) and: grows the ocean (a no-data pixel next to a 0 m pixel becomes 0 m, scanning columns and rows in both directions), smooths the DEM with a box filter of `2k + 1` pixels, `k = 30 / res`, if the pixels are smaller than 30 m, computes slope and aspect (Horn 1981, in `float`, radians times 10000 as `ushort`; QAI flags: slope above 2 degrees, off where the 3 x 3 window has no data), the elevation statistics in km and the DEM binned in 255 classes (it fails outside -500 m to 9000 m), the illumination angle with the sun angles of the coarse cell under each pixel (QAI flag: deep shadow, poor, moderate) and the sky view factor. `cfactor_topography` derives the C-factor of the topographic correction on the SWIR2 band: the theoretical one (sky view, f-factor of the atmosphere) for flat pixels, the empirical one (the intercept over the slope of the regression of the SWIR2 reflectance on the illumination over a sparse neighbourhood of 3 km of sloped pixels of a similar SWIR index) where there are enough of them, then a 3 x 3 mean; `average_elevation_cell` averages the binned DEM over a coarse cell. The C harness (`force_topo/`) compiles FORCE's `topo-ll.c` as it is (but for its first include), with `radtran-ll.c`, behind minimal stand-ins for the brick, `atc` and parameter structures (no GSL, no GDAL); the functions of `quality-cl.c`, `brick_base-cl.c`, `utils-cl.c`, `stats-cl.c` and `atc-ll.c` it uses are copied verbatim; the warp of the DEM is a stub that hands over the DEM the harness holds.

The scenes are 14: a flat DEM (no file and zeros), a ramp, a cone and a valley with a low sun, mountains (sinusoids with noise) at 5, 10, 20, 30 and 250 m, a DEM with no-data holes and a frame, an ocean at 0 m with a no-data coast, a QAI with off pixels and flags already set, a QAI with nothing on, DEMs above 9 km and below -500 m (FORCE fails), and a large one (900 x 810 at 10 m with 3 km cells); the sun changes over the coarse grid, and the C-factor runs on a SWIR1 and SWIR2 made from the terrain and three land covers.

| What | Values | Equal | Differ | Largest difference |
|---|---:|---:|---:|---:|
| 14 scenes: return code, `atc->dem` (min, max, average, step; ulps), QAI afterwards, binned DEM, slope, aspect, illumination, sky view, C-factor, average elevation of the coarse cells | 11,620,508 | 11,620,508 | 0 | 0 |

The `atan`, `atan2`, `sqrt`, `cos` and `sin` of Windows' libm (Zeit) and of glibc 2.39 (FORCE, in WSL) gave the same bits in all of them. FORCE runs its loops with OpenMP and every one writes only its own pixel, except the sum of the elevation in `stats_topography` (`reduction(+)` of doubles): the last bits of the average elevation can depend on the number of threads (on the large scene, 4 threads against 1 gave every field equal, the average included); the harness runs with one thread and Zeit's sum is in pixel order. Timings (one thread, not in a verified quiet window, so indicative only): on the large scene `compile_topography` FORCE 71 ms, Zeit 84 ms; `cfactor_topography` 1,253 ms and 1,405 ms. `python benchmarks/vs_originals/force_topo.py`.

### The atmosphere of the coarse grid vs FORCE

`atc-ll.c`, `sunview-ll.c` and the functions of `atmo-ll.c` before the surface reflectance of **FORCE 3.11.00** are in Zeit's core (`zeit_core::atc`, `meta`, `sunview`, `atmo`; the public atmospheric correction comes later). `Atc::allocate` is `allocate_atc` (the whole `atc_t`: the Henyey-Greenstein terms, the environmental weighting, the wavelengths and solar irradiances, and the bricks of the coarse grid of 5 km cells, 256 elevation bins each for the families that depend on the elevation, with the band domains copied the way `copy_brick` does). `sun_target_view` computes the sun position and the view angles of every cell (Landsat: the distance to the nadir line fitted to the swath of the QAI by `viewgeo`, Sentinel-2: the grids of the metadata, with the pixels under a cell without data set off), the range of the cosines and the low sun flag. `atmo_angledep` gives, for the cells with a view angle, the phase functions, the gas transmittances (water vapour, ozone), the average elevation, the molecular optical depth at that elevation and the Fresnel reflection; `atmo_elevdep`, for each of the 256 elevation bins, the optical depths, the scattering transmittances, the path reflectance, the spherical albedo and the environmental weight, then the aerosol flag of the QAI; `interpolation_weights` and `interpolate_coarse` interpolate a coarse grid at a pixel without the cells that have no data; `apply_aoi` sets the pixels outside the area of interest off. The C harness (`force_atmo/`) compiles FORCE's `atc-ll.c` and `sunview-ll.c` as they are (but for their first include), copies the functions of `atmo-ll.c` verbatim (the rest of that file has the GDAL gridding and the level 2 compilation), with `radtran-ll.c`, `table-ll.c` and `date-cl.c`, behind minimal stand-ins for the brick, `meta` and parameter structures (no GSL, no GDAL).

Not FORCE's, and the same on both sides: the sun position (`sun-cl.c` is not opened; Zeit's `sunpos` is the clean-room `solpos.rs`, and the harness holds a table with the values Zeit gives for every coarse cell, looked up by the exact latitude and longitude, so the sun angles are not FORCE's bits), the warp of the map coordinates of a cell to longitude and latitude (GDAL in FORCE; an affine map here) and `brdf_factor` of `brdf-ll.c` (not ported: the factor is 1 for every band, which is what FORCE starts from; in Zeit the caller of `atmo_angledep` can pass a function). FORCE names the columns of the coarse grid `ne` and the rows `nf` in `atmo_angledep` and `atmo_elevdep` and takes the cell `e * nf + f`; on a grid with more columns than rows that takes the ozone's coordinates from a cell that is not the one written, and the port does the same (the scenes have both shapes).

The scenes are 13: Landsat at 100 m (800 x 700, a tilted swath), at 30 m (1200 x 1000, with an area of interest), 1000 x 400 and 400 x 1000 pixels (more columns than rows and the other way round), in December at 70 N (the sun below the horizon: 293,400 pixels with the low sun flag), in the south and west without an AOD map and the environmental weighting, with single scattering; Sentinel-2 at 20 m (1500 x 1200, three cells without view angles), at 10 m, at 60 m in two shapes, a whole tile (1830 x 1830 at 60 m: 22 x 22 cells, 13 bands) and a single coarse cell. Each has about 1,500 pixels for the interpolation weights on a coarse grid with cells without data (corners, edges, the centres of the cells, random pixels).

| What | Values | Equal | 1 ulp | More |
|---|---:|---:|---:|---:|
| 13 scenes: every field of `atc` after `allocate_atc`, `xy_sun`, `xy_view`, `cosszen`, `cosvzen`, `view`, the QAI after each stage, everything `atmo_angledep` and `atmo_elevdep` write, the interpolation weights and values, `apply_aoi` | 81,850,920 | 81,850,920 | 0 | 0 |

The `exp`, `log`, `sin`, `cos`, `tan`, `acos` and `atan2` of Windows' libm (Zeit) and of glibc 2.39 (FORCE, in WSL) gave the same bits in all of them. Every cell loop of FORCE writes only its own cell, so the result does not depend on the OpenMP threads (the harness runs with one); Zeit's are rayon loops over the cells and gave the same fields with 4 threads as with 1. Timings (one thread, not in a verified quiet window, so indicative only): on the whole tile `sun_target_view`, `atmo_angledep` and `atmo_elevdep` take FORCE 9 + 455 + 123 ms and Zeit 12 + 24 + 265 ms. `python benchmarks/vs_originals/force_atmo.py`.

### The surface reflectance and the Level 2 products vs FORCE

The rest of `atmo-ll.c` of **FORCE 3.11.00** is in Zeit's core (`zeit_core::l2`; the public atmospheric correction comes later): `surface_reflectance` (the BOA reflectance of a band from the coarse atmosphere interpolated to the pixel, with the environmental weighting of the adjacency effect, the topographic factor `A` and the BRDF factor), `background_reflectance` (the exponential moving averages of rings of 0.25, 1 and 4.5 km along the rows and the columns), `compile_l2_boa`, `compile_l2_qai`, `compile_l2_dst` (the distance to cloud, shadow and snow, `cloud_distance` of `cloud-ll.c`), `compile_l2_vzn` (the view zenith, the cells without data filled by GDAL's inverse distance weighting), `compile_l2_hot`, `compile_l2_aod`, `compile_l2_wvp`, `compile_level2` and `radiometric_correction`, which runs the stages in FORCE's order: the molecular optical depth of the scene, the water vapour (Landsat: the constant or the LUT; Sentinel-2: later), `atmo_angledep`, `compile_aod`, `atmo_elevdep`, `water_vapor` (Sentinel-2), `cfactor_topography`, `apply_aoi` and the products. The products are `short`s: truncated, NaN as 0, and saturated at -32,768 and 32,767 out of range (see below). Not ported: `compile_l2_ovv` (the quicklook), the warp of the products to the datacube (FORCE reprojects every product, and the coarse grid of the VZN, to the cube; here they stay on the grid of the scene) and `brdf_factor` of `brdf-ll.c` (the factor is a function the caller gives).

The C harness (`force_l2/`) is not a copy of functions: `main.c` is compiled against FORCE's own headers and linked with the object files that FORCE's `make` built for `force-l2ps` (`atmo-ll.o`, `aod-ll.o`, `gas-ll.o`, `topo-ll.o`, `atc-ll.o`, `sunview-ll.o`, `brick_base-cl.o`, `quality-cl.o`, ...), with the real GSL 2.7 (static, its reference CBLAS) and GDAL 3.9.3, so that `allocate_atc`, `sun_target_view`, `compile_topography` and `radiometric_correction` run as the L2PS runs them. Not FORCE's, and the same on both sides: the sun position (`sun-cl.o`'s `sunpos` is replaced by a table of the values Zeit's clean-room `sunpos` gives for every coarse cell), the map to longitude and latitude, the warp of the DEM file (the DEM the harness holds), `brdf_factor` (a factor of the view zenith and the band, in float) and the cloud flags (the QAI is given: FORCE's cloud detection is not ported). Like the parameter parser, a scene without `doatmo` has `doaod`, `dobrdf`, `dotopo` and `doenv` off (with `dotopo` and no atmosphere FORCE dereferences a C-factor it never computed and crashes).

One difference from FORCE's C is on purpose. FORCE converts to `short` without a limit, keeping the low 16 bits of an out-of-range value, and in `background_reflectance` two values can overflow: the reflectance without the environmental correction and the background reflectance, which a very bright pixel pushes past 3.2767. There the C wraps to a negative or small number and Zeit saturates. For this comparison alone, the binding has a key (`wrap_short`, not in the public API) that makes these two wrap as the C does. Each scene runs with it, against FORCE, and without it (the default), against that run.

The scenes are 14: Landsat at 30 m (800 x 700, all stages; AOD map), at 100 m (no environmental weighting, BRDF, `erase_cloud`, an area of interest), at 30 m without topographic correction and with single scattering, without the AOD estimation (the fallback), hazy (an AOD map with the high aerosol flag), without atmospheric correction (TOA), in December at 70 N with the sun below the horizon (flat DEM); Sentinel-2 at 20 m (1000 x 900, cells without view angles, an area of interest), at 10 m (BRDF, no environmental weighting), at 60 m in two shapes, at 20 m without atmospheric correction, a 1200 x 1200 tile (13 bands) and, last, a 240 x 240 one of 60 m with a block of TOA reflectance from 2.0 to 3.2767, which overflows. The TOA reflectance comes from the radiative transfer for soil (three spectra by region), lakes (the spectra of FORCE's water library), dark dense vegetation (its vegetation library), opaque, unsure and cirrus cloud, cloud shadow and snow, the vapour band absorbed for a smooth field of 0.6 to 3.5 cm, with noise; the DEM has relief, flat lakes and an ocean patch. Sentinel-2 images are a multiple of 6 pixels in each direction (see below).

| What | Values | Equal | 1 ulp | More |
|---|---:|---:|---:|---:|
| atc after the correction: status, the water vapour, `Hr`, `Ha`, `Hp`, `aodmap`, the elevation statistics, `cosszen`, `cosvzen`, `mod`, `aod`, `od` per band | 770 | 770 | 0 | 0 |
| atc: the 18 coarse bricks (`xy_*`, all bands) | 77,904 | 77,904 | 0 | 0 |
| atc: 15 families of 256 elevation bricks (`xyz_*`) | 25,161,984 | 25,161,984 | 0 | 0 |
| QAI at the end (off, cloud, shadow, subzero, saturation, vapour fill, aerosol, slope, illumination) | 6,843,208 | 6,843,208 | 0 | 0 |
| BOA, every band (6 bands for Landsat, 10 for Sentinel-2) | 56,212,080 | 56,212,080 | 0 | 0 |
| DST, VZN, HOT, AOD, WVP (5,403,208 pixels each) | 27,016,040 | 27,016,040 | 0 | 0 |
| gaseous transmittance maps of the 13 bands (Sentinel-2) | 26,642,304 | 26,642,304 | 0 | 0 |
| product lists, domains and wavelengths | 396 | 396 | 0 | 0 |
| total | 141,954,686 | 141,954,686 | 0 | 0 |

With the default rule the first 13 scenes give the same products as with the C's: none of them overflows. In the last one 92,825 values differ (204 of the QAI, 92,621 of the BOA) in 51,774 of its 57,600 pixels, far more than the block of 2,304 pixels, because the background reflectance spreads the wrapped values over the rings of the adjacency correction.

The scenes carry 6.8 million pixels of QAI and 55.6 million BOA values, with 6,700 to 200,000 pixels off per scene, 1,000 to 100,000 of cloud, up to 18,000 with a reflectance below 0 and up to 13,000 above 1; the AOD map exists in 8 of the 13 scenes (the aerosol flag 1 where it was interpolated, 2 for the hazy scene, 3 for the fallback). The `exp`, `log`, `sin`, `cos`, `pow` and `atan2` of Windows' libm (Zeit) and of glibc 2.39 (FORCE, in WSL) gave the same bits in all of them; the IDW of the VZN and the AOD map executes `rcpps` on both sides, so the bits agree on a given CPU (a test with fixed numbers would depend on the CPU's table: none here). FORCE's loops write only their own pixel or row (the vertical pass of the background reflectance is sequential here); Zeit with 4 threads gave the same products as with 1.

Two things the comparison found. (1) With the sun below the horizon (the cosine of the zenith negative) `wvp_transmitt` of the C is NaN: it sums the whole table of 1,991 wavelengths and the terms outside the band's window (`pow` of a negative base) poison the sum; the port summed over the window only and gave a finite number; it now sums the whole table where the air mass is not positive and finite (the same NaN). (2) `gas_transmittance` and `water_vapor` of a Sentinel-2 image whose width is not a multiple of 6 write and read past the end of each row, into the first two columns of the next (and past the end of the array for the rows, which crashed the harness): the pixels of the first columns get the transmittance of the last block of the row above. A real Sentinel-2 image is a multiple of 6 pixels (1830, 5490, 10980), so the port still cuts the blocks at the border and the scenes are multiples of 6.

Timings (one thread, not in a verified quiet window, so indicative only): `radiometric_correction` takes FORCE 1.1 s and Zeit 0.9 s on the Landsat 30 m scene (800 x 700), 6.0 s and 2.2 s on the Sentinel-2 20 m one (1000 x 900), 7.9 s and 3.7 s on the 1200 x 1200 tile. `python benchmarks/vs_originals/force_l2.py`.

### The Sentinel-2 Level 1C steps vs FORCE

`zeit_core::s2l1c` ports `parse_metadata_sentinel2` of `meta-ll.c` and the Sentinel-2 branches of `bounds_level1` and `convert_level1` of `read-ll.c` of **FORCE 3.11.00**. The C harness (`force_l1/`) runs FORCE's own functions on the metadata files of real granules (baselines 03.01 and 05.09, variants of the product file, a partial tile), with synthetic digital numbers, and Zeit runs on the same bytes.

One difference is on purpose. FORCE converts the TOA reflectance times 10000 to `short` without a limit, so that 32,767 or more keeps its low 16 bits: a saturated pixel (DN 65535, offset -1000) comes out as -1001. Zeit saturates it at 32,767. The script accepts a difference only where `(dn + radd) / scale * 10000`, recomputed in single precision, is 32,767 or more, the pixel is not off, FORCE's value is exactly the wrapped one and Zeit's is 32,767.

| What | Compared | Equal | Expected differences | Unexplained |
|---|---:|---:|---:|---:|
| metadata, grids, QAI and TOA of 8 scenes x 3 runs | 295,724,368 | 276,877,283 | 18,847,085 | 0 |

All the differences are in the TOA. About 6,100 per run are the saturated blobs; the variant with a quantification value of 1000, where every DN above about 4,300 overflows, has 6.2 million per run. `python benchmarks/vs_originals/force_l1.py`.

### The Landsat Level 1 steps vs FORCE

What `force-l2ps` does before the correction to turn a Landsat scene into digital numbers, metadata and quality bits is in Zeit's core (`zeit_core::landsat_l1`; the public Level 2 of Landsat comes later): `parse_metadata_landsat`, `parse_metadata_band` and `check_metadata` of `meta-ll.c` of **FORCE 3.11.00** (the MTL file is read line by line into a 1,024-byte buffer and split at ` =":` with the tag of each pair being the value of the pair before it, as the C does, so what it accepts and how it reads repeated or misplaced tags is the same: the first of a repeated constant wins, the file names of Collection 2, listed twice, are taken from the second list; the default `K1` and `K2` of Landsat 4, 5 and 7), and the Landsat branches of `bounds_level1` (no-data, saturation, the buffer of the no-data pixels), `impulse_noise_level1` (the 8-bit sensors; the QAI changes while the scan goes on, as in the C) and `convert_level1` (DN to TOA reflectance and brightness temperature as `short`, in the single precision arithmetic of the C).

Where FORCE's C has a bug, Zeit fixes it instead of reproducing it (four places, no compatibility switch), so the two are not equal everywhere:

- `check_metadata` tests `lmax` twice and never `lmin` (a typo): FORCE accepts a file in which a band has no `RADIANCE_MINIMUM` and goes on with the fill value (-32768) as the minimum radiance; Zeit refuses it ("error in Lmin").
- The tier of a Collection 2 file: the C sets it from `DATA_TYPE`/`PRODUCT_TYPE` (absent in Collection 2) and lowers it from `COLLECTION_CATEGORY` (`T2` is 2, `RT` 3), so a `T1` scene keeps the fill value, -32768. Zeit says 1 for `T1`, and the category wins over the product type.
- `impulse_noise_level1` flags a pixel where the largest standard deviation of blue, green and red is more than 15 above the second largest, but the C updates the second largest only when it finds a new maximum (standard deviations of 10, 40 and 30 give a second largest of 10, not 30). Zeit takes the true largest and second largest of the three; the rest (the QAI changing during the scan, the threshold of 15) is the C's.
- `convert_level1`: the reflectance is stored as `(short)(tmp * 10000)`, which wraps (gcc's conversion of an out-of-range float) where the reflectance times 10000 exceeds the `short`, as with a very low sun. Zeit clamps to 32,767 where it is 32,767 or more, the rule FORCE itself uses for the brightness temperature; values in range are truncated as before.

Still reproduced as the C does: the first value of a repeated tag wins, the first list of file names of Collection 2 is ignored, the rest of the `DATE_ACQUIRED` line is not read, the QAI changes during the impulse noise scan, a reflectance of zero or less sets the pixel off (the cirrus band gets 0), and the old style branch with the solar irradiance, which `check_metadata` makes unreachable.

The C harness (`force_l1/main_landsat.c`, next to the Sentinel-2 one of `force_l1.py`) is compiled against FORCE's own headers and linked with the object files that FORCE's `make` built for `force-l2ps`, so that `parse_metadata` (the real one: it finds the `*MTL.txt` of the scene directory the script writes and opens the first band file, a small GeoTIFF in EPSG:32623 with the USGS file name, for the projection), `bounds_level1`, `sun_target_view` and `convert_level1` run as the L2PS runs them; the reading of the band rasters is replaced by the given digital numbers. The harness is unchanged by the fixes. Zeit runs on the same MTL bytes and digital numbers; `convert_level1` is compared on its own, with FORCE's own `cZEN` of the coarse grid as the cosine of the sun zenith (the sun geometry of Landsat is compared in the section on the coarse grid above). The final QAI is compared without the low sun flag, which only `sun_target_view` sets. `check_metadata` calls `exit(1)` on a tier above the one the parameters accept: the script takes that as FORCE refusing the scene and expects Zeit's error.

The script turns every difference into an expected, explained one and exits with 1 on anything else:

- `tier` differs only where the MTL is Collection 2 with category `T1` (FORCE -32,768, Zeit 1). The extra scene without `RADIANCE_MINIMUM_BAND_3` is accepted by FORCE and refused by Zeit.
- The QAI after the bounds differs only in the 8-bit runs with the impulse noise detection. Both rules are replicated in Python on the same input (the QAI before the scan, and the blue, green and red DN; the scan is sequential because the QAI changes during it): the rule of the C reproduces FORCE's QAI exactly and the fixed rule Zeit's, in every run (0 pixels missed on either side). The C rule flags 1,095 to 1,241 pixels per run, the fixed rule 1,233 to 1,331, and 672 to 753 pixels differ.
- The final QAI and the TOA differ only (a) where the off flag differs after the bounds (the side that is off says no-data in every band; the other side has a value) and (b) where FORCE's reflectance wrapped and Zeit's is 32,767: identified by recomputing `tmp * 10000` in single precision from the DN, the MTL constants and FORCE's `cZEN`, and requiring FORCE's value to be exactly the wrapped one.

The scenes are 16 (MTL files written by the script with the layout of the USGS files, 520 x 440 pixels, a Landsat swath of a tilted parallelogram of valid pixels in a frame of zeros): Collection 2 Landsat 8 and 9 (16 bit, nine bands with the cirrus and the thermal band), Landsat 7 (8 bit, `B6_VCID_1` as the thermal band), Landsat 5 and 4 (the latter with no `K1`/`K2`), Collection 1 files (the old tags `BAND1_FILE_NAME`, `LMAX_BAND1`, `QCALMAX_BAND1`, `END_GROUP = L1_METADATA_FILE`; Landsat 5 and Landsat 7 with `BAND61`, both with the default constants), tiers (a T2 scene with the maximum tier 1, refused by both, and 2; an `RT` scene; an `L1GT` file with the maximum 1, refused, and 2), two scenes in December at 52 N (the sun low: 166,000 to 168,700 pixels with the low sun flag, and in the Landsat 8 scene 11,300 reflectances that overflow the `short`), a scene whose thermal band is all zeros (both refuse) and a Landsat 8 scene without `RADIANCE_MINIMUM_BAND_3` (one run). Each accepted scene runs with and without the buffer of the no-data pixels and with and without the impulse noise detection. The digital numbers are smooth fields with noise, with a hole in every band, a block that is 0 in one band, in the thermal band or in the cirrus band alone (not no-data), saturated blobs in one band, in all bands and in the thermal band (not tested), spikes of impulse noise in the blue, green and red bands, a region of random values, low values that make the reflectance negative (the pixel is set off by `convert_level1`: 3,500 to 4,000 pixels per run) and values that make the cirrus reflectance negative (0).

| What | Compared | Equal | Expected differences | Unexplained |
|---|---:|---:|---:|---:|
| every parsed field except the tier, 12 accepted scenes x 4 runs (bands: response function, `Lmax`, `Lmin`, `Qcalmax`, `Qcalmin`, reflectance factor and offset, `K1`, `K2`, wavelength, file name, domain; sensor, data type, saturation, thermal and cirrus band, path and row, date and time, size, resolution, corner, grid of the coarse atmosphere) | 5,472 | 5,472 | 0 | 0 |
| tier | 48 | 20 | 28 (Collection 2 `T1`: FORCE -32,768, Zeit 1) | 0 |
| scene without `RADIANCE_MINIMUM`: FORCE accepts, Zeit refuses | 1 | 0 | 1 | 0 |
| QAI after `bounds_level1` with `impulse_noise_level1` (all bits) | 10,982,400 | 10,970,940 | 11,460 (second largest standard deviation) | 0 |
| final QAI after `convert_level1`, without the low sun flag | 10,982,400 | 10,975,828 | 6,572 (off flag differs after the bounds) | 0 |
| TOA reflectance and brightness temperature, every band (7 or 9) | 84,198,400 | 84,096,472 | 101,928 (56,586 off flag differs after the bounds; 45,342 reflectance over `SHRT_MAX`: C wraps, Zeit clamps) | 0 |
| the 6 refusals (the two tiers; the thermal band of zeros, 4 runs): both sides refuse | 6 | 6 | 0 | 0 |
| total | 106,168,727 | 106,048,738 | 119,989 | 0 |

The differences are all in the 8-bit scenes with the impulse noise detection (the QAI) and in the scenes where a fix applies; the 16-bit runs, and the 8-bit runs without the detection, are equal bit for bit except for the tier and the clamp. Per run, 60,000 to 62,700 pixels are off after the bounds (the frame, the holes, the buffer, and the impulse noise: 1,100 to 1,300 pixels more in the 8-bit scenes with FORCE's rule, 1,230 to 1,330 with the fixed one), 1,301 are saturated, and `convert_level1` sets 3,500 to 4,050 more off; 740 to 1,290 temperatures come out above `SHRT_MAX` (the saturated thermal blob) and are `SHRT_MAX`. The `log` of the brightness temperature (Windows' libm in Zeit, glibc 2.39 in FORCE) gave the same bits in all of them; FORCE's loops write only their own pixel, so the result does not depend on the OpenMP threads (the harness runs with one), and Zeit's rows gave the same with 1 and 3 threads in its unit test. `python benchmarks/vs_originals/force_l1_landsat.py`.

### The Landsat Level 2 chain vs `force-l2ps`

The core's scene function (`zeit_core::l2scene::level2_scene`) takes a Landsat Level 1 scene as well as a Sentinel-2 one; the public Level 2 of Landsat comes later. It was compared with the real `force-l2ps` of **FORCE 3.11.00** (8 threads, no reprojection, every correction and optional product on), from the digital numbers to the products. **The scenes are synthetic**: a Collection 2 `MTL.txt` and one GeoTIFF per band for Landsat 8, 9, 7 and 5, 2300 x 2000 pixels, a tilted swath with lakes, vegetation, soil, clouds and shadows over a relief of whole metres. No real Landsat Level 1 scene has been compared yet.

**With FORCE's cloud flags, sun, geography and BRDF factor**, every value is equal: 956,802,688 values in 8 runs (4 scenes, with and without BRDF), 0 differ. Compared are the TOA reflectance and brightness temperature of each band, the QAI before and after the correction, the topography, the view angles, the BOA of the 6 bands, AOD, WVP, HOT, DST and VZN.

**With only the cloud flags from FORCE** (Zeit's own sun, BRDF factor and projection), with BRDF, reflectance times 10000:

| Scene | Mean difference, by band | Pixels above 10, by band | Largest difference | Largest where the cosine of the incidence angle is 0.2 or more |
|---|---:|---:|---:|---:|
| Landsat 8 | 0.04 to 0.09 | at most 0.002 % | 11,371 | 28 |
| Landsat 9 | 0.93 to 2.06 | 0.02 to 0.96 % | 25,436 | 477 |
| Landsat 7 | 0.06 to 0.16 | at most 0.005 % | 2,815 | 144 |
| Landsat 5 | 0.20 to 0.50 | 0.05 to 0.10 % | 27,856 | 296 |

The largest ones are on slopes the sun only grazes, where the topographic correction magnifies a small difference of the sun angle.

Not covered: `WATER_VAPOR` was `NULL` in FORCE's parameter file, which gives a water vapour of 0, so a run with a water vapour table or another constant is not part of this comparison.

### Sentinel-2 L1C to Level 2 (`zeit.level2`)

[`zeit.level2`](../api/preprocessing.md#level2) runs the whole chain on a `.SAFE` directory: the bands, the geography, the DEM on the grid of the scene, Zeit's Fmask and the correction of the core. It was compared with `force-l2ps` of **FORCE 3.11.00** (8 threads) on tile 23LKC (Brazil, UTM 23S, 10980 x 10980 pixels at 10 m), reflectance times 10000. The scenes and the FORCE outputs are not in the repository (`ZEIT_L2_REAL_DATA`).

**With FORCE's cloud flags, sun, geography and BRDF factor** (the inputs that Zeit computes in its own way, which the public function does by itself, are FORCE's here, dumped from `force-l2ps`: the flags, the sun, the geography and the BRDF factor, which `zeit.level2` takes from the NBAR c-factor instead; `python benchmarks/vs_originals/force_l2ps_real.py --modes dump`), BOA (10 bands), QAI, AOD, WVP, HOT, DST and VZN are equal in 100 % of the pixels in three runs: 2023-07-28 without BRDF, 2023-07-28 with BRDF (baseline 05.09) and 2021-07-28 without BRDF (baseline 03.01). In 2023 that is 120,560,400 pixels per band.

**With only the sun from Zeit's clean-room implementation** (FORCE's cloud flags), 2023 without BRDF; the sun differs from FORCE's by up to 0.0105 degrees:

| Band | Equal pixels | Mean difference |
|---|---:|---:|
| Blue | 75.04 % | 0.56 |
| Green | 80.91 % | 0.40 |
| Red | 82.99 % | 0.31 |
| NIR | 82.72 % | 0.24 |
| SWIR1 | 87.63 % | 0.12 |
| SWIR2 | 92.45 % | 0.08 |

**With a resolution merge** (`merge=` of `level2`, FORCE's `RES_MERGE`; `--modes dump --merge starfm`, FORCE with `NTHREAD 8`, the same scene, no BRDF): with `STARFM`, `boa` of the ten bands, `aod`, `wvp`, `hot`, `dst`, `vzn` and `qai` are equal in all 120,560,400 pixels (0 differ, max |d| 0; the cloud flags of the dump against FORCE's final QAI: 0 differ; 218 water, 0 shadow and 1086 vegetation targets, as FORCE). The core and the merge take 152 s (call 153 s) against 318 s of `force-l2ps` (its `starfm` is serial). ImproPhe and the regression (FORCE with one thread) differ in a few pixels of the merged bands (ImproPhe 9 to 70 pixels per band, by 1 to 3; regression 196 to 271 pixels, by 2 to 12); the cause was not investigated.

**The whole chain with Zeit's Fmask** (measured with `shadow_buffer=0, snow_buffer=0`, before those buffers existed; the defaults are now 90 and 30 m, so the shadow and snow bits of today have more pixels than the figures below): 141 to 147 s in total (113 to 119 s in the core) against 197 s of `force-l2ps`, both with 8 threads, on a machine that was not dedicated: these times are not a clean benchmark. The mask of cloud or shadow against FORCE's: 19.93 % of the pixels against 19.70 %, agreement 98.12 %, IoU 0.910. Only the shadow diverges, by construction: FORCE marks shadow also inside the confident cloud and uses another version of the Fmask.

**Against ESA's Sen2Cor L2A** of the same tile and date (`python benchmarks/vs_originals/level2_esa.py --scene 2023`; the L2A product with the baseline of the L1C: 05.09 and 03.01), both without BRDF (Sen2Cor does not normalise it). It is another chain (another atmosphere model, another aerosol and vapour retrieval), so no equality is expected; FORCE against the L2A is the control. On the 20 m grid (10 m bands averaged in 2 x 2 blocks), on the pixels valid in the three products, clear in both masks and classified by the SCL as vegetation or bare soil (23,405,935 pixels in 2023, 29,833,692 in 2021). Bias is Zeit (or FORCE) minus L2A, in reflectance times 10000:

2023-07-28 (baseline 05.09):

| Band | Zeit-L2A bias | MAE | RMSE | FORCE-L2A bias | MAE | RMSE |
|---|---:|---:|---:|---:|---:|---:|
| BLUE | -24.58 | 30.46 | 37.22 | -25.13 | 30.69 | 37.59 |
| GREEN | -5.44 | 20.16 | 28.19 | -5.71 | 20.16 | 28.20 |
| RED | 6.16 | 23.23 | 35.20 | 6.05 | 23.21 | 35.15 |
| REDEDGE1 | -64.61 | 71.03 | 82.84 | -64.68 | 71.06 | 82.87 |
| REDEDGE2 | -9.31 | 44.48 | 67.31 | -9.35 | 44.47 | 67.27 |
| REDEDGE3 | -30.11 | 60.25 | 82.21 | -30.14 | 60.25 | 82.18 |
| BROADNIR | 61.31 | 72.32 | 100.68 | 61.30 | 72.30 | 100.64 |
| NIR | 34.94 | 57.41 | 92.32 | 34.92 | 57.38 | 92.27 |
| SWIR1 | -174.71 | 183.08 | 203.02 | -174.70 | 183.08 | 203.02 |
| SWIR2 | -242.22 | 243.48 | 266.27 | -242.22 | 243.47 | 266.27 |

2021-07-28 (baseline 03.01):

| Band | Zeit-L2A bias | MAE | RMSE | FORCE-L2A bias | MAE | RMSE |
|---|---:|---:|---:|---:|---:|---:|
| BLUE | -25.63 | 31.02 | 38.51 | -25.78 | 31.15 | 38.65 |
| GREEN | -26.52 | 31.77 | 38.46 | -26.61 | 31.84 | 38.52 |
| RED | -8.80 | 24.12 | 34.17 | -8.85 | 24.15 | 34.20 |
| REDEDGE1 | -64.06 | 70.99 | 82.56 | -64.07 | 70.99 | 82.54 |
| REDEDGE2 | -15.93 | 47.69 | 69.31 | -15.91 | 47.67 | 69.29 |
| REDEDGE3 | -26.01 | 57.82 | 80.77 | -25.97 | 57.80 | 80.76 |
| BROADNIR | 17.22 | 48.54 | 80.87 | 17.28 | 48.55 | 80.89 |
| NIR | 31.26 | 55.89 | 91.09 | 31.31 | 55.92 | 91.11 |
| SWIR1 | -165.83 | 176.38 | 196.73 | -165.81 | 176.36 | 196.70 |
| SWIR2 | -229.49 | 231.33 | 253.40 | -229.48 | 231.32 | 253.38 |

Zeit and FORCE are at nearly the same distance from the L2A in every band (the two groups of columns coincide to a few units, and the difference between Zeit and FORCE themselves is much smaller than either distance to the L2A). The L2A is 165 to 242 above both in the two SWIR bands; that bias was not checked against the literature, so it is not known which chain is closer to the truth. What the comparison says is that Zeit and FORCE agree, and that the L2A is another product.

**What was not done.** `zeit.level2` does not read from STAC, does not merge the 20 m products into one grid and does not coregister; it is for Sentinel-2 only. The image without any cloud target gives DST 32767 in every pixel, and that case was not compared with FORCE. The timings above are not a benchmark in a verified quiet window.

### The Level 2 tiles on a datacube grid vs FORCE (`zeit.to_force_cube`)

[`zeit.to_force_cube`](../api/data.md#to_force_cube) was compared with `force-l2ps` of **FORCE 3.11.00** (`DO_REPROJ = TRUE`, `DO_TILE = TRUE`, 8 threads) on a **synthetic** Sentinel-2 L1C granule (10980 x 10980 pixels at 10 m, UTM 32N, three cloud discs, a no-data block, 4 % noise on the cloud-free pixels so that any difference of interpolation shows; `benchmarks/vs_originals/force_cube_scene.py`). This scene is not a real one; a real pair of scenes follows below. FORCE's own Level 2 of that granule without reprojection (`DO_REPROJ = FALSE`) is the input of Zeit, which isolates the datacube step: the correction is the same in both. `python benchmarks/vs_originals/force_cube.py force|compare <run>`; FORCE through `benchmarks/vs_originals/force_cube/run_force.sh` in WSL.

| Run | Tiles compared | Tile list, names, `.prj`, structure, metadata | BOA values equal | QAI values equal | What differs |
|:---|---:|:---|---:|---:|:---|
| GLANCE-7, CC, all tiles (folder `europe`) | 4 | identical | 99.97 % | 99.99999 % | BOA by 1 in 0.025 %; QAI 15 to 36 values per tile of 225 million |
| EPSG:3035 (30 km tiles), CC, `MAX_CLOUD_COVER_TILE = 30` | 3 of 5 asked | identical (the cloudy tile with 94 % and the tile with no valid pixel are not written by either; the written ones have 0.0 and 8.9 % cloud) | 99.76 % to 99.99 % | 99.9999 % | BOA by 1; QAI 0, 1 and 5 values of 9 million |
| EPSG:3035, BL | 2 | identical | 99.81 % to 99.92 % | 99.99994 % | BOA by 1 |
| EPSG:3035, NN | 2 | identical | 99.9985 % | 99.9999 % | 2641 values of 198 million (BOA 1810 and 825, QAI 1 and 5), up to 779: a different neighbour |

**The whole difference is the version of PROJ.** The coordinates of the pixel centres in the source differ by 0.3 mm in y between the PROJ that Zeit's GDAL uses (9.8.1) and FORCE's (GDAL 3.9.3 with PROJ 9.6.2 in WSL); Python's own pyproj (9.5.1) and rasterio (9.8.1) differ by the same amount, so it depends on the version. Evaluating Catmull-Rom (Keys, a = -0.5) at the coordinates of FORCE's PROJ reproduces FORCE's BOA in 160,000 of 160,000 pixels of a window (0 differ) for both GLANCE-7 and EPSG:3035, and at Zeit's gives Zeit's values (0 differ for GLANCE-7, 2 for EPSG:3035): it is the same kernel and the same arithmetic, moved by 3e-5 of a pixel, which flips the rounding of one value in 4000 and a nearest-neighbour choice where a pixel centre falls on the edge of a source pixel (the QAI values listed). The bilinear and nearest differences were not traced to the pixel the same way. The tiles' upper left corners also differ by 4e-7 m in EPSG:3035: FORCE keeps the origin it projected in memory, the datacube grid has it rounded to the 6 decimals of the file.

**What it took to equal FORCE.** `gdalwarp`, and Zeit's own `zeit.load_raster(like=)`, give values different from FORCE's in 90 to 98 % of the pixels of this scene (by up to 150 DN) because they compute the source window of the warp and, with it, the scale of the kernel (`dfXScale`); FORCE calls the warper with the whole source as the window, so the scale is the ratio of the sizes. `to_force_cube` gives the warper that scale and the exact coordinates (`GDALGenImgProjTransform` without the approximating transformer), and the four-sample cubic and bilinear formulas of the warper follow.

Times, 8 threads: the plain Level 2 of FORCE 94 s, with GLANCE-7 reprojection and tiling 222 s; `to_force_cube` of the same scene on GLANCE-7 (4 tiles, 2.25 billion values each, ZSTD) 349 s before the warp was one image and about 590 s after, in a run in which the comparison was reading the files; these are not clean benchmarks.

**Two real scenes of the same day (the merge).** Two real Sentinel-2A L1C granules, T33UUU and T33UVU (5 June 2023, the same orbit, neighbouring tiles of Berlin that overlap, little cloud), were run through `force-l2ps` of FORCE 3.11.00 and `zeit.to_force_cube` with `PROJECTION = GLANCE7`, `RESAMPLING = CC`, `MAX_CLOUD_COVER_TILE = 75` and the default buffers (300 / 90 / 30 m). FORCE ran first on each granule with `DO_REPROJ = DO_TILE = FALSE` (the input of Zeit) and then on the two granules, T33UUU and then T33UVU, into the same folder with `DO_REPROJ = DO_TILE = TRUE`, where it merges the second into the tiles of the first. Zeit ran `to_force_cube` on the two flat outputs in the same order into one folder, and once for each scene alone, which gives the pixels of each origin (valid in the first scene only, in the second only, in both). The JPEG 2000 band files were first copied as GeoTIFFs, because the GDAL of FORCE's environment has no JPEG 2000 driver (`benchmarks/vs_originals/force_cube_real.py`).

The tile list (4 tiles of GLANCE-7 Europe, 15,000 x 15,000 cells), the file names, `datacube-definition.prj`, the profile, the band descriptions and all the metadata are identical. The values, by origin of the pixel:

| Tile | Origin of the pixel | Valid pixels | BOA values equal | QAI values equal | What differs |
|:---|:---|---:|---:|---:|:---|
| X0033_Y0023 | first scene only | 81.6 M | 99.76 % | 99.99998 % | BOA by 1 (all but 8 values); QAI 15 values |
| X0033_Y0024 | first scene only | 28.2 M | 99.72 % | 99.99998 % | BOA by 1; QAI 6 values |
| X0033_Y0023 | both scenes (merge) | 7.65 M | 98.54 % | 99.9974 % | BOA by 1 (99.8 % of the differences); QAI 196 values |
| X0033_Y0024 | both scenes (merge) | 3.16 M | 97.22 % | 99.9985 % | BOA by 1; QAI 49 values |
| X0033_Y0023, X0033_Y0024 | second scene only | 15.8 M, 8.2 M | 96.78 %, 95.49 % | 99.9992 %, 99.992 % | BOA by 1 in 99 % of the differences |
| X0034_Y0023, X0034_Y0024 | second scene only (no merge) | 37.3 M, 9.8 M | 94.22 %, 94.14 % | 99.9916 %, 99.984 % | BOA by 1 in 99 % of the differences |

The pixels of the first scene (and the tiles written by it alone) agree as in the synthetic scene: the same 0.3 mm of PROJ, BOA by 1 in 0.24 to 0.28 % of the values, and a few QAI values where the nearest neighbour falls on the edge of a source pixel. **The merge rule is exact.** FORCE's own two-scene tiles were checked against FORCE's own single-scene tiles (each granule run alone with the datacube, `CC`), combined as `brick_io-cl.cpp` does (both valid: the BOA mean truncated, the QAI `merge_qai_from_values`; one valid: that one): 0 values differ in 1.08 billion BOA values from 10.8 million pixels of merge, and in 10.8 million QAI values. No PROJ, no resampling and no correction enter that check. There is no pixel valid in one scene and nodata in the other that the two sides treat differently: the values valid on one side only are 10 of 282 million in a tile of the first scene, and none elsewhere.

**The second scene differs because FORCE's correction does.** For T33UVU, `force-l2ps` with the datacube writes a BOA that is not the BOA of its own flat run: with `DO_REPROJ = TRUE` or `DO_TILE = TRUE` it cuts the scene to the extent of the valid angle grids before the correction (`meta-ll.c`, around line 1107), which removes the no-data edge (data cover 67.9 % in the flat run, 71.0 % with the datacube) and changes the dark targets of the aerosol estimate (1009 of 14,410 against 1010 of 14,407; AOD 0.2363 against 0.2362). The BOA of the blue and green bands then differs from the flat one by a smooth 0.03 to 0.1 of a digital number, which moves the rounding of 6 % of the values by one. This was shown with nearest neighbour: FORCE with `RESAMPLING = NN` on T33UVU gives, at the pixel that Zeit's nearest neighbour takes from the flat output, a different value in 4.7 % of the values (blue 15.8 %, green 8.3 %, the two SWIR bands 0.3 % and 0.1 %); for T33UUU, whose data cover and aerosol estimate are the same in both runs, it differs in 0.002 %, and FORCE's bilinear differs from Zeit's in 0.24 %. The warper itself was checked apart: GDAL 3.9.3's cubic on a shifted window of the flat blue band gives the same value as the Catmull-Rom formula in 100 % of the pixels. So the larger difference of the second scene is a property of FORCE (its correction depends on `DO_REPROJ` and `DO_TILE`), not of the datacube step, and `to_force_cube` cannot reproduce it from the flat Level 2. In the merge it enters as half of the second scene's difference.

Times (8 threads, one job at a time): FORCE, flat Level 2 126 s and 91 s; with the datacube 201 s and 245 s (the second into the tiles of the first); `to_force_cube` 243 s and 498 s for the two scenes (a scene alone: 228 s and 510 s), 2.3 GB of tiles. These are not clean benchmarks.

**What was not compared.** `OUTPUT_OVV` and the other products (`DST`, `VZN`, `HOT`, `AOD`, `WVP`) are not written; OVV is a JPEG with its own subsampling, lossy. Landsat scenes. The merge of the QAI of two scenes was compared by the rule on FORCE's own files and by values against Zeit, but only for two scenes of Sentinel-2A on one day, with little cloud: the cloud and shadow flags of the merge are few in this pair.

### The mask buffers of `zeit.level2` vs FORCE

The cloud, shadow and snow buffers of [`zeit.level2`](../api/preprocessing.md#level2) were compared with `force-l2ps` of **FORCE 3.11.00** (`DO_REPROJ = FALSE`, `DO_TILE = FALSE`, 8 threads) on the same synthetic Sentinel-2 L1C granule as the datacube comparison above (10980 x 10980 pixels at 10 m). This tests the shape and the radius of the dilation apart from the detection (which differs: Zeit's Fmask is not FORCE's cloud detection). FORCE was run once with `CLOUD_BUFFER = 300`, `SHADOW_BUFFER = 0`, `SNOW_BUFFER = 0`: its QAI gives the masks before the buffers (confident cloud: state 2; shadow bit; snow bit). Zeit's buffer was applied to those masks (`to_qai` with the three buffers) and compared with two other FORCE runs of the same scene:

| FORCE run (cloud / shadow / snow, m) | Cloud ring (state 1) | Shadow bit | Snow bit |
|:---|---:|---:|---:|
| 300 / 90 / 30 | 5,508,698 pixels, 0 differ | 189,919 pixels, 0 differ | 151 pixels, 0 differ |
| 150 / 45 / 60 | 2,600,396 pixels, 0 differ | 90,938 pixels, 0 differ | 563 pixels, 0 differ |

The no-data bit is also equal. The scene has only a few snow pixels (6 before the buffer), so the snow check is weak on the number of seeds, but the 60 m disc is exact. Radii of 4.5 pixels (45 m) show the truncation of `int(buffer / res)`. In this scene FORCE also flags 5.98 million pixels as cirrus (state 3), which Zeit's Fmask does not; `cirrus=True` now does it (next section). FORCE through `benchmarks/vs_originals/force_cube/run_force.sh` (its arguments 9 to 11 are the three buffers), the comparison `python benchmarks/vs_originals/level2_buffers.py CORE_RUN RUN:300/90/30 RUN:150/45/60`.

### The cirrus of `zeit.level2` vs FORCE

The cirrus rule of [`zeit.level2`](../api/preprocessing.md#level2) (`cirrus=True`, `cirrus_buffer=`) was found from the outputs of `force-l2ps` of **FORCE 3.11.00**, not from its cloud detection code. The check is `python benchmarks/vs_originals/level2_cirrus.py`: synthetic scenes with a cirrus band from 0 to 0.2 at every elevation from 0 to 5000 m, with clouds, shadows, water and snow. Zeit gets the flags of the FORCE run without the cirrus (and FORCE's sun for Landsat) and puts its own cirrus in. The no-data, cloud, shadow, snow and water bits are compared.

| Scene | `CLOUD_BUFFER` / `CIRRUS_BUFFER` (m) | Cirrus in FORCE | Pixels that differ |
|:---|:---|---:|---:|
| Landsat 8, 2300 x 2000 | 300 / 0 | 1,323,732 | 0 |
| | 300 / 150 | 2,009,386 | 0 |
| | 0 / 0 | 1,333,557 | 0 |
| | 0 / 150 | 2,023,571 | 0 |
| Sentinel-2, 10980 x 10980 | 300 / 0 | 38,848,835 | 0 |
| | 300 / 100 | 52,776,718 | 0 |

This tests the cirrus alone. With Zeit's own Fmask the result also depends on the clouds and the snow it finds, which are not FORCE's. No real scene was compared.

### Speckle filters vs gee_s1_ard

The filters of [`zeit.speckle_filter`](../api/change-detection.md#speckle_filter) against [gee_s1_ard](https://github.com/adugnag/gee_s1_ard) (Mullissa et al. 2021; MIT), run as it is on Earth Engine, on the same pixels of a Sentinel-1 scene of Rondonia (192 x 192 pixels of 10 m, VV and VH, 7 x 7 windows, a border of 16 pixels left out, 51,200 values compared).

| Filter | Maximum relative difference |
|:---|---:|
| Lee (`enl=5`) | 1.5e-7 |
| Quegan and Yu (10 dates) | 2.4e-7 |
| Refined Lee, where the reference takes the same window and has `b >= 0` (25,720 values) | 1.5e-7 |

The refined Lee differs on purpose elsewhere. To choose the side of the edge the centre pixel is on, the reference compares signed differences of the sub-window means (`a - c > c - b`) instead of their absolute values. It finds the same edge direction as Zeit in every pixel, but takes the window across the edge whenever the contrast has one of its two signs: 49.2% of the values here. On synthetic steps of 10 dB with speckle of 4.4 looks, the relative RMSE within 3 pixels of the edge is 0.31 to 0.37 for Zeit in the four directions and both signs, and 0.32 to 1.56 for the reference. Its weight `b` is not limited to 0 or more (another 0.58%). Zeit's result equals the same formulas in numpy with these two corrections (6e-8), and the uncorrected ones equal the reference (1.5e-7).

On a synthetic cube of 30 dates x 2 bands x 1000 x 1000 with 8 threads, `quegan` takes 0.23 s, `lee` 0.21 s and `refined_lee` 1.8 s. `python benchmarks/vs_references/gee_speckle.py --cache gee_speckle.npz` (the cache is made with `--project` and `--ref`, see the script).

### Fmask 4.7, Landsat branch, vs the original MATLAB

The Landsat branch of Zeit's Fmask 4.7 (TM, ETM+ and OLI/TIRS, in `zeit_core::fmask`) was run against the original `.m` files of [Fmask 4.7](https://github.com/GERSL/Fmask) (GERSL, commit e32f5bd, MIT) in GNU Octave 11.3, on synthetic Landsat 30 m scenes with fixed seeds (`python benchmarks/vs_originals/fmask4_landsat.py`). The Octave side calls the real `.m` files in the order of `autoFmask.m`, with no change to them. The only copy is `NormalizeBT_rec.m`, made by the script, which adds two lines that record the samples and the fit.

The seven scenes cover Landsat 8 (with the cirrus band) and Landsat 5 and 7 (without it), with and without a DEM, with a brightness temperature that follows the DEM and one that does not, warm and cold clouds at three heights, their shadows, snow, water, urban surface, saturation and no data. Two of them have few clear pixels, or much snow, so that the matching path changes. Each function was also fed with the Octave output of the stages before it.

| Part of the Landsat branch | Result |
|---|---|
| `FmaskParameters` of the three sensors | equal |
| `DetectSnow` (`bt < 1000`), `DetectPotentialPixels` (`bt < 2700`, no cirrus test without the band) | equal in every pixel, whiteness and HOT bit for bit |
| `probwTemperature` | equal (single) |
| `NormalizeBT` (stratified samples with the 450 m rule, `regress`, the lapse rate) | same samples (574, 730 and 567 in the three scenes with a lapse), same slope to 1e-14 relative, same p-value; the normalized BT differs by at most 4e-12 hundredths of a degree |
| `problTemperature`, `t_templ`, `t_temph`, the land and water probabilities, the thresholds | equal, bit for bit in single; `t_templ` and `t_temph` agree to 1e-12 relative where the BT is normalized |
| `DetectPotentialCloud` (cloud mask with the cold cloud test) | equal in every pixel |
| `DetectPotentialFalsePositivePixels` with the BT (`graythresh`, `imbinarize`) | equal in every pixel |
| `ErodeCommissons`, the potential shadow, `MatchCloudShadow` with the Landsat geometry (`getSensorViewGeo`, `getRealCloudPosition`, `Tsimilar = 0.3`, `Tbuffer = 0.95`), the buffers and `cs_final` | equal in every pixel |

In all, 278 comparisons and 25,969,797 values, with no difference beyond the float noise of the fit. Octave took 81 minutes for the ten cases (its `rangesearch` in `NormalizeBT` takes about 15 minutes for each scene with a DEM); the Rust run takes 0.01 to 0.4 s for each scene.

Four things in this comparison are not an exact copy of MATLAB, and the first two matter:

- **`graythresh`.** Octave's `graythresh` takes a non-negative vector for a histogram, which MATLAB's does not, so it cannot be the oracle here. The Octave side uses a small `graythresh.m` written from the documentation of MATLAB (`im2uint8`, the 256-bin histogram and the Otsu level of `otsuthresh`), and Rust has its own version of the same description. So this part is checked against that description, not against MATLAB itself. The original `.m` gives `graythresh` a brightness temperature in hundredths of a degree, far above 1, so in practice only its sign counts: the level is 0.498 in every scene and the cold level is the lowest positive BT of the urban pixels. Zeit does the same.
- **The random draw.** `rng(1); randperm` of MATLAB cannot be reproduced in Octave. Both sides use the same seeded generator (as in the shadow step), so the comparison is exact, but the samples are not MATLAB's.
- **The fit.** `regress` solves by QR, Zeit by the closed form of the line, so the coefficients differ in the 14th digit. The p-value of Octave is `1 - fcdf`, which is 0 below about 1e-16; Zeit takes the upper tail of the incomplete beta.
- **The input.** `nd2toarbt.m` of Landsat gives the TOA reflectance (times 10000) and the BT (degrees Celsius times 100) as float32 and does not round them. `read_landsat_l1` of Zeit gives them on FORCE's scale, rounded to integers (`int16`), and the Rust core takes `float32` of those. Both sides of this comparison got the same rounded values, so the difference between `nd2toarbt.m` and FORCE's input is not measured here. It is the rounding to a whole number (0.0001 of reflectance, 0.01 degrees) and it can move a pixel that sits exactly on a threshold.

### The coregistration vs AROSICS

[`coregister`](../api/preprocessing.md#coregister) is a port of the global `COREG` of **AROSICS 1.14.0** (Scheffler et al. 2017; Apache-2.0), run here as it is in its own conda environment (`arosics-ref`, Python 3.14, GDAL 3.12, from conda-forge) by `benchmarks/vs_originals/arosics_driver.py`, on GeoTIFFs written by `benchmarks/vs_originals/arosics.py`, which then runs Zeit on the same files. AROSICS: `COREG(ref, tgt, ws=(256, 256), max_shift=5, max_iter=5, nodata=(nd, nd), align_grids=True, resamp_alg_deshift="cubic", ignore_errors=True)` and `calculate_spatial_shifts()`, then `correct_shifts()` for the aligned image. There is no satellite scene in the repository (the largest GeoTIFFs of `examples/data` are 25 x 25 pixels), so the pairs are synthetic, plus one of real image content: scikit-image's `camera` (512 x 512, 8 bit) with its copy moved by (2.3, -1.4) pixels (a cubic spline). The synthetic scenes are value noise (five octaves, 2-32 pixel features, 30 m cells) moved by known shifts.

| Pair | Size | Known shift (x, y) | Zeit's shift | AROSICS' shift | Difference |
|:---|:---|:---|:---|:---|:---|
| `synth_int` | 1024 x 1024 | (3, -2) | (3.000000, -2.000000) | (3.000000, -2.000000) | 1e-10 |
| `synth_sub` | 1024 x 1024 | (0.4, 1.7) | (0.285887, 1.783818) | the same | 9e-8 |
| `synth_neg` | 1024 x 1024 | (-4.25, 3.1) | (-4.157352, 3.070672) | the same | 1.1e-7 |
| `synth_zero` | 1024 x 1024 | (0, 0) | (0, 0) | (0, 0) | 6e-10 |
| `synth_margin_u16` (uint16, NoData 0; 300 columns and 200 rows of no data) | 1024 x 1024 | (2.5, -1.2) | (2.360820, -1.164250) | the same | 1.5e-7 |
| `synth_odd` | 1001 x 777 | (1.6, 0.7) | (1.710320, 0.768810) | the same | 6e-8 |
| `synth_small` (smaller than the window) | 200 x 200 | (1.3, -0.8) | (1.245660, -0.823640) | the same | 2.1e-7 |
| `synth_ws128` | 700 x 500 | (-2.2, 2.2) | (-2.121680, 2.124930) | the same | 6.7e-8 |
| `synth_diag_nodata` (a diagonal no-data edge) | 1024 x 1024 | (2, 1) | (2.000000, 1.000000) | the same | 8e-10 |
| `synth_4096` | 4096 x 4096 | (1.5, -2.5) | (1.585560, -2.393310) | the same | 1.2e-7 |
| `natural_camera` (uint8, NoData 0) | 512 x 512 | (2.3, -1.4) | (2.232950, -1.319590) | the same | 1.5e-8 |
| `synth_far` | 1024 x 1024 | (9, 0) | fails: above `max_shift` | fails: the same error | |
| `synth_flat` (constant) | 1024 x 1024 | (0, 0) | fails: window too small | fails: "matching window became too small" | |

(The subpixel part of a phase correlation is an estimate of a fraction, good to a tenth of a pixel on these scenes, not the known shift.) In all 13 pairs the two agree on whether the shift is found; on the 11 where it is, the integer part, the matching window (`[x0, y0, x1, y1]`, including the 200 x 200 image's, which AROSICS cuts to `[1, 1, 199, 199]`), the side of the final FFT window (128 where a whole-pixel shift was removed from the 256 window, 256 for the zero shift, 64 for the 128 window), the reliability (96.1-100%) and the structural similarity before and after the shift (0.9942-1.0000 after; the natural image 0.4858 to 0.9725) are equal, and the shifts differ by 2.1e-7 pixels at most: the single-precision noise of the two FFT libraries (scipy's pocketfft, rustfft), as both run the correlation in complex64. The aligned images (AROSICS' `correct_shifts()` resampled onto the same grid with GDAL's cubic, Zeit's `to_grid` with its port of the same kernel) differ by 0.00049 at most in float32 values of about 3000 (one unit in the last place), by 1 in the uint16 image (rounding), and are the same cells for whole-pixel shifts, over the pixels with data inside the 8 pixel border.

**Timings** (seconds, the best of 3; one pair at a time, with GDAL, OpenBLAS and OpenMP at 1 thread; **the machine was not idle**: other sessions' processes ran, 15-60% load before the runs, so these are indicative). AROSICS: `COREG(...)` plus `calculate_spatial_shifts()` (it reads the files, finds the footprints and overlap, takes the windows, correlates and measures the similarity). Zeit: the core's call on arrays that are already in memory, which is the same work minus reading the files, and the whole `zeit.coregister` of the date from `rioxarray`'s arrays, which also moves the whole image.

| Pair | AROSICS, `CPUs=1` | AROSICS, `CPUs=4` | Zeit, the core's estimate | Zeit, `coregister` (with the aligned image) |
|:---|---:|---:|---:|---:|
| `synth_sub` 1024 x 1024 | 0.038 | 0.040 | 0.011 | 0.039 |
| `synth_margin_u16` 1024 x 1024 | 0.080 | 0.080 | 0.011 | 0.035 |
| `synth_diag_nodata` 1024 x 1024 | 0.094 | 0.091 | 0.011 | 0.030 |
| `synth_4096` 4096 x 4096 | 0.174 | 0.178 | 0.035 | 0.323 |
| `natural_camera` 512 x 512 | 0.029 | 0.029 | 0.010 | 0.026 |

The estimate is 3 to 8 times faster in Zeit: AROSICS' cost is in the footprint polygon and the file reading, where Zeit's is the correlation of one window (about 10 ms of FFTs, similarities and the overlap of the two masks; it grows with the image only through that overlap, 35 ms at 4096 x 4096). `CPUs` makes no difference for AROSICS' estimate (it only parallelises the warps of `equalize_pixGrids` and `correct_shifts`, which a pair on one grid does not run), and a single date is a single thread in Zeit. The whole `zeit.coregister` of a 4096 x 4096 date is dominated by the cubic warp of its 16.8 million cells (0.29 s). **Eight dates of 2048 x 2048** (a cube, one reference): 0.51 s with `n_jobs=1` (64 ms per date) and 0.39 s with `n_jobs=4` (49 ms per date): the dates run at once in the correlation and the warp is the part that threads share the least.

### The local coregistration vs AROSICS

[`coregister_local`](../api/preprocessing.md#coregister_local) is a port of `COREG_LOCAL` of **AROSICS 1.14.0** (the tie point grid, the match of each point, `Tie_Point_Refiner`'s three filters and the warp by the control points), run as above in the `arosics-ref` environment by `arosics_driver.py local` (`COREG_LOCAL(ref, tgt, grid_res, window_size=(ws, ws), nodata=(nd, nd), align_grids=True, resamp_alg_deshift="cubic", tieP_filter_level=3)`, then `calculate_spatial_shifts()` and `correct_shifts()`; its `CoRegPoints_table` is written to JSON and the warped image to `.npy`), with `python benchmarks/vs_originals/arosics.py local run 1`, `... local run 4` and `... local compare`. The pairs are synthetic (the target is the reference's value-noise scene at the positions a smooth field of shifts moves it from: an affine part and a sinusoid, up to 3 pixels in `local_smooth`, `local_odd`, `local_2048` and `local_margin_u16`, up to 1.5 in `local_patches` and `local_ws128_fine`) plus scikit-image's `camera` warped by such a field (cubic spline, 8 bit). `local_patches` has three outliers planted in the target: a block of another texture, a featureless block and a block displaced 3 pixels more than the field (a good match that does not fit the model); `local_margin_u16` is uint16 with NoData 0, 300 columns and 150 rows of no data and a diagonal no-data edge.

Zeit runs `coregister_local(..., arosics_compat=True)` on the same files (the flag below) and its table is joined to AROSICS' on `POINT_ID`. Over the points both match:

| Pair | Size (cols x rows) | `grid_res` / `ws` | Points A/Z | Matched A/Z | Shifts (px) | Reliability | SSIM before / after | Windows equal | Control points A/Z |
|:---|:---|:---|:---|:---|---:|---:|---:|:---|:---|
| `local_smooth` | 1400 x 1200 | 256 / 256 | 30/30 | 30/30 | 1.4e-6 | 1.0e-5 | 5e-11 / 6e-6 | 30/30 | 27/27 |
| `local_patches` | 1400 x 1200 | 200 / 256 | 56/56 | 56/56 | 8.5e-7 | 4.3e-5 | 5e-11 / 4e-8 | 56/56 | 48/48 |
| `local_margin_u16` | 1100 x 1024 | 200 / 256 | 19/19 | 18/18 | 3.3e-7 | 5.1e-6 | 4e-9 / 5e-8 | 18/18 | 16/16 |
| `local_odd` | 777 x 1001 | 100 / 128 | 88/88 | 88/88 | 6.6e-7 | 2.8e-5 | 5e-11 / 2e-5 | 88/88 | 74/74 |
| `local_ws128_fine` | 700 x 900 | 64 / 128 | 165/165 | 164/164 | 5.4e-7 | 7.5e-5 | 5e-11 / 1e-5 | 164/164 | 147/147 |
| `local_2048` | 2048 x 2048 | 200 / 256 | 121/121 | 121/121 | 6.6e-7 | 1.1e-5 | 5e-11 / 8e-6 | 121/121 | 105/105 |
| `natural_camera_local` (uint8) | 512 x 512 | 64 / 128 | 81/81 | 74/74 | 2.0e-3 | 7.4e-6 | 4e-8 / 3e-4 | 74/74 | 67/67 |

(Largest absolute difference. The shifts of the natural image differ by 1.2e-7 at all points but one, at the top edge, where the 128 x 62 window's correlation peak moves by 2e-3: 8-bit data on a nearly degenerate window, the single-precision noise of the two FFT libraries. The similarity after the shift differs at the 1e-5 level in the float pairs and 3e-4 in the 8-bit image: GDAL's cubic of AROSICS' warp of the window against the port, at cells beside no data.)

**The points that are placed and the points that match are the same in all 7 pairs**, including the 62-pixel windows at the image edges and the window of the point (400, 200) of `local_margin_u16`, which AROSICS grows from the point to 162 x 164 pixels where the diagonal edge crosses its 256 window (x 319 to 481, y 118 to 282, the box of Zeit exactly; Zeit's first version, which only clipped the window, failed there: the branch of AROSICS that grows a box from the position, which the global comparison above never ran, is in the port now). Flags (the points that differ from AROSICS / flagged by AROSICS / flagged by Zeit, with `arosics_compat=True`):

| Pair | Reliability | SSIM | RANSAC | Any (`OUTLIER`) | Warped image, max / mean difference |
|:---|:---|:---|:---|:---|:---|
| `local_smooth` | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 3 / 3 | 0 / 3 / 3 | 0.00098 / 2.7e-5 |
| `local_patches` | 0 / 1 / 1 | 0 / 1 / 1 | 0 / 6 / 6 | 0 / 8 / 8 | 0.00098 / 2.0e-5 |
| `local_margin_u16` | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 2 / 2 | 0 / 2 / 2 | 1 / 1.6e-5 |
| `local_odd` | 0 / 3 / 3 | 0 / 3 / 3 | 0 / 9 / 9 | 0 / 14 / 14 | 0.00049 / 1.1e-5 |
| `local_ws128_fine` | 0 / 0 / 0 | 0 / 1 / 1 | 0 / 16 / 16 | 0 / 17 / 17 | 0.00049 / 9.7e-6 |
| `local_2048` | 0 / 0 / 0 | 0 / 2 / 2 | 0 / 14 / 14 | 0 / 16 / 16 | 0.00049 / 1.5e-5 |
| `natural_camera_local` | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 7 / 7 | 0 / 7 / 7 | 6 / 3.1e-4 |

The RANSAC flags are the same in every pair because the core reproduces scikit-image's `ransac` and numpy's `default_rng(0)`: the generator's first values and the samples of `Generator.choice(n, 6, replace=False)` are checked against numpy's output in the core's tests, and on the 54 points of `local_patches` the number of inliers at each of the 8 thresholds AROSICS tries (5, 7, ..., 19) is the same as AROSICS'. The warped images (GDAL's thin plate spline of the same control points, rasterio's GDAL 3.12 against the `arosics-ref` one) differ by 1e-3 at most in the float pairs (float32 rounding), by 1 in the uint16 pair, and by up to 6 in 0.01% of the cells of the 8-bit image, over the pixels with data inside the 8 pixel border; the valid cells are the same.

**AROSICS 1.14.0 puts RANSAC's flags on the wrong points.** Without `arosics_compat` (Zeit's default), the RANSAC flags of four pairs differ from AROSICS' (`local_patches` 8 points, `local_odd` 7, `local_ws128_fine` 26, `local_2048` 24; none in `local_smooth`, `local_margin_u16` and the natural image, where the reliability and similarity filters flagged nothing before it). Tracing AROSICS' `_RANSAC_outlier_detection` shows why: when the first two filters have removed points, the flags of RANSAC (one for each point it got, from 0) are assigned by `inGDF['outliers'] = outliers` to a table indexed by the points' positions in the whole table, so pandas aligns them by label and the k-th flag lands on the row labelled k, not on the k-th remaining point. The count flagged is right and the points are not. Zeit's default flags the points RANSAC found; `arosics_compat=True` reproduces AROSICS' assignment, to compare with it.

**Timings** (seconds; AROSICS the best of 3, Zeit a warm-up and the best of 2; **the machine was not idle**: another session's process was using about a core and the load was 15-20% before the runs, so these are indicative). AROSICS: `COREG_LOCAL(...)` plus `calculate_spatial_shifts()` (reads the files, the footprints, a `COREG` for each point in a `joblib` process, the filters), `CPUs=1` and `4`; its `correct_shifts()` (GDAL's warp) took 0.02-0.13 s. Zeit: the core's tie points on arrays in memory, `n_jobs=1` and `4`, and the whole `zeit.coregister_local` of the date, which warps as well (rasterio's GDAL, one thread):

| Pair | Points | AROSICS `CPUs=1` | AROSICS `CPUs=4` | Zeit tie points, 1 thread | Zeit tie points, 4 threads | `coregister_local`, 1 thread | `coregister_local`, 4 threads |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `local_smooth` | 30 | 2.10 | 1.97 | 0.250 | 0.095 | 0.366 | 0.216 |
| `local_patches` | 56 | 1.77 | 1.42 | 0.389 | 0.129 | 0.517 | 0.263 |
| `local_margin_u16` | 19 | 0.77 | 0.69 | 0.139 | 0.046 | 0.203 | 0.118 |
| `local_odd` | 88 | 1.80 | 1.64 | 0.185 | 0.068 | 0.259 | 0.151 |
| `local_ws128_fine` | 165 | 1.99 | 1.55 | 0.326 | 0.104 | 0.424 | 0.200 |
| `local_2048` | 121 | 5.25 | 4.24 | 1.023 | 0.351 | 1.419 | 0.757 |
| `natural_camera_local` | 81 | 1.82 | 1.64 | 0.151 | 0.063 | 0.184 | 0.094 |

The tie points are 4.5 to 12 times faster in Zeit on one thread against AROSICS on one CPU and 11 to 26 times on 4 threads against 4 CPUs (the window's FFTs and similarities cost the same in both; AROSICS also builds a `COREG` object with its footprints for each point and starts a pool of processes, and its 4 CPUs gain 6 to 22%, where the threads of the core gain a factor of 2.4 to 3.1 at 4). The warp of Zeit's `coregister_local` is the rest (0.05 to 0.4 s).

---

### EOFs and lagged correlation

`zeit.eof` against **xeofs 3.0.4** (MIT) and **eofs 2.0.0** (GPL-3.0), and `zeit.lagged_correlation` and `zeit.fdr` against **xarray 2026.9** (`xr.corr` of the series with the driver shifted by each lag), **scipy 1.18** (`pearsonr`, `spearmanr`, the Student t distribution, `false_discovery_control`) and **statsmodels 0.15** (`fdrcorrection`). The data are a synthetic monthly cube with three known modes (a dipole, a monopole and a checker with periods of 29, 47 and 61 months; EPSG:3035, and a geographic one with cos(latitude) weights), a synthetic 16-day cube whose pixels follow a monthly driver at lags of 0 to 3 months, and the real cube of the [EOF tutorial](../tutorials/eof.md): 25 years of 16-day EVI, 575 dates, 677 x 680 pixels at 250 m (EPSG:3035, 77.6 % of the monthly values valid), averaged to 300 months (the driver of the correlation: the mean of a 120 x 120 pixel block of the cube).

| Workload | Original | Time | Zeit, 1 thread | Zeit, 8 threads | Speedup (1 / 8) |
|:---|:---|---:|---:|---:|:---:|
| EOF, exact: 120 months x 99,856 px | eofs (full SVD) | 0.944 s | 0.169 s | 0.108 s | 6× / 9× |
| | xeofs (`solver="full"`) | 1.19 s | | | 7× / 11× |
| EOF, exact: 240 months x 499,849 px | eofs | 11.7 s | 2.58 s | 1.32 s | 5× / 9× |
| | xeofs (`solver="full"`) | 14.7 s | | | 6× / 11× |
| EOF, exact: 300 months x 361,000 px kept (EVI) | eofs | 8.83 s | 3.25 s | 1.89 s | 3× / 5× |
| | xeofs (`solver="full"`) | 11.3 s | | | 3× / 6× |
| EOF, randomized: 120 months x 99,856 px | xeofs (default, randomized) | 0.618 s | 0.365 s | 0.252 s | 1.7× / 2.4× |
| EOF, randomized: 240 months x 499,849 px | xeofs (default) | 6.89 s | 5.91 s | 3.04 s | 1.2× / 2.3× |
| EOF, randomized: 300 months x 361,000 px kept (EVI) | xeofs (default) | 6.25 s | 5.15 s | 2.87 s | 1.2× / 2.2× |
| Lagged correlation, 7 lags: 575 dates x 99,856 px | `xr.corr` per lag (r only) | 7.15 s | 2.00 s | 0.660 s | 4× / 11× |
| | `xr.corr`, the pairs and scipy's t p-values | 7.32 s | 1.34 s | 0.510 s | 5× / 14× |
| Lagged correlation, 7 lags: 300 months x 460,360 px (EVI) | `xr.corr` per lag (r only) | 31.5 s | 7.17 s | 2.29 s | 4× / 14× |
| | `xr.corr`, the pairs and scipy's t p-values | 31.9 s | 4.82 s | 1.72 s | 7× / 19× |
| Pearson, 2000 pixels x 7 lags (EVI) | `scipy.stats.pearsonr` loop | 1.67 s | 0.024 s | 0.010 s | 71× / 160× |
| Spearman, 2000 pixels x 7 lags (EVI) | `scipy.stats.spearmanr` loop | 2.29 s | 0.144 s | 0.036 s | 16× / 64× |

The first line of each pair gives Zeit's times; the second reuses them against the second original. Zeit's lagged correlation rows with the p-values use `effective_n=False`, the rows with r only the default.

**How they were checked.** Every number below is asserted by `benchmarks/vs_originals/eof.py` and `correlation.py`, which stop with an error otherwise.

| | Against | Agreement |
|:---|:---|:---|
| Monthly anomalies | xarray `groupby("time.month")` | identical (max difference 0), also on the EVI cube |
| EOF, explained variance of 10 modes | eofs, xeofs (exact) | 1e-14 absolute (3e-15 synthetic, 8e-15 EVI) |
| EOF maps and PCs | eofs, xeofs (exact) | 1 - \|cos\| below 4e-14 over the 10 modes; eofs' scaled maps and PCs to 2e-13 and 2e-11 |
| North's errors, `north_n="dates"` | eofs `northTest` | 2e-14 relative |
| Varimax of 2 and 3 modes, with Kaiser's normalization | xeofs `EOFRotator` | rotated variance 3e-15, maps 1 - \|cos\| 7e-15 |
| cos(latitude) weights | eofs (`weights=sqrt(coslat)`), xeofs (`use_coslat=True`) | variance 1e-15, maps 1e-16 in the weighted space |
| Known modes put in | the synthetic truth | \|cos\| of the PCs 0.9998 to 1, of the EOFs above 0.998 |
| Lagged correlation r and pairs, best lag | `xr.corr` | r identical in float32, no pair or best lag differs (99,856 and 460,360 pixels, 7 lags) |
| r in float64, p with `effective_n=False` | `xr.corr`, scipy's t | 3e-16, and 2e-13 |
| Sample of 1500 pixels x 7 lags | `pearsonr`, `spearmanr` | r 1e-15, p 2e-13 |
| Effective n and its p-value | numpy (Bretherton et al. 1999), scipy's t with non-integer degrees of freedom | 2e-15 and 1e-12 relative |
| False discovery rate | `scipy.stats.false_discovery_control`, statsmodels | q 2e-16; the same pixels significant |

!!! warning "What is not the same work"
    - **The anomalies.** The references receive the matrix Zeit decomposes (its kept pixels and dates, each column centred over its valid values, the gaps 0), because they cannot handle gaps. Their time is the decomposition and the extraction of 10 modes; Zeit's is the whole call (the anomalies, the filtering of pixels and dates, the weights, the maps), so the speedups are conservative. eofs always computes the full SVD; xeofs' default solver is randomized (scikit-learn's), and with `solver="full"` it needs `solver_kwargs={"full_matrices": False}` or it allocates an N x N matrix. The references ran with 8 BLAS threads.
    - **The randomized solver.** On a spectrum that decays slowly, like this EVI cube's, Zeit's randomized solver with 2 power passes is exact for mode 1 (7e-8 in the variance) but every mode is within 7e-4 of the exact one (mode 6: 7e-4); with 4 passes the worst is 3e-4, with 8 passes 2e-5. xeofs' default is closer (1.9e-5). Zeit's `solver="auto"` therefore takes the exact one up to 1000 dates (on this cube also the faster one), and its randomized default is 4 passes.
    - **Conventions.** eofs' and xeofs' maps are those of the weighted data, Zeit's `units` maps have the weights taken out (data units per standard deviation of the PC); with equal weights Zeit's maps and PCs are eofs' `eofs(eofscaling=2)` and `pcs(pcscaling=1)`. Signs are arbitrary in the references; Zeit's rule makes the PC correlate positively with the mean anomaly. xeofs' rotated PCs carry the variance, Zeit's have unit variance. Zeit's weights have mean 1, eofs' are sqrt(cos(latitude)) as given, so the eigenvalues differ by that constant and the ratios do not. Zeit leaves a month NaN for a pixel with fewer than 2 values of that calendar month (`min_per_month`), xarray does not; the script applies the same rule.
    - **The correlation.** `xr.corr` gives r only; the second reference adds the pairs and the p-values of independent pairs, and still has neither the effective sample size, the Sidak adjustment of the lags nor the false discovery rate that Zeit's call returns. The 2000-pixel loops are given the anomalies; Zeit's call starts from the 16-day or monthly cube.

### iMAD, radcal and the omnibus test vs Canty

`zeit.imad`, `zeit.radcal` and `zeit.omnibus` against Mort Canty's `iMad.py`, `iMadmap.py`, `radcal.py` and `sar_seqQ.py` (CRC5Docker, MIT licence, the code of the book *Image Analysis, Classification and Change Detection in Remote Sensing*). The scripts were **run as black boxes** (`benchmarks/vs_originals/canty_run.py`, which only lets them run on a current numpy and on Windows); Zeit's methods were written from the papers and their outputs compared. Times are wall-clock of the whole run, Canty's own reading and writing of files included, 4 threads for both (`OMP_NUM_THREADS=4` for Canty); Zeit's are the best of 2 or 3 calls from files (iMAD, radcal) or from an array (omnibus), the fit on every pixel.

| Workload | Original | Time | Zeit (4 threads) | Speedup |
|:---|:---|---:|---:|:---:|
| iMAD + map + radcal, 1000 x 1000 px x 6 bands, 10 % changed (synthetic) | iMad + iMadmap + radcal | 11.5 s | 2.12 s | 5x |
| iMAD + map + radcal, 1000 x 1000 px x 6 bands, 40 % changed (synthetic) | iMad + iMadmap + radcal | 11.1 s | 2.19 s | 5x |
| iMAD + map + radcal, Landsat 2021-07-16 and 2022-07-27, 1690 x 1675 px x 6 bands (Rondonia) | iMad + iMadmap + radcal | 30.0 s | 7.97 s | 4x |
| Omnibus, 500 x 500 px x 12 dates x VV+VH (synthetic) | `sar_seqQ.py` | 17.5 s | 0.102 s | 172x |
| Omnibus, 300 x 300 px x 46 dates x VV+VH (Sentinel-1 RTC, Rondonia) | `sar_seqQ.py` | 41.5 s | 0.184 s | 226x |

Zeit's iMAD with the default sample of 1,000,000 pixels takes 1.0 s (synthetic, 1000 x 1000) and 1.2 s (Landsat) for the fit and the output of every pixel. The omnibus test of 12 dates of 2000 x 2000 pixels takes 0.79 s; `sar_seqQ.py` keeps a `k x k x pixels` array of float64 on disk, 5 GB for that size (and 46 dates would need 2.7 GB for 400 x 400 pixels), so it was not run there.

**Data.** Synthetic iMAD pair: five land covers with spatial grain, date 2 seen with a gain and an offset per band and noise of the same size, square blocks of changed cover (`change_data.py`). Real pair: the dry seasons of 2021 and 2022 of the Landsat stack of the BR-364 frontier (`CCDC_Stack_Rondonia.tif`: 16 July 2021 and 27 July 2022, six bands, raw digital numbers, more than 98 % clear). Synthetic series: gamma speckle of 4.4 looks and three blocks with known changes (a darkening, a bright flood that goes back, VV up with VH down). Real series: the RTC gamma0 (linear VV and VH, 10 m) of Planetary Computer's `sentinel-1-rtc` over 22 km of Rondonia (box -63.30..-63.10, -9.90..-9.70), relative orbit 83 descending, 46 dates from 2021-06-06 to 2022-06-19, with the equivalent number of looks estimated on the most homogeneous 15 x 15 block of intact forest (VV 6.49, VH 6.72: 6.5 used by both sides, since RTC resampling raises it above 4.4). `sar_seqQ.py` was given the central 300 x 300 pixels.

**How they were checked.** Asserted by `imad.py` and `omnibus.py`.

| | Synthetic 10 % / 40 % | Landsat pair |
|:---|:---|:---|
| Canonical correlations of the last iteration (`standardize="weighted"`, `tol=1e-3`) | 6e-6 / 6e-6 apart | 4.8e-6 apart |
| Iterations | 14 for Zeit and Canty | 20 |
| MAD variates (his band `N + 1 - i` is our `MADi`) | \|r\| 1.0000000, standard deviation ratio 1.00000-1.00001 | \|r\| 1.0000000, ratio 1.00001-1.00002 |
| Chi-square | ratio within 0.993-1.008 / 0.998-1.003 | 0.99996-1.00012, r 1.000000000 |
| Change map at 0.01 (`iMadmap.py`) | 99.985 % / 99.996 % of the pixels agree; the others have \|p - 0.01\| below 5e-5 | 99.9995 % (14 pixels, \|p - 0.01\| below 3e-6) |
| Normalization: slopes | within 1.1e-3 of Canty's | within 6e-3 (his own three runs span up to 6e-3) |
| Normalized images | r above 0.999999, mean difference below 0.04 % of the range | r above 0.999999, below 0.16 % |

| | Omnibus, synthetic | Omnibus, Sentinel-1 RTC |
|:---|:---|:---|
| Date of the first change, of the last, number of changes (`"improved"`) | identical in 100 % of the pixels | identical in 100 % of the pixels (65 % of them changed at 0.01) |
| Change at each date (`bmap`) | 99.998 % | 99.91 % |
| Direction where both found a change | 99.79 % | 97.3 % |
| Same, with `approximation="chi2"` (first / last / count) | 98.8 / 98.6 / 98.8 % | 92.4 / 88.3 / 87.6 % |

!!! note "What the black-box runs settled"
    - **The standardization of iMAD.** Canty's script divides the MAD variates by `sqrt(2 (1 - rho))` (Canty and Nielsen 2008), not by their unweighted standard deviation over all the pixels (Nielsen 2007): the correlations of every iteration agree with `standardize="weighted"` (to 5e-7 at iteration 2 and 9e-6 at iteration 10 on the synthetic pair) and not with `"all"`. This standardization over-flags where nothing changed (the weights shrink the variance it estimates): 15 to 30 % of the pixels at 0.01 on simulated no-change data, in Zeit and in the script alike; `"all"` keeps 1 % there.
    - **The stopping rule.** Canty's script stops when the largest change of a canonical correlation is below 1e-3 (it ran 14 iterations where Zeit's changes were 1.03e-3 and then 6.7e-4); Zeit's `tol` defaults to the same. At 1e-6 the weighted iteration does not converge in 50 iterations.
    - **The order and sign of the MAD variates.** Canty's band 1 is the pair of the largest canonical correlation; Zeit's `MAD1` is the pair of the smallest (largest variance, as Nielsen 2007). Signs are arbitrary. The scale is the same, and the covariance he reports uses `1 / (W - 1)`, which does not move the correlations.
    - **The `iMadmap.py` map** is the MAD variates of the pixels whose chi-square tail `p` is below the significance, and 0 elsewhere: Zeit's `change` band is the same set.
    - **The hold-out of `radcal.py`** is random (its fits move by up to 6e-3 in the slope between runs on the same input) and Zeit's is every third invariant pixel in raster order, so the fits agree to the sampling error, not exactly; Canty's split is 2/3 and 1/3, as Zeit's.
    - **The omnibus test.** `sar_seqQ.py` reads a two-band file per date as the diagonal dual-polarization case (VV, VH in linear intensity, the equivalent number of looks as an argument), uses the **improved** p-values of Conradsen et al. (2024), not the chi-square: Zeit's `approximation="improved"` reproduces its maps to the pixel, `"chi2"` does not. Its `smap` and `cmap` hold the 0-based index of the first image after the change (0: no change; Zeit's decimal year of that image), `fmap` the number of changes, `bmap` one band per interval (image `j + 1` is band `j`) with 1, 2, 3 for brightening, darkening and indefinite, as Zeit's `per_date`. When the omnibus test rejects but no single date does, both stop (no change). Zeit's direction takes the difference to the mean of the images since the last change; it equals Canty's in 99.8 % of 5,286 changes of the synthetic series (the other 11 are not explained by the other references tried: the previous image, the mean of all earlier images, the mean after the change), and 97.3 % on the real series. The greatest change and the median filter have no counterpart in his script.
    - **What is not the same work.** Canty's times include starting Python and reading the files; the IPython cluster that `sar_seqQ.py` tries to find is not there (it falls back to one process, and loses a second or two looking). Zeit's iMAD times include reading the two files as well; its omnibus time is from an array in memory.

---

### Spatiotemporal fusion (STARFM and ESTARFM)

[`fuse_starfm`](../api/preprocessing.md#fuse_starfm) and [`fuse_estarfm`](../api/preprocessing.md#fuse_estarfm) are written from the papers (Gao et al. 2006; Zhu et al. 2010), with a naive per-pixel implementation of the formulas as the oracle of the unit tests. Their outputs are compared with the programs of the authors, as **black boxes** (outputs only, nothing of their code read):

* **ESTARFM**: Xiaolin Zhu's Python program. It has **no licence** ("Copyright belongs to Xiaolin Zhu"): it was run locally from its own folder in a separate conda environment (`estarfm-ref`: gdal, numpy, scikit-learn, statsmodels, idlwrap), its pop-up dialogs answered from outside (`benchmarks/vs_originals/fusion_estarfm_ref.py`), and neither it nor its bundled test data are in this repository.
* **STARFM**: Feng Gao's program (USDA Agricultural Research Service, v1.2.2) is in the public domain ("Unconditional Release"; CC0 1.0 on data.gov), but the ARS page gives it only through a registration form (name, e-mail, affiliation), which was not filled in on anyone's behalf. So it was **not run**; the reference is `zeit.starfm`, FORCE's variant adopted from the ARS program, on the same inputs. The defaults that depend on Gao's program (`classes`, the uncertainties, the filter and the weights' form) follow the paper and its restatements and could not be checked against it.

**Zhu's bundled test data** (400 x 400 pixels, green, red and NIR of Landsat TM and MODIS resampled to 30 m on 2001-05-24, 07-11 and 08-12 at the BOREAS site; the 07-11 image is predicted from the other two, `radius = 750 m` = 25 pixels, `classes = 4`):

| | Green | Red | NIR |
|:---|---:|---:|---:|
| Values of Zeit within 1 DN of Zhu's (the 25-pixel border excluded) | 96.5% | 96.4% | 96.2% |
| RMSE of Zeit against the observed Landsat of 07-11 | 0.0053 | 0.0048 | 0.0131 |
| RMSE of Zhu's program against the observed Landsat of 07-11 | 0.0054 | 0.0048 | 0.0125 |

The NDVI RMSE against the observation is 0.0426 for both and the bias -0.0043 (Zeit) and -0.0045 (Zhu).

**What was found by comparing outputs.** The rules of the paper alone (a regression of the window, significant at 5%) give, on these data, an NIR error 1.6 times Zhu's. Outputs of the program on constructed inputs showed what its conversion coefficient does: it is regressed only where the coarse reflectance of the similar pixels changed between the two pairs by more than 0.02 (200 DN) on average, a negative slope is not used, and elsewhere it is 1; Zeit's `v_min_change=0.02` and `v_allow_negative=False` are that rule, and with it 96% of the values of each band are within 1 DN of Zhu's. The rest are pixels with five similar pixels or fewer, where the program applies no coarse change at all in some bands (a coefficient of 0) and Zeit, as the paper, uses 1: the two are equally far from the truth on these data (NIR RMSE 0.0131 against 0.0125), and Zeit does not copy it. Choosing the similar pixels from the window's standard deviation (`sigma="window"`) instead of the image's moves agreement to 9-44%: the program's threshold is the image's.

**STARFM on the same data**, against the observed image and `zeit.starfm` (FORCE's variant of the ARS program, the coarse series on the fine grid, uncertainties 0.002, `nclass` = `classes`). RMSE of the reflectance (green, red, NIR) and of the NDVI:

| | `classes` | Green | Red | NIR | NDVI |
|:---|---:|---:|---:|---:|---:|
| `fuse_starfm` | 40 | 0.0039 | 0.0042 | 0.0165 | 0.0413 |
| `zeit.starfm` (FORCE) | 40 | 0.0039 | 0.0042 | 0.0161 | 0.0477 |
| `fuse_starfm` | 4 | 0.0038 | 0.0045 | 0.0195 | 0.0417 |
| `zeit.starfm` (FORCE) | 4 | 0.0038 | 0.0043 | 0.0170 | 0.0468 |

They are as close to the observation as each other, and they do not give the same values: 1-10% of the values of `fuse_starfm` are within 1 DN of FORCE's with the default options (27%, 18% and 5% with the logarithmic weights, the closest option of those tried: `filter`, `sigma`, `weighting`, `pure`, the uncertainties), because the candidate rule and the weights are not the same programs. This agreement is not a check of Zeit's STARFM against Gao's program, which was not run.

**The synthetic series of the unit test** (128 x 128, six fine dates, 46 coarse 8-day dates, a sensor offset and noise in the coarse series; day 152 predicted from days 88 and 208, `radius = 300 m`): the values of Zeit are within 1 DN of Zhu's for 98.8%, 96.7% and 98.4% of the pixels (green, red, NIR) and the RMSE against the truth is the same to the fourth decimal (0.0036, 0.0028, 0.0029) for both.

**Real data, leave one date out.** Landsat 8 and 9 (Collection 2 Level 2, QA_PIXEL masked) and MODIS NBAR (MCD43A4, `modis-43A4-061`, mandatory quality 0 and 1) of 2023 over 15 x 15 km (500 x 500 Landsat pixels) at two sites, from the Planetary Computer (`fusion_real.py`). Every Landsat date with 80% of its pixels clear is predicted from the others (`exclude_dates=[date]`) and compared with its observation (`fusion_loo.py`): RMSE of the reflectance bands and of the NDVI, and the NDVI bias, averaged over the dates; the baselines are the nearest Landsat date, the linear interpolation in time between the two bracketing Landsat dates and the MODIS image resampled to the Landsat grid. Landsat 8 and 9 together revisit every eight days, so the dates are 8 days from their nearest neighbours in the dry season: a hard case for fusion, since the linear interpolation is hard to beat over eight days.

**Western Bahia, Brazil (12.1 S 45.8 W): mechanised agriculture, large fields.**

| Method | Green RMSE | Red RMSE | NIR RMSE | NDVI RMSE | NDVI bias | NDVI r | s per date | Dates |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| nearest Landsat date | 0.0139 | 0.0196 | 0.0294 | 0.0548 | 0.0040 | 0.957 |  | 25 |
| MODIS resampled | 0.0281 | 0.0388 | 0.0485 | 0.1203 | -0.0244 | 0.793 |  | 25 |
| `fuse_starfm` (defaults) | 0.0130 | 0.0179 | 0.0278 | 0.0522 | -0.0001 | 0.960 | 3.6 | 25 |
| `fuse_starfm`, `classes=4` | 0.0144 | 0.0205 | 0.0295 | 0.0633 | -0.0084 | 0.945 | 5.5 | 25 |
| `fuse_starfm`, `filter="either"` | 0.0129 | 0.0179 | 0.0277 | 0.0517 | 0.0002 | 0.961 | 3.6 | 25 |
| `fuse_starfm`, `weighting="log"` | 0.0128 | 0.0174 | 0.0273 | 0.0490 | 0.0001 | 0.965 | 4.1 | 25 |
| `fuse_estarfm` (defaults) | 0.0132 | 0.0179 | 0.0284 | 0.0515 | -0.0000 | 0.961 | 9.1 | 25 |
| `fuse_estarfm`, `v_min_change=1` (coefficient 1) | 0.0132 | 0.0176 | 0.0282 | 0.0497 | 0.0009 | 0.964 | 9.1 | 25 |
| `fuse_estarfm`, `v_max=2` | 0.0132 | 0.0179 | 0.0282 | 0.0506 | 0.0001 | 0.962 | 9.1 | 25 |
| `fuse_estarfm`, `classes=8` | 0.0133 | 0.0181 | 0.0288 | 0.0525 | -0.0000 | 0.959 | 7.2 | 25 |
| linear interpolation in time | 0.0112 | 0.0150 | 0.0229 | 0.0372 | 0.0023 | 0.980 |  | 23 |

**Goias, Brazil (16.0 S 47.9 W): smallholder fields, pasture and cerrado remnants.**

| Method | Green RMSE | Red RMSE | NIR RMSE | NDVI RMSE | NDVI bias | NDVI r | s per date | Dates |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| nearest Landsat date | 0.0075 | 0.0121 | 0.0224 | 0.0488 | 0.0032 | 0.934 |  | 22 |
| MODIS resampled | 0.0196 | 0.0263 | 0.0471 | 0.1136 | -0.0312 | 0.712 |  | 22 |
| `fuse_starfm` (defaults) | 0.0073 | 0.0108 | 0.0221 | 0.0442 | -0.0000 | 0.955 | 3.9 | 22 |
| `fuse_starfm`, `classes=4` | 0.0081 | 0.0125 | 0.0246 | 0.0566 | -0.0110 | 0.936 | 5.9 | 22 |
| `fuse_starfm`, `filter="either"` | 0.0073 | 0.0107 | 0.0219 | 0.0436 | 0.0001 | 0.956 | 3.9 | 22 |
| `fuse_starfm`, `weighting="log"` | 0.0075 | 0.0107 | 0.0221 | 0.0428 | 0.0005 | 0.958 | 4.7 | 22 |
| `fuse_estarfm` (defaults) | 0.0078 | 0.0113 | 0.0215 | 0.0418 | 0.0003 | 0.958 | 10.7 | 22 |
| `fuse_estarfm`, `v_min_change=1` (coefficient 1) | 0.0077 | 0.0110 | 0.0214 | 0.0415 | 0.0002 | 0.959 | 10.7 | 22 |
| `fuse_estarfm`, `v_max=2` | 0.0078 | 0.0112 | 0.0210 | 0.0416 | 0.0003 | 0.959 | 10.7 | 22 |
| `fuse_estarfm`, `classes=8` | 0.0079 | 0.0115 | 0.0220 | 0.0430 | 0.0003 | 0.956 | 8.2 | 22 |
| linear interpolation in time | 0.0061 | 0.0095 | 0.0168 | 0.0343 | 0.0034 | 0.955 |  | 20 |

(The row of the linear interpolation has fewer dates: those with a Landsat date on each side.) Fusion is as good as the nearest Landsat date or better, and ESTARFM is better than STARFM at the second site; the linear interpolation in time, which has the advantage of two clear Landsat images eight days apart, is better than both. Where it stops being a good idea, that is, with the two nearest Landsat dates on each side of the date left out too (the nearest pair 24 to 56 days away):

**Bahia, two neighbouring dates on each side left out too**

| Method | Green RMSE | Red RMSE | NIR RMSE | NDVI RMSE | NDVI bias | NDVI r | s per date | Dates |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| nearest Landsat date | 0.0196 | 0.0320 | 0.0470 | 0.1188 | 0.0052 | 0.836 |  | 25 |
| MODIS resampled | 0.0281 | 0.0388 | 0.0485 | 0.1203 | -0.0244 | 0.793 |  | 25 |
| `fuse_starfm` (defaults) | 0.0160 | 0.0228 | 0.0383 | 0.0780 | 0.0002 | 0.912 | 3.3 | 25 |
| `fuse_starfm`, `weighting="log"` | 0.0154 | 0.0216 | 0.0370 | 0.0721 | 0.0022 | 0.924 | 3.7 | 25 |
| `fuse_estarfm` (defaults) | 0.0155 | 0.0219 | 0.0383 | 0.0770 | 0.0023 | 0.915 | 8.9 | 25 |
| linear interpolation in time | 0.0142 | 0.0214 | 0.0341 | 0.0692 | 0.0049 | 0.932 |  | 19 |

**Goias, two neighbouring dates on each side left out too**

| Method | Green RMSE | Red RMSE | NIR RMSE | NDVI RMSE | NDVI bias | NDVI r | s per date | Dates |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| nearest Landsat date | 0.0106 | 0.0191 | 0.0427 | 0.0962 | -0.0064 | 0.853 |  | 22 |
| MODIS resampled | 0.0196 | 0.0263 | 0.0471 | 0.1136 | -0.0312 | 0.712 |  | 22 |
| `fuse_starfm` (defaults) | 0.0089 | 0.0137 | 0.0323 | 0.0628 | 0.0024 | 0.912 | 3.5 | 22 |
| `fuse_starfm`, `weighting="log"` | 0.0090 | 0.0131 | 0.0313 | 0.0593 | 0.0029 | 0.922 | 4.2 | 22 |
| `fuse_estarfm` (defaults) | 0.0092 | 0.0133 | 0.0315 | 0.0603 | 0.0019 | 0.923 | 10.6 | 22 |
| linear interpolation in time | 0.0080 | 0.0134 | 0.0275 | 0.0566 | 0.0062 | 0.940 |  | 16 |

With the nearest pair weeks away fusion cuts the NDVI error of the nearest date by a third (0.0780 and 0.0603 against 0.1188 and 0.0962 at the two sites, STARFM and ESTARFM) and comes close to the linear interpolation, which here is computed on the dates (19 and 16) that have a Landsat date on each side; it does not beat it in these data.

**Against Zhu's program on the real data.** On the three dates whose pairs and target have fewer than 1% of missing pixels (the few missing pixels are filled from their nearest valid neighbour for the program, which has to be given complete images), `fuse_estarfm` and Zhu's program are within 1 DN for 94.9% to 97.9% of the values of each band (2023-05-23, 06-08 and 06-24, Bahia, 500 x 500 pixels, `radius = 750 m`), and their RMSE against the observation is the same to four decimals (red 0.0218, 0.0097 and 0.0116).

**Time.** Zhu's program takes 75 s on its 400 x 400 test data (one process; Python loops) and 142 s per date on the 500 x 500 real areas. `fuse_estarfm` takes 12.4 s on the test data with one thread and 5.2 s with four (the three bands, two pairs, a window of 51 x 51), `fuse_starfm` 6.0 s and 2.5 s; on the real areas 9.1 s (ESTARFM) and 3.6 s (STARFM) per date with four threads. Zeit's implementation computes each date from scratch (the spectral selection of the neighbours is repeated for every date): predicting many dates of the same pairs does not share the work yet.

**Defaults.** `classes = 40` for STARFM (4 for ESTARFM), the filter `both`, direct weights, `pure="epsilon"`, bilinear resampling and `radius = 750 m` are the paper's values; on Zhu's data the STARFM options differ in NIR RMSE by less than 3% except `classes=4` (+18%) and `pure="tiers"` (+3% NIR, +7% NDVI), and on the real data `classes = 4` for STARFM raises the NDVI RMSE by 21% and 28% at the two sites (0.0633 against 0.0522 and 0.0566 against 0.0442), `filter="either"` changes it by less than 2%, and the logarithmic weights lower it by 6% and 3% (0.0490 and 0.0428) but raise it on Zhu's data (0.0447 against 0.0413), so the defaults stay the paper's; for ESTARFM the coefficient rule of Zhu's program, a coefficient of 1 everywhere (`v_min_change=1`), a cap of 2 (`v_max=2`) and `classes=8` are within 6% of each other in NDVI RMSE (0.0515, 0.0497, 0.0506, 0.0525 at the first site; 0.0418, 0.0415, 0.0416, 0.0430 at the second), and `v_scope="cell"` (2.5 times slower) was no better where it was tried (before the clip to 0-1 was added), so the defaults are Zhu's rule and the window. Without the clip to 0-1 the ESTARFM coefficient regressed from a few similar pixels produced negative reflectances and NDVI errors above 1 on some dates (2023-03-12 at the first site): the predictions of both methods are clipped to 0-1 (`clip=`)..

## Protocol

- **The same inputs.** Each script draws its inputs with a fixed seed, writes them to a temporary folder (CSV or raw float64), runs the original on the files from `Rscript`, and runs Zeit on the same arrays in memory.
- **The original's own timing.** Each R script (`benchmarks/vs_originals/<method>.R`) times only the call it benchmarks with `system.time` (elapsed), after reading the inputs and loading the packages, and prints it; starting R, loading the packages and reading and writing files are not counted. Each original is timed once, with its defaults otherwise, in one R process.
- **Zeit's timing.** A warm-up call, then the best of three (`best_of` in `benchmarks/vs_originals/common.py`, `time.perf_counter`), on 1 thread and on all the processors but one (`n_jobs=-1`: 19 here; the AR(1) trends, PARTS and the spatial cross-validation, timed later, on 8).
- **The check.** After timing, each script compares the outputs (the tolerances above) and stops with an error if they disagree, so no timing is recorded for a result that differs.
- **The record.** `record` in `common.py` writes one entry per method, original, workload and thread count to `benchmarks/results/vs-originals.json`, with the date and the machine, replacing an older entry of the same key.

### Machine

| | |
|:---|:---|
| Platform | Windows 11 (`Windows-11-10.0.26300-SP0`) |
| Processor | `Intel64 Family 6 Model 183 Stepping 1, GenuineIntel` (the Intel Core i5-13600K of the other benchmarks), 20 logical processors |
| R | 4.4.2, with sfdep 0.2.5, RecoverMetricsR 0.1.0, RStoolbox 1.0.2.2, sits 1.5.4, CAST 1.0.4, Rbeast 1.0.2, remotePARTS 1.0.4, blockCV 4.0.1 (with automap 1.1.20), scam 1.2.23 and survey 4.5 |
| Python | pyxccd 1.1.0, in a virtual environment of its own; xeofs 3.0.4, eofs 2.0.0, xarray 2026.9.0, scipy 1.18.1, statsmodels 0.15.0 and numpy 2.5.5, in the conda environment `eofbench` (Python 3.12), with Zeit from the repository on `PYTHONPATH`; spectral (SPy) 0.26 in the same environment |
| Date | 2026-10-24 (the AR(1) trends and PARTS: 2026-10-28; the spatial cross-validation: 2026-10-29; the transitions: 2026-11-03; ImproPhe: 2026-11-06; the resolution merge: 2026-11-07; the coregistration: 2026-11-07; the EOFs and the lagged correlation: 2026-11-16, Zeit on 1 and 8 threads; the MNF against SPy: 2026-11-20, 1 and 4 threads, a cap of 4 processors for the whole run) |

---

## Rerunning the benchmarks

From the repository root, with Zeit installed and R with the packages above:

```bash
python benchmarks/vs_originals/hotspots.py            # sides 20, 50, 100 (or give your own: ... hotspots.py 20 50)
python benchmarks/vs_originals/recovery.py
python benchmarks/vs_originals/unmix.py
python benchmarks/vs_originals/smooth_probs.py
python benchmarks/vs_originals/aoa.py
python benchmarks/vs_originals/beast.py
python benchmarks/vs_originals/parts.py               # sides 50, 100, 200; ZEIT_BENCH_THREADS=8 by default
python benchmarks/vs_originals/folds.py               # autocor knndm profile mahalanobis (CAST's MD takes 15 min)
python benchmarks/vs_originals/accuracy_survey.py     # zeit.transitions against survey (and terra)
python benchmarks/vs_originals/force_tsa.py --part stm,fold,standardize,interp,trend,cso,polar,pct --jobs 4   # FORCE's TSA, against its saved outputs
wsl -e bash -lc 'bash benchmarks/vs_originals/force_tsa_timing.sh ~/force-ref-work/tsa-bench 6'   # FORCE's compute stage on the 500 x 500 cube (also with 1); then:
python benchmarks/vs_originals/force_tsa_timing.py    # Zeit's times against it (--profile: the cost by size)
python benchmarks/vs_originals/force_noise.py         # screen_noise against FORCE's own C function (WSL, gcc), 20,000 series
wsl -e bash -lc 'NOISE=1 DEST=<folder>/SEN2A bash benchmarks/vs_originals/force_tsa.sh ~/force-ref-work/noise-sen2a 6'   # and SENSOR=LND08 (workdir and DEST of its own), then:
python benchmarks/vs_originals/force_tsa.py --part noise --jobs 8 --noise-ref <folder>   # the filter in the chain against force-higher-level
python benchmarks/vs_originals/force_noise_timing.py --cube <npz> --compute <compute.tsv>   # the filter's time (force_tsa_timing.sh ... baseline noise_on, then --extract in WSL)
python benchmarks/vs_originals/tasseled.py            # RStoolbox 1.0.2.2, against zeit.tasseled_cap
python benchmarks/vs_originals/fusion.py A               # zeit.fuse_estarfm against Zhu's program (black box, conda env estarfm-ref), synthetic series
python benchmarks/vs_originals/fusion.py B               # the same on Zhu's bundled test data (not in this repository), and fuse_starfm against zeit.starfm
python benchmarks/vs_originals/fusion_real.py bahia      # Landsat 8/9 and MODIS NBAR of a 15 km area from the Planetary Computer (or goias), then:
python benchmarks/vs_originals/fusion_loo.py bahia --zhu 3   # leave one date out, against the baselines and Zhu's program
python benchmarks/vs_originals/mnf.py --threads 4         # SPy 0.26 (conda env eofbench: pip install spectral), against zeit.mnf; --threads 1; --enmap path; --rss-only
wsl -e bash -lc 'bash benchmarks/vs_originals/force_improphe_l2fix.sh'                      # once: the build of FORCE that L2IMP needs (one core)
wsl -e bash -lc 'bash benchmarks/vs_originals/force_improphe.sh ~/force-ref-work/imp-ref 6'  # CFIMP and L2IMP, each with OpenBLAS (A) and GSL's CBLAS (B); then:
python benchmarks/vs_originals/force_improphe.py --part cf,l2                              # zeit.improphe against both (--data: another cube)
wsl -e bash -lc 'bash benchmarks/vs_originals/force_improphe_timing.sh ~/force-ref-work/imp-bench 1'   # and with 6; then:
python benchmarks/vs_originals/force_improphe_timing.py                                    # Zeit's times against FORCE's compute stage
wsl -e bash -lc 'bash benchmarks/vs_originals/force_resmerge/make_harness.sh'                  # FORCE's resolution merge, verbatim, on GSL 2.7 (static); then:
python benchmarks/vs_originals/force_resmerge.py --size 500   # zeit.sentinel2_resmerge against it, and the times
wsl -e bash -lc 'bash benchmarks/vs_originals/force_parallax/make_harness.sh'                  # FORCE's cloud_parallax and buffer_, verbatim; then:
python benchmarks/vs_originals/force_parallax.py --size 512 --big 2048   # zeit.parallax_clouds and zeit.buffer_mask against it, and the times
wsl -e bash -lc 'bash benchmarks/vs_originals/force_radtran/make_harness.sh'                  # FORCE's radiative transfer (radtran-ll.c, table-ll.c, sun-cl.c as they are, for the sun position's reference); then:
python benchmarks/vs_originals/force_radtran.py   # zeit_core::radtran against it, bit for bit
wsl -e bash -lc 'bash benchmarks/vs_originals/force_gas/make_harness.sh'                  # FORCE's gas-ll.c as it is, on GSL 2.7 (static); then:
python benchmarks/vs_originals/force_gas.py   # zeit_core::gas against it, bit for bit, one OpenMP thread
wsl -e bash -lc 'bash benchmarks/vs_originals/force_aod/make_harness.sh'                  # FORCE's aod-ll.c as it is, on GSL 2.7 (static) and GDAL 3.9.3; then:
python benchmarks/vs_originals/force_aod.py   # zeit_core::aod against it, bit for bit, one OpenMP thread
wsl -e bash -lc 'bash benchmarks/vs_originals/force_topo/make_harness.sh'                 # FORCE's topo-ll.c as it is; then:
python benchmarks/vs_originals/force_topo.py  # zeit_core::topo against it, bit for bit, one OpenMP thread
wsl -e bash -lc 'bash benchmarks/vs_originals/force_atmo/make_harness.sh'                 # FORCE's atc-ll.c and sunview-ll.c as they are, atmo-ll.c's functions verbatim; then:
python benchmarks/vs_originals/force_atmo.py  # zeit_core::atc, sunview and atmo against it, bit for bit, one OpenMP thread
wsl -e bash -lc 'bash benchmarks/vs_originals/force_l2/make_harness.sh'                   # FORCE's radiometric_correction as it is (the objects of force-l2ps), on GSL 2.7 (static) and GDAL 3.9.3; then:
python benchmarks/vs_originals/force_l2.py    # zeit_core::l2 against it, bit for bit, one OpenMP thread
wsl -e bash -lc 'bash benchmarks/vs_originals/force_l1/make_harness.sh'                    # FORCE's parse_metadata, bounds_level1 and convert_level1 (the objects of force-l2ps): l1_harness (S2) and l1_landsat_harness; then:
python benchmarks/vs_originals/force_l1_landsat.py   # zeit_core::landsat_l1 against it, bit for bit, one OpenMP thread (force_l1.py: the Sentinel-2 side, with the granule files fetched from the public bucket)
python benchmarks/vs_originals/force_l2ps_landsat.py   # zeit_core::l2scene on synthetic Landsat scenes against force-l2ps, bit for bit (--no-brdf: DO_BRDF = FALSE; --reuse: keep FORCE's runs)
python benchmarks/vs_originals/level2_cirrus.py        # the cirrus of zeit.level2 against force-l2ps, pixel by pixel (--scenes L8,S2; --reuse: keep FORCE's runs)
python benchmarks/vs_originals/topocorr.py            # gdaldem (GDAL_BIN) and terra/RStoolbox 1.0.2.2, against zeit.topographic_correction
python benchmarks/vs_originals/eof.py                 # xeofs 3.0.4 and eofs 2.0.0 (conda env eofbench, 8 BLAS threads); --no-real, --no-timing, --sizes 120x316x316
python benchmarks/vs_originals/correlation.py         # xarray, scipy and statsmodels (the same env); the real cube is the 16-day EVI series (ZEIT_BENCH_EVI)
python benchmarks/vs_originals/arosics.py            # AROSICS 1.14.0 (conda env arosics-ref; AROSICS_ENV=...), against zeit.coregister
python benchmarks/vs_originals/arosics.py local run 1   # COREG_LOCAL with CPUs=1 and with 4 (`local run 4`), then zeit.coregister_local against both:
python benchmarks/vs_originals/arosics.py local compare
python benchmarks/vs_originals/polar.py               # PolarMetrics 0.1.0 (R package from GitHub: R CMD INSTALL), against zeit.polar_metrics
# iMAD, radcal and the omnibus test against Canty's scripts (CRC5Docker, MIT; run as black boxes by canty_run.py):
CANTY_PYTHON=path/to/env/python CANTY_SRC=path/to/CRC5Docker/src python benchmarks/vs_originals/imad.py        # [synthetic|landsat]
CANTY_PYTHON=path/to/env/python CANTY_SRC=path/to/CRC5Docker/src python benchmarks/vs_originals/omnibus.py     # [synthetic|real|speed]
python benchmarks/vs_originals/ewmacd.py "path/to/EWMACD v1.3.0.r"   # Brooks' script, not distributed
PYXCCD_PYTHON=path/to/pyxccd-env/python python benchmarks/vs_originals/sccd.py CCDC_Stack_Rondonia.tif CCDC_Stack_Rondonia_Dates.csv
```

The scripts look for `Rscript` at `C:\Program Files\R\R-4.4.2\bin\Rscript.exe` on Windows and on the `PATH` elsewhere; set the `RSCRIPT` environment variable to use another. Brooks' script is in `EWMACD v1.3.0.7z` at [VTechWorks](https://vtechworks.lib.vt.edu/items/version/7). `hotspots.py` runs sfdep with 199 permutations only up to 20 × 20 cells (the 50 × 50 run above took sfdep 13 minutes), and with 9 on every grid. Each script prints its rows as it records them; the chart above is redrawn from the JSON by `python docs/scripts/make_vs_originals_chart.py`.

!!! note "What is not here"
    These are the benchmarks of the Zeit library. Janus, the desktop application built on it, runs the same core; the comparison of its tools with the originals is kept with Janus, not on this page. The earlier ports (LandTrendr, CCDC, BFAST, TWDTW, SOM, the deep learning models...) are compared in [Performance](performance.md) and [Fidelity](fidelity.md).
