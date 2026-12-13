//! Bayesian smoothing of classification probabilities.
//!
//! An implementation of the method of Camara et al. (2024, Remote Sensing
//! 16(23):4572), written from the paper's and the sits book's description of the
//! model, without third-party code. Each class' probability is taken to logits,
//! `x = ln(p / (1 - p))`, one class at a time. The logit of the truth is
//! `N(m, s2)`, with `m` and `s2` the mean and variance of the logits of the
//! `neigh_fraction` highest ones of the class in the pixel's square window
//! (so that a pixel at the edge of a class is not blurred by the other side), and
//! the observed logit is `N(truth, smoothness)`. The posterior mean is
//! `(s2 * x + smoothness * m) / (s2 + smoothness)`, taken back by the logistic
//! function. The classes are not renormalized.
//!
//! Choices the description leaves open (see [`Options`]), decided by comparing
//! the outputs with those of the R package bayesEO on a synthetic cube
//! (tests/bayes_smooth_ref.rs) and with the outputs of sits 1.5.4 (the fixture
//! tests/data/smooth_probs_sits.json of the Python tests, windows 5, 7 and 9,
//! fractions 0.5, 0.3 and 1, with missing pixels): the window is mirrored at the
//! image's edges repeating the edge pixel (`-1` is `0`); the probabilities are cut at `EPS` and
//! `1 - EPS` before the logit; the variance divides by `t - 1` of the `t` logits
//! used; `t = ceil(neigh_fraction * n)` of the `n` valid pixels of the window
//! (81 * 0.5 = 40.5 gives 41), at least 2. A pixel with a NaN in any class is NaN
//! in all of them and does not count as a neighbour; a pixel alone in its window
//! keeps its values.
//!
//! Layout `(class, row, column)`, index `(k * nrows + r) * ncols + c`.

use crate::parallel;
use rayon::prelude::*;

/// How many of the window's pixels, `fraction * n`, are used as the neighbourhood.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CountRule {
    Floor,
    Round,
    Ceil,
}

/// The choices the method's description leaves open.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Probabilities are cut to `[eps, 1 - eps]` before the logit.
    pub eps: f64,
    /// The neighbourhood's variance divides by `t - 1` (else by `t`).
    pub sample_variance: bool,
    /// How `fraction * n` becomes a number of neighbours.
    pub count_rule: CountRule,
    /// Mirror the window at the edges without repeating the edge pixel (else
    /// repeating it).
    pub reflect101: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            eps: EPS,
            sample_variance: true,
            count_rule: CountRule::Ceil,
            reflect101: false,
        }
    }
}

/// The cut of probabilities before the logit.
pub const EPS: f64 = 1e-4;

/// A variance under this is zero.
const TINY: f64 = 1e-12;

/// Index `i` (possibly outside `0..n`) mirrored into `0..n`.
fn mirror(i: isize, n: usize, reflect101: bool) -> usize {
    let n = n as isize;
    if n == 1 {
        return 0;
    }
    if reflect101 {
        let period = 2 * (n - 1);
        let m = i.rem_euclid(period);
        (if m >= n { period - m } else { m }) as usize
    } else {
        let period = 2 * n;
        let m = i.rem_euclid(period);
        (if m >= n { period - 1 - m } else { m }) as usize
    }
}

/// Smooths the probabilities `probs` (class, row, column) with the default
/// [`Options`]: `smoothness` is the logit variance of each class, `window` the
/// odd side of the window, `neigh_fraction` the fraction of its pixels used.
/// NaN in any class makes a pixel NaN. At most `n_jobs` threads (`n_jobs <= 0`
/// is the default of the crate).
#[allow(clippy::too_many_arguments)]
pub fn smooth_probs(
    probs: &[f64],
    n_classes: usize,
    nrows: usize,
    ncols: usize,
    window: usize,
    smoothness: &[f64],
    neigh_fraction: f64,
    n_jobs: i32,
) -> Vec<f64> {
    smooth_probs_with(
        probs,
        n_classes,
        nrows,
        ncols,
        window,
        smoothness,
        neigh_fraction,
        n_jobs,
        &Options::default(),
    )
}

/// [`smooth_probs`] with the open choices given.
#[allow(clippy::too_many_arguments)]
pub fn smooth_probs_with(
    probs: &[f64],
    n_classes: usize,
    nrows: usize,
    ncols: usize,
    window: usize,
    smoothness: &[f64],
    neigh_fraction: f64,
    n_jobs: i32,
    opts: &Options,
) -> Vec<f64> {
    let n_pix = nrows * ncols;
    assert_eq!(
        probs.len(),
        n_classes * n_pix,
        "probs must be n_classes x nrows x ncols"
    );
    assert_eq!(smoothness.len(), n_classes, "one smoothness per class");
    if n_pix == 0 || n_classes == 0 {
        return vec![f64::NAN; probs.len()];
    }
    let half = (window / 2) as isize;

    // The logits and the pixels with every class present.
    let valid: Vec<bool> = (0..n_pix)
        .map(|i| (0..n_classes).all(|k| !probs[k * n_pix + i].is_nan()))
        .collect();
    let logits: Vec<f64> = probs
        .iter()
        .map(|&p| {
            if p.is_nan() {
                f64::NAN
            } else {
                let q = p.clamp(opts.eps, 1.0 - opts.eps);
                (q / (1.0 - q)).ln()
            }
        })
        .collect();

    // The window's mirrored rows and columns, per row and per column.
    let w = 2 * half as usize + 1;
    let row_idx: Vec<usize> = (0..nrows)
        .flat_map(|r| (-half..=half).map(move |d| mirror(r as isize + d, nrows, opts.reflect101)))
        .collect();
    let col_idx: Vec<usize> = (0..ncols)
        .flat_map(|c| (-half..=half).map(move |d| mirror(c as isize + d, ncols, opts.reflect101)))
        .collect();

    // One output row at a time, as (column, class).
    let mut by_row = vec![f64::NAN; n_pix * n_classes];
    parallel::for_each_row(
        &mut by_row,
        ncols * n_classes,
        n_jobs,
        || (Vec::<usize>::with_capacity(w * w), Vec::<f64>::with_capacity(w * w)),
        |(pos, vals), r, row| {
            for c in 0..ncols {
                let i = r * ncols + c;
                let out = &mut row[c * n_classes..(c + 1) * n_classes];
                if !valid[i] {
                    continue; // NaN already
                }
                pos.clear();
                for &rr in &row_idx[r * w..(r + 1) * w] {
                    for &cc in &col_idx[c * w..(c + 1) * w] {
                        let j = rr * ncols + cc;
                        if valid[j] {
                            pos.push(j);
                        }
                    }
                }
                let n = pos.len();
                if n <= 1 {
                    for (k, o) in out.iter_mut().enumerate() {
                        *o = probs[k * n_pix + i];
                    }
                    continue;
                }
                let t = neighbours(neigh_fraction, n, opts);
                for (k, o) in out.iter_mut().enumerate() {
                    vals.clear();
                    vals.extend(pos.iter().map(|&j| logits[k * n_pix + j]));
                    let (m, s2) = top_mean_var(vals, t, opts.sample_variance);
                    let sg = smoothness[k];
                    let x = logits[k * n_pix + i];
                    let s2 = if s2 < TINY { 0.0 } else { s2 };
                    let mu = if s2 + sg <= 0.0 {
                        x
                    } else {
                        (s2 * x + sg * m) / (s2 + sg)
                    };
                    *o = 1.0 / (1.0 + (-mu).exp());
                }
            }
        },
    );

    let mut out = vec![0.0; probs.len()];
    for i in 0..n_pix {
        for k in 0..n_classes {
            out[k * n_pix + i] = by_row[i * n_classes + k];
        }
    }
    out
}

/// The number of neighbours used out of the `n >= 2` valid pixels of a window.
fn neighbours(fraction: f64, n: usize, opts: &Options) -> usize {
    let x = fraction * n as f64;
    let t = match opts.count_rule {
        CountRule::Floor => x.floor(),
        CountRule::Round => x.round(),
        CountRule::Ceil => x.ceil(),
    } as usize;
    let least = if opts.sample_variance { 2 } else { 1 };
    t.clamp(least, n)
}

/// Mean and variance of the `t` highest of `v` (reordered). The variance divides
/// by `t - 1` if `sample`, with 0 for a single value.
fn top_mean_var(v: &mut [f64], t: usize, sample: bool) -> (f64, f64) {
    if t < v.len() {
        v.select_nth_unstable_by(t - 1, |a, b| b.total_cmp(a));
    }
    let top = &v[..t];
    let mean = top.iter().sum::<f64>() / t as f64;
    let ss: f64 = top.iter().map(|x| (x - mean) * (x - mean)).sum();
    let div = if sample { t as f64 - 1.0 } else { t as f64 };
    (mean, if div > 0.0 { ss / div } else { 0.0 })
}

/// Number of top logits `t` taken from `n >= 1` valid pixels of a segment, clamped to `1..=n`.
fn segment_neighbours(fraction: f64, n: usize, opts: &Options) -> usize {
    let x = fraction * n as f64;
    let t = match opts.count_rule {
        CountRule::Floor => x.floor(),
        CountRule::Round => x.round(),
        CountRule::Ceil => x.ceil(),
    } as usize;
    t.clamp(1, n)
}

/// Sorts `(seg_id, pixel_idx)` pairs deterministically and returns contiguous per-segment ranges.
pub(crate) fn segment_groups(pairs: &mut [(i32, usize)]) -> Vec<std::ops::Range<usize>> {
    pairs.sort_unstable();
    let mut groups = Vec::new();
    let mut start = 0;
    while start < pairs.len() {
        let seg = pairs[start].0;
        let mut end = start + 1;
        while end < pairs.len() && pairs[end].0 == seg {
            end += 1;
        }
        groups.push(start..end);
        start = end;
    }
    groups
}

/// Runs `f` over every range in `groups`, sequentially for 1 thread or on `parallel::pool`.
pub(crate) fn for_each_range<S, I, F>(groups: &[std::ops::Range<usize>], n_jobs: i32, init: I, f: F)
where
    S: Send,
    I: Fn() -> S + Sync + Send,
    F: Fn(&mut S, &std::ops::Range<usize>) + Sync + Send,
{
    if groups.is_empty() {
        return;
    }
    let threads = parallel::threads(n_jobs);
    if threads == 1 {
        let mut state = init();
        for range in groups {
            f(&mut state, range);
        }
    } else {
        parallel::pool(threads).install(|| {
            groups.par_iter().for_each_init(&init, |state, range| f(state, range));
        });
    }
}

fn group_valid_segments(
    probs: &[f64],
    segments: &[i32],
    n_classes: usize,
) -> (Vec<(i32, usize)>, Vec<std::ops::Range<usize>>) {
    let n_pixels = segments.len();
    let mut pairs: Vec<(i32, usize)> = segments
        .iter()
        .enumerate()
        .filter(|&(i, &seg)| seg >= 0 && (0..n_classes).all(|k| probs[k * n_pixels + i].is_finite()))
        .map(|(i, &seg)| (seg, i))
        .collect();
    let groups = segment_groups(&mut pairs);
    (pairs, groups)
}

fn segment_top_stats(sorted: &mut [f64], t: usize, sample_variance: bool) -> (f64, f64) {
    sorted.sort_by(|a, b| b.total_cmp(a));
    let top = &sorted[..t];
    let mean = top.iter().sum::<f64>() / t as f64;
    let var = if t >= 2 {
        let ss: f64 = top.iter().map(|&x| (x - mean) * (x - mean)).sum();
        let div = if sample_variance { (t - 1) as f64 } else { t as f64 };
        ss / div
    } else {
        0.0
    };
    (mean, var)
}

/// Segment-based Bayesian smoothing of class probabilities `(class, pixel)` with default
/// [`Options`]. Pixels with `segments[i] < 0` or any non-finite probability stay `NaN`.
pub fn smooth_segments(
    probs: &[f64],
    segments: &[i32],
    n_classes: usize,
    smoothness: &[f64],
    neigh_fraction: f64,
    n_jobs: i32,
) -> Vec<f64> {
    smooth_segments_with(
        probs,
        segments,
        n_classes,
        smoothness,
        neigh_fraction,
        n_jobs,
        &Options::default(),
    )
}

/// [`smooth_segments`] with explicit [`Options`].
pub fn smooth_segments_with(
    probs: &[f64],
    segments: &[i32],
    n_classes: usize,
    smoothness: &[f64],
    neigh_fraction: f64,
    n_jobs: i32,
    opts: &Options,
) -> Vec<f64> {
    assert!(n_classes > 0, "n_classes must be positive");
    let n_pixels = segments.len();
    assert_eq!(probs.len(), n_classes * n_pixels, "probs must be n_classes x n_pixels");
    assert_eq!(smoothness.len(), n_classes, "one smoothness per class");
    assert!(
        neigh_fraction > 0.0 && neigh_fraction <= 1.0,
        "neigh_fraction must be in (0, 1], got {neigh_fraction}"
    );
    if n_pixels == 0 {
        return Vec::new();
    }

    let mut out = vec![f64::NAN; probs.len()];
    let (pairs, groups) = group_valid_segments(probs, segments, n_classes);
    let shared = parallel::Shared::new(&mut out);

    for_each_range(
        &groups,
        n_jobs,
        || (Vec::<f64>::new(), Vec::<f64>::new()),
        |(logits, sorted), range| {
            let seg_pixels = &pairs[range.clone()];
            let t = segment_neighbours(neigh_fraction, seg_pixels.len(), opts);
            for (k, &sg) in smoothness.iter().enumerate() {
                logits.clear();
                logits.extend(seg_pixels.iter().map(|&(_, idx)| {
                    let q = probs[k * n_pixels + idx].clamp(opts.eps, 1.0 - opts.eps);
                    (q / (1.0 - q)).ln()
                }));
                sorted.clear();
                sorted.extend_from_slice(logits);
                let (m, s2) = segment_top_stats(sorted, t, opts.sample_variance);
                for (&(_, idx), &x) in seg_pixels.iter().zip(logits.iter()) {
                    let post = if s2 < 1e-4 || t < 2 {
                        m
                    } else {
                        (s2 * x + sg * m) / (s2 + sg)
                    };
                    let val = 1.0 / (1.0 + (-post).exp());
                    let pos = k * n_pixels + idx;
                    // SAFETY: each valid pixel index belongs to exactly one segment group,
                    // so `k * n_pixels + idx` is unique across all groups and classes.
                    unsafe {
                        shared.slice_mut(pos..pos + 1)[0] = val;
                    }
                }
            }
        },
    );

    out
}

/// Per-segment logit variance of the top `neigh_fraction` logits per class with default
/// [`Options`]. Pixels with `segments[i] < 0` or any non-finite probability stay `NaN`.
pub fn segment_variance(
    probs: &[f64],
    segments: &[i32],
    n_classes: usize,
    neigh_fraction: f64,
    n_jobs: i32,
) -> Vec<f64> {
    segment_variance_with(probs, segments, n_classes, neigh_fraction, n_jobs, &Options::default())
}

/// [`segment_variance`] with explicit [`Options`].
pub fn segment_variance_with(
    probs: &[f64],
    segments: &[i32],
    n_classes: usize,
    neigh_fraction: f64,
    n_jobs: i32,
    opts: &Options,
) -> Vec<f64> {
    assert!(n_classes > 0, "n_classes must be positive");
    let n_pixels = segments.len();
    assert_eq!(probs.len(), n_classes * n_pixels, "probs must be n_classes x n_pixels");
    assert!(
        neigh_fraction > 0.0 && neigh_fraction <= 1.0,
        "neigh_fraction must be in (0, 1], got {neigh_fraction}"
    );
    if n_pixels == 0 {
        return Vec::new();
    }

    let mut out = vec![f64::NAN; probs.len()];
    let (pairs, groups) = group_valid_segments(probs, segments, n_classes);
    let shared = parallel::Shared::new(&mut out);

    for_each_range(&groups, n_jobs, Vec::new, |vals, range| {
        let seg_pixels = &pairs[range.clone()];
        let t = segment_neighbours(neigh_fraction, seg_pixels.len(), opts);
        for k in 0..n_classes {
            vals.clear();
            vals.extend(seg_pixels.iter().map(|&(_, idx)| {
                let q = probs[k * n_pixels + idx].clamp(opts.eps, 1.0 - opts.eps);
                (q / (1.0 - q)).ln()
            }));
            let (_, s2) = segment_top_stats(vals, t, opts.sample_variance);
            for &(_, idx) in seg_pixels {
                let pos = k * n_pixels + idx;
                // SAFETY: each valid pixel index belongs to exactly one segment group,
                // so `k * n_pixels + idx` is unique across all groups and classes.
                unsafe {
                    shared.slice_mut(pos..pos + 1)[0] = s2;
                }
            }
        }
    });

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Straightforward version of the method for one pixel, written for the
    /// tests: sorts the window's logits, uses `Options::default()`.
    #[allow(clippy::too_many_arguments)]
    fn naive(
        probs: &[f64],
        nk: usize,
        nr: usize,
        nc: usize,
        window: usize,
        smooth: &[f64],
        frac: f64,
        r: usize,
        c: usize,
    ) -> Vec<f64> {
        let n_pix = nr * nc;
        let h = (window / 2) as isize;
        let valid = |j: usize| (0..nk).all(|k| !probs[k * n_pix + j].is_nan());
        let mut pos = Vec::new();
        for dr in -h..=h {
            for dc in -h..=h {
                let rr = mirror(r as isize + dr, nr, false);
                let cc = mirror(c as isize + dc, nc, false);
                if valid(rr * nc + cc) {
                    pos.push(rr * nc + cc);
                }
            }
        }
        let i = r * nc + c;
        if pos.len() == 1 {
            return (0..nk).map(|k| probs[k * n_pix + i]).collect();
        }
        let t = ((frac * pos.len() as f64).ceil() as usize).max(2).min(pos.len());
        (0..nk)
            .map(|k| {
                let lg = |j: usize| {
                    let q = probs[k * n_pix + j].clamp(EPS, 1.0 - EPS);
                    (q / (1.0 - q)).ln()
                };
                let mut v: Vec<f64> = pos.iter().map(|&j| lg(j)).collect();
                v.sort_by(|a, b| b.total_cmp(a));
                let top = &v[..t];
                let m = top.iter().sum::<f64>() / t as f64;
                let s2 = top.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (t as f64 - 1.0);
                let s2 = if s2 < TINY { 0.0 } else { s2 };
                let mu = if s2 + smooth[k] <= 0.0 {
                    lg(i)
                } else {
                    (s2 * lg(i) + smooth[k] * m) / (s2 + smooth[k])
                };
                1.0 / (1.0 + (-mu).exp())
            })
            .collect()
    }

    /// A cube from a per-class value function of (row, column).
    fn cube(nk: usize, nr: usize, nc: usize, f: impl Fn(usize, usize, usize) -> f64) -> Vec<f64> {
        let mut v = vec![0.0; nk * nr * nc];
        for k in 0..nk {
            for r in 0..nr {
                for c in 0..nc {
                    v[(k * nr + r) * nc + c] = f(k, r, c);
                }
            }
        }
        v
    }

    fn argmax(v: &[f64], nk: usize, n_pix: usize, i: usize) -> usize {
        (0..nk)
            .max_by(|&a, &b| v[a * n_pix + i].total_cmp(&v[b * n_pix + i]))
            .unwrap()
    }

    /// A pseudo-random value in [0, 1) from an integer.
    fn hash(mut x: u64) -> f64 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        x ^= x >> 29;
        x = x.wrapping_mul(0xbf58476d1ce4e5b9);
        x ^= x >> 32;
        (x >> 11) as f64 / (1u64 << 53) as f64
    }

    #[test]
    fn mirror_reflect101_and_repeat() {
        assert_eq!(mirror(-1, 5, true), 1);
        assert_eq!(mirror(-2, 5, true), 2);
        assert_eq!(mirror(5, 5, true), 3);
        assert_eq!(mirror(6, 5, true), 2);
        assert_eq!(mirror(-1, 5, false), 0);
        assert_eq!(mirror(5, 5, false), 4);
        // Smaller than the window: back and forth.
        assert_eq!(mirror(-4, 2, true), 0);
        assert_eq!(mirror(3, 2, true), 1);
        assert_eq!(mirror(7, 1, true), 0);
        for i in -30..30 {
            assert!(mirror(i, 3, true) < 3 && mirror(i, 3, false) < 3);
        }
    }

    #[test]
    fn constant_image_is_unchanged() {
        let vals = [0.7, 0.2, 0.1];
        let p = cube(3, 12, 15, |k, _, _| vals[k]);
        for (window, frac, s) in [(9, 0.5, 20.0), (3, 1.0, 1.0), (21, 0.1, 200.0)] {
            let out = smooth_probs(&p, 3, 12, 15, window, &[s; 3], frac, 2);
            for (a, b) in out.iter().zip(&p) {
                assert!((a - b).abs() <= 1e-12, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn isolated_noisy_pixel_returns_to_the_background() {
        let (nr, nc) = (21, 21);
        let build = |ripple: f64| {
            cube(2, nr, nc, |k, r, c| {
                let jitter = ripple * if (r + c) % 2 == 0 { 1.0 } else { -1.0 };
                let p0 = if r == 10 && c == 10 { 0.4 } else { 0.9 + jitter };
                if k == 0 {
                    p0
                } else {
                    1.0 - p0
                }
            })
        };
        for ripple in [0.0, 0.01] {
            let p = build(ripple);
            let out = smooth_probs(&p, 2, nr, nc, 9, &[20.0, 20.0], 0.5, 1);
            let i = 10 * nc + 10;
            assert_eq!(argmax(&out, 2, nr * nc, i), 0, "ripple {ripple}");
            assert!(out[i] > 0.5, "ripple {ripple}: {}", out[i]);
            // Between the original and the background.
            assert!(
                out[i] > p[i] && out[i] < 0.9 + ripple + 1e-9,
                "ripple {ripple}: {}",
                out[i]
            );
            // Far from the noise: unchanged.
            for (r, c) in [(0, 0), (20, 20), (2, 18), (18, 3)] {
                let j = r * nc + c;
                let fresh = naive(&p, 2, nr, nc, 9, &[20.0; 2], 0.5, r, c);
                assert!((out[j] - fresh[0]).abs() < 1e-9);
                if ripple == 0.0 {
                    assert!((out[j] - p[j]).abs() < 1e-9);
                }
            }
        }
    }

    #[test]
    fn smoothness_limits() {
        let (nk, nr, nc) = (3, 11, 13);
        let p = cube(nk, nr, nc, |k, r, c| 0.05 + 0.9 * hash((k * 1000 + r * 40 + c) as u64));
        // No smoothness: the input back (the logit's cut aside).
        for s in [0.0, 1e-12] {
            let out = smooth_probs(&p, nk, nr, nc, 5, &[s; 3], 0.5, 1);
            for (a, b) in out.iter().zip(&p) {
                assert!((a - b).abs() < 1e-6, "{s}: {a} vs {b}");
            }
        }
        // Huge smoothness: the logistic of the mean of the highest logits.
        let out = smooth_probs(&p, nk, nr, nc, 3, &[1e12; 3], 0.5, 1);
        let n_pix = nr * nc;
        for r in 0..nr {
            for c in 0..nc {
                let mut pos = Vec::new();
                for dr in -1isize..=1 {
                    for dc in -1isize..=1 {
                        pos.push(mirror(r as isize + dr, nr, false) * nc + mirror(c as isize + dc, nc, false));
                    }
                }
                for k in 0..nk {
                    let mut v: Vec<f64> = pos
                        .iter()
                        .map(|&j| (p[k * n_pix + j] / (1.0 - p[k * n_pix + j])).ln())
                        .collect();
                    v.sort_by(|a, b| b.total_cmp(a));
                    let t = 5; // ceil(0.5 * 9)
                    let m = v[..t].iter().sum::<f64>() / t as f64;
                    let want = 1.0 / (1.0 + (-m).exp());
                    assert!((out[k * n_pix + r * nc + c] - want).abs() < 1e-9);
                }
            }
        }
    }

    #[test]
    fn corner_pixel_by_hand() {
        // 5 x 5, 2 classes, the first column is class 1, the rest class 0.
        let (nr, nc) = (5, 5);
        let p = cube(2, nr, nc, |k, _, c| {
            let in_first = c == 0;
            if (k == 1) == in_first {
                0.8
            } else {
                0.2
            }
        });
        let out = smooth_probs(&p, 2, nr, nc, 3, &[20.0, 20.0], 0.5, 1);
        // Corner (0, 0), window 3 with the edge repeated: rows {0, 0, 1}, columns
        // {0, 0, 1}, so 6 of the 9 values are in column 0 (the corner counted 4
        // times). The logits are +-ln 4 (class 1 at column 0 is +ln 4).
        let l = 4f64.ln();
        // Class 1: 6 values of +l, 3 of -l; t = ceil(4.5) = 5, all +l: the
        // variance is 0, so the result is the mean, 0.8.
        assert!((out[nr * nc] - 0.8).abs() < 1e-9, "{}", out[nr * nc]);
        // Class 0: 6 values of -l (column 0), 3 of +l; the 5 highest are 3 x +l
        // and 2 x -l; the pixel's own logit is -l.
        let m = l / 5.0;
        let s2 = (3.0 * (l - m).powi(2) + 2.0 * (-l - m).powi(2)) / 4.0;
        let mu = (s2 * -l + 20.0 * m) / (s2 + 20.0);
        let want0 = 1.0 / (1.0 + (-mu).exp());
        assert!((out[0] - want0).abs() < 1e-12, "{} vs {want0}", out[0]);
        // The naive version agrees at every pixel.
        for r in 0..nr {
            for c in 0..nc {
                let w = naive(&p, 2, nr, nc, 3, &[20.0, 20.0], 0.5, r, c);
                for k in 0..2 {
                    assert!((out[(k * nr + r) * nc + c] - w[k]).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn images_smaller_than_the_window() {
        let one = smooth_probs(&[0.3, 0.7], 2, 1, 1, 9, &[20.0, 20.0], 0.5, 1);
        // The window of a 1 x 1 image is the pixel mirrored onto itself: its own
        // mean, back from the logit.
        assert!((one[0] - 0.3).abs() < 1e-12 && (one[1] - 0.7).abs() < 1e-12, "{one:?}");
        let p = cube(2, 2, 3, |k, r, c| if k == 0 { 0.2 + 0.1 * (r + c) as f64 } else { 0.5 });
        let out = smooth_probs(&p, 2, 2, 3, 9, &[20.0, 20.0], 0.5, 1);
        assert_eq!(out.len(), 12);
        assert!(out.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        for r in 0..2 {
            for c in 0..3 {
                let w = naive(&p, 2, 2, 3, 9, &[20.0; 2], 0.5, r, c);
                for k in 0..2 {
                    assert!((out[(k * 2 + r) * 3 + c] - w[k]).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn mirrored_image_gives_the_mirrored_output() {
        let (nk, nr, nc) = (3, 9, 14);
        let p = cube(nk, nr, nc, |k, r, c| 0.02 + 0.96 * hash((k * 5000 + r * 50 + c) as u64));
        let flip = |v: &[f64]| cube(nk, nr, nc, |k, r, c| v[(k * nr + r) * nc + (nc - 1 - c)]);
        let a = smooth_probs(&flip(&p), nk, nr, nc, 5, &[10.0, 20.0, 40.0], 0.6, 1);
        let b = flip(&smooth_probs(&p, nk, nr, nc, 5, &[10.0, 20.0, 40.0], 0.6, 1));
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-12, "{x} vs {y}");
        }
    }

    #[test]
    fn nan_pixels() {
        let (nk, nr, nc) = (2, 9, 9);
        let base = cube(nk, nr, nc, |k, r, c| {
            let a = 0.1 + 0.8 * hash((r * 9 + c) as u64);
            if k == 0 {
                a
            } else {
                1.0 - a
            }
        });
        // A NaN in one class only.
        let mut p = base.clone();
        p[4 * nc + 4] = f64::NAN;
        let out = smooth_probs(&p, nk, nr, nc, 5, &[20.0; 2], 0.5, 1);
        let n_pix = nr * nc;
        assert!(out[4 * nc + 4].is_nan() && out[n_pix + 4 * nc + 4].is_nan());
        for r in 0..nr {
            for c in 0..nc {
                if (r, c) != (4, 4) {
                    let w = naive(&p, nk, nr, nc, 5, &[20.0; 2], 0.5, r, c);
                    for k in 0..nk {
                        assert!((out[k * n_pix + r * nc + c] - w[k]).abs() < 1e-12);
                        assert!(!out[k * n_pix + r * nc + c].is_nan());
                    }
                }
            }
        }
        // A pixel alone among NaN keeps its values.
        let mut q = vec![f64::NAN; nk * n_pix];
        q[3 * nc + 3] = 0.3;
        q[n_pix + 3 * nc + 3] = 0.6;
        let out = smooth_probs(&q, nk, nr, nc, 5, &[20.0; 2], 0.5, 1);
        assert_eq!(out[3 * nc + 3], 0.3);
        assert_eq!(out[n_pix + 3 * nc + 3], 0.6);
        assert_eq!(out.iter().filter(|v| !v.is_nan()).count(), 2);
        // All NaN.
        let all = vec![f64::NAN; nk * n_pix];
        assert!(smooth_probs(&all, nk, nr, nc, 5, &[20.0; 2], 0.5, 2)
            .iter()
            .all(|v| v.is_nan()));
    }

    #[test]
    fn same_output_for_any_number_of_threads_and_layout() {
        // Not square, 3 classes.
        let (nk, nr, nc) = (3, 7, 11);
        let p = cube(nk, nr, nc, |k, r, c| 0.01 + 0.98 * hash((k * 777 + r * 31 + c) as u64));
        let one = smooth_probs(&p, nk, nr, nc, 5, &[10.0, 20.0, 40.0], 0.5, 1);
        for jobs in [2, 8] {
            let many = smooth_probs(&p, nk, nr, nc, 5, &[10.0, 20.0, 40.0], 0.5, jobs);
            assert_eq!(
                one.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                many.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
        // Layout (class, row, column): a pixel against the naive version.
        let n_pix = nr * nc;
        for (r, c) in [(0, 10), (6, 0), (3, 5)] {
            let w = naive(&p, nk, nr, nc, 5, &[10.0, 20.0, 40.0], 0.5, r, c);
            for k in 0..nk {
                assert!((one[k * n_pix + r * nc + c] - w[k]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn invariants_and_homogeneous_regions() {
        let (nk, nr, nc) = (3, 30, 30);
        // Class 0 in the left half, class 2 in the right, with noise.
        let p = cube(nk, nr, nc, |k, r, c| {
            let dom = if c < 15 { 0 } else { 2 };
            let noise = 0.1 * hash((k * 9000 + r * 100 + c) as u64);
            if k == dom {
                0.7 + noise
            } else {
                0.15 + noise / 2.0
            }
        });
        let out = smooth_probs(&p, nk, nr, nc, 7, &[20.0; 3], 0.5, 2);
        assert!(out.iter().all(|v| (0.0..=1.0).contains(v)));
        for r in 0..nr {
            for c in 0..nc {
                if !(13..17).contains(&c) {
                    let dom = if c < 15 { 0 } else { 2 };
                    assert_eq!(argmax(&out, nk, nr * nc, r * nc + c), dom);
                }
            }
        }
    }

    #[test]
    fn segment_smoothing_and_variance_by_hand() {
        // 4 pixels in segment 0, 2 classes; neigh_fraction = 0.5 -> t = 2
        let probs = [
            0.2, 0.9, 0.7, 0.8, // class 0
            0.8, 0.1, 0.3, 0.2, // class 1
        ];
        let segments = [0, 0, 0, 0];
        let smooth = [20.0, 20.0];
        let out = smooth_segments(&probs, &segments, 2, &smooth, 0.5, 1);
        let var = segment_variance(&probs, &segments, 2, 0.5, 1);

        let logit = |p: f64| {
            let q = p.clamp(EPS, 1.0 - EPS);
            (q / (1.0 - q)).ln()
        };
        let logistic = |x: f64| 1.0 / (1.0 + (-x).exp());

        // Class 0 top 2: 0.9, 0.8
        let l0_a = logit(0.9);
        let l0_b = logit(0.8);
        let m0 = 0.5 * (l0_a + l0_b);
        let s2_0 = (l0_a - m0).powi(2) + (l0_b - m0).powi(2); // divided by (2 - 1) = 1
        assert!((var[0] - s2_0).abs() < 1e-12);
        for i in 0..4 {
            assert!((var[i] - s2_0).abs() < 1e-12);
            let xi = logit(probs[i]);
            let post = (s2_0 * xi + 20.0 * m0) / (s2_0 + 20.0);
            assert!((out[i] - logistic(post)).abs() < 1e-12);
        }

        // Class 1 top 2: 0.8, 0.3
        let l1_a = logit(0.8);
        let l1_b = logit(0.3);
        let m1 = 0.5 * (l1_a + l1_b);
        let s2_1 = (l1_a - m1).powi(2) + (l1_b - m1).powi(2);
        for i in 0..4 {
            assert!((var[4 + i] - s2_1).abs() < 1e-12);
            let xi = logit(probs[4 + i]);
            let post = (s2_1 * xi + 20.0 * m1) / (s2_1 + 20.0);
            assert!((out[4 + i] - logistic(post)).abs() < 1e-12);
        }
    }

    #[test]
    fn segment_single_pixel_small_t_and_low_variance() {
        // Segment 0: single pixel (t=1, s2=0.0, post=m=logit(p))
        // Segment 1: 2 pixels with neigh_fraction=0.3 -> ceil(0.6)=1 -> t=1, s2=0.0, post=m
        // Segment 2: 3 constant pixels -> s2=0.0 < 1e-4 -> post=m
        let probs = [
            0.0, 0.2, 0.8, 0.6, 0.6, 0.6, // class 0
            1.0, 0.8, 0.2, 0.4, 0.4, 0.4, // class 1
        ];
        let segments = [0, 1, 1, 2, 2, 2];
        let out = smooth_segments(&probs, &segments, 2, &[20.0, 20.0], 0.3, 1);
        let var = segment_variance(&probs, &segments, 2, 0.3, 1);

        assert!((out[0] - EPS).abs() < 1e-12);
        assert!((out[6] - (1.0 - EPS)).abs() < 1e-12);
        assert_eq!(var[0], 0.0);
        assert_eq!(var[6], 0.0);

        // Segment 1: t=1 takes highest logit (0.8 for class 0, 0.8 for class 1)
        assert!((out[1] - 0.8).abs() < 1e-12);
        assert!((out[2] - 0.8).abs() < 1e-12);
        assert!((out[7] - 0.8).abs() < 1e-12);
        assert!((out[8] - 0.8).abs() < 1e-12);
        assert_eq!(var[1], 0.0);
        assert_eq!(var[2], 0.0);

        // Segment 2: constant 0.6 / 0.4 -> s2 = 0.0, smoothed = 0.6 / 0.4
        for i in 3..6 {
            assert!((out[i] - 0.6).abs() < 1e-12);
            assert!((out[6 + i] - 0.4).abs() < 1e-12);
            assert_eq!(var[i], 0.0);
        }

        // Tiny variance (< 1e-4) snaps to m even with smoothness = 0.0
        let tiny_probs = [0.5, 0.5001, 0.5, 0.5, 0.4999, 0.5];
        let tiny_seg = [0, 0, 0];
        let tiny_out = smooth_segments(&tiny_probs, &tiny_seg, 2, &[0.0, 0.0], 1.0, 1);
        let tiny_var = segment_variance(&tiny_probs, &tiny_seg, 2, 1.0, 1);
        assert!(tiny_var[0] > 0.0 && tiny_var[0] < 1e-4);
        assert!((tiny_out[0] - tiny_out[1]).abs() < 1e-12);
    }

    #[test]
    fn segment_invalid_pixels_and_options() {
        let probs = [
            0.2,
            0.9,
            f64::NAN,
            0.7,
            f64::INFINITY, // class 0
            0.8,
            0.1,
            0.3,
            0.3,
            0.2, // class 1
        ];
        // Pixel 0 unsegmented (-1), pixels 2 & 4 invalid, pixels 1 & 3 valid in segment 5
        let segments = [-1, 5, 5, 5, 5];
        let out = smooth_segments(&probs, &segments, 2, &[10.0, 10.0], 1.0, 1);
        let var = segment_variance(&probs, &segments, 2, 1.0, 1);
        for bad in [0, 2, 4] {
            assert!(out[bad].is_nan() && out[5 + bad].is_nan());
            assert!(var[bad].is_nan() && var[5 + bad].is_nan());
        }
        // Check against valid-only 2-pixel input
        let clean_out = smooth_segments(&[0.9, 0.7, 0.1, 0.3], &[5, 5], 2, &[10.0, 10.0], 1.0, 1);
        let clean_var = segment_variance(&[0.9, 0.7, 0.1, 0.3], &[5, 5], 2, 1.0, 1);
        assert!((out[1] - clean_out[0]).abs() < 1e-12);
        assert!((out[3] - clean_out[1]).abs() < 1e-12);
        assert!((var[1] - clean_var[0]).abs() < 1e-12);

        // Options: Floor vs Ceil, population vs sample variance
        let opts_pop = Options {
            count_rule: CountRule::Floor,
            sample_variance: false,
            ..Options::default()
        };
        // 3 pixels, frac=0.9 -> floor(2.7) = 2
        let p3 = [0.8, 0.7, 0.2, 0.2, 0.3, 0.8];
        let v_pop = segment_variance_with(&p3, &[0, 0, 0], 2, 0.9, 1, &opts_pop);
        let v_samp = segment_variance(&p3, &[0, 0, 0], 2, 0.6, 1); // ceil(1.8) = 2
        assert!((v_samp[0] - 2.0 * v_pop[0]).abs() < 1e-12);

        // Empty input
        assert!(smooth_segments(&[], &[], 2, &[10.0, 10.0], 0.5, 1).is_empty());
        assert!(segment_variance(&[], &[], 2, 0.5, 1).is_empty());
    }

    #[test]
    fn segment_parallel_determinism() {
        let (nk, n_pix) = (3, 500);
        let probs: Vec<f64> = (0..nk * n_pix).map(|i| 0.02 + 0.96 * hash(i as u64 + 17)).collect();
        let segments: Vec<i32> = (0..n_pix)
            .map(|i| if i % 13 == 0 { -1 } else { ((i * 7) % 23) as i32 })
            .collect();
        let one = smooth_segments(&probs, &segments, nk, &[10.0, 20.0, 30.0], 0.4, 1);
        let many = smooth_segments(&probs, &segments, nk, &[10.0, 20.0, 30.0], 0.4, 4);
        assert_eq!(
            one.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            many.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let var_one = segment_variance(&probs, &segments, nk, 0.4, 1);
        let var_many = segment_variance(&probs, &segments, nk, 0.4, 4);
        assert_eq!(
            var_one.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            var_many.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}
