//! Post-processing of classifications: the Bayesian smoothing of class probabilities
//! (`smooth_probs`, from bayes_smooth.rs), a majority filter, a minimum mapping unit that merges
//! small patches into the neighbouring class (a sieve), and the removal of short excursions from
//! the class series of pixels (A B A -> A A A). Missing values (NaN) stay missing and take no part.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use crate::bayes_smooth::{for_each_range, segment_groups};
use crate::parallel;

pub use crate::bayes_smooth::{segment_variance, smooth_probs, smooth_segments};

/// How per-pixel probabilities within each segment are aggregated into a segment label.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentLabelMethod {
    Mean,
    Median,
    Majority,
}

/// Output of [`label_segments`], aligned pixel-for-pixel with `segments`.
#[derive(Clone, Debug)]
pub struct SegmentLabels {
    /// 0-based winning class index per pixel, or -1 for unsegmented / invalid pixels.
    pub classes: Vec<i32>,
    /// Winning class aggregated probability (Mean/Median) or vote share (Majority), NaN if invalid.
    pub probability: Vec<f64>,
    /// Normalized Shannon entropy in [0, 1] of the segment class distribution (0 when n_classes <= 1), NaN if invalid.
    pub entropy: Vec<f64>,
}

fn argmax_first(values: &[f64]) -> usize {
    let mut best = 0;
    let mut best_val = values[0];
    for (k, &v) in values.iter().enumerate().skip(1) {
        if v > best_val {
            best = k;
            best_val = v;
        }
    }
    best
}

fn normalized_entropy(dist: &[f64]) -> f64 {
    let k = dist.len();
    if k <= 1 {
        return 0.0;
    }
    let sum: f64 = dist.iter().copied().filter(|&v| v > 0.0).sum();
    if sum <= 0.0 {
        return 0.0;
    }
    let h: f64 = dist
        .iter()
        .copied()
        .filter(|&v| v > 0.0)
        .map(|v| {
            let p = v / sum;
            -p * p.ln()
        })
        .sum();
    let norm = h / (k as f64).ln();
    if norm <= 0.0 {
        0.0
    } else {
        norm.min(1.0)
    }
}

/// Labels each segment (`segments[i] >= 0`) from class probabilities `(class, pixel)` using
/// `method` (`Mean`, `Median`, or `Majority`). Pixels in segments with at least one valid
/// pixel receive the segment label even if an individual pixel has non-finite probabilities;
/// unsegmented pixels (`segments[i] < 0`) or segments with no valid pixels get `-1` and `NaN`.
pub fn label_segments(
    probs: &[f64],
    segments: &[i32],
    n_classes: usize,
    method: SegmentLabelMethod,
    n_jobs: i32,
) -> SegmentLabels {
    assert!(n_classes > 0, "n_classes must be positive");
    let n_pixels = segments.len();
    assert_eq!(probs.len(), n_classes * n_pixels, "probs must be n_classes x n_pixels");
    if n_pixels == 0 {
        return SegmentLabels {
            classes: Vec::new(),
            probability: Vec::new(),
            entropy: Vec::new(),
        };
    }

    let valid: Vec<bool> = (0..n_pixels)
        .map(|i| segments[i] >= 0 && (0..n_classes).all(|k| probs[k * n_pixels + i].is_finite()))
        .collect();
    let mut pairs: Vec<(i32, usize)> = segments
        .iter()
        .enumerate()
        .filter(|(_, &s)| s >= 0)
        .map(|(i, &s)| (s, i))
        .collect();
    let groups = segment_groups(&mut pairs);

    let mut classes = vec![-1i32; n_pixels];
    let mut probability = vec![f64::NAN; n_pixels];
    let mut entropy = vec![f64::NAN; n_pixels];

    let sh_cls = parallel::Shared::new(&mut classes);
    let sh_prob = parallel::Shared::new(&mut probability);
    let sh_ent = parallel::Shared::new(&mut entropy);

    struct Scratch {
        valid_idx: Vec<usize>,
        dist: Vec<f64>,
        buf: Vec<f64>,
        votes: Vec<usize>,
    }

    for_each_range(
        &groups,
        n_jobs,
        || Scratch {
            valid_idx: Vec::new(),
            dist: Vec::with_capacity(n_classes),
            buf: Vec::new(),
            votes: vec![0; n_classes],
        },
        |scratch, range| {
            let seg_pixels = &pairs[range.clone()];
            scratch.valid_idx.clear();
            scratch
                .valid_idx
                .extend(seg_pixels.iter().map(|&(_, idx)| idx).filter(|&idx| valid[idx]));
            let n = scratch.valid_idx.len();
            if n == 0 {
                return;
            }
            let (best, prob, ent) = match method {
                SegmentLabelMethod::Mean => {
                    scratch.dist.clear();
                    for k in 0..n_classes {
                        let sum: f64 = scratch.valid_idx.iter().map(|&idx| probs[k * n_pixels + idx]).sum();
                        scratch.dist.push(sum / n as f64);
                    }
                    let best = argmax_first(&scratch.dist);
                    (best, scratch.dist[best], normalized_entropy(&scratch.dist))
                }
                SegmentLabelMethod::Median => {
                    scratch.dist.clear();
                    for k in 0..n_classes {
                        scratch.buf.clear();
                        scratch
                            .buf
                            .extend(scratch.valid_idx.iter().map(|&idx| probs[k * n_pixels + idx]));
                        scratch.buf.sort_by(f64::total_cmp);
                        let med = if n % 2 == 1 {
                            scratch.buf[n / 2]
                        } else {
                            0.5 * (scratch.buf[n / 2 - 1] + scratch.buf[n / 2])
                        };
                        scratch.dist.push(med);
                    }
                    let best = argmax_first(&scratch.dist);
                    (best, scratch.dist[best], normalized_entropy(&scratch.dist))
                }
                SegmentLabelMethod::Majority => {
                    scratch.votes.fill(0);
                    for &idx in &scratch.valid_idx {
                        let mut pix_best = 0;
                        let mut pix_val = probs[idx];
                        for k in 1..n_classes {
                            let v = probs[k * n_pixels + idx];
                            if v > pix_val {
                                pix_best = k;
                                pix_val = v;
                            }
                        }
                        scratch.votes[pix_best] += 1;
                    }
                    scratch.dist.clear();
                    scratch.dist.extend(scratch.votes.iter().map(|&c| c as f64 / n as f64));
                    let mut best = 0;
                    let mut best_votes = scratch.votes[0];
                    for (k, &v) in scratch.votes.iter().enumerate().skip(1) {
                        if v > best_votes {
                            best = k;
                            best_votes = v;
                        }
                    }
                    (best, scratch.dist[best], normalized_entropy(&scratch.dist))
                }
            };
            let best_i32 = best as i32;
            for &(_, idx) in seg_pixels {
                // SAFETY: each pixel index with `segments[idx] >= 0` belongs to exactly one
                // segment group, so `idx` is disjoint across all groups.
                unsafe {
                    sh_cls.slice_mut(idx..idx + 1)[0] = best_i32;
                    sh_prob.slice_mut(idx..idx + 1)[0] = prob;
                    sh_ent.slice_mut(idx..idx + 1)[0] = ent;
                }
            }
        },
    );

    SegmentLabels {
        classes,
        probability,
        entropy,
    }
}

/// The classes of a map as indices into its sorted distinct values (u32::MAX: missing).
fn class_index(classes: &[f64]) -> (Vec<f64>, Vec<u32>) {
    let mut values: Vec<f64> = classes.iter().copied().filter(|v| !v.is_nan()).collect();
    values.sort_by(f64::total_cmp);
    values.dedup();
    let index = classes
        .iter()
        .map(|v| {
            if v.is_nan() {
                u32::MAX
            } else {
                values.binary_search_by(|x| x.total_cmp(v)).unwrap() as u32
            }
        })
        .collect();
    (values, index)
}

/// Majority filter of a class map (rows x cols): each pixel takes the most frequent class of its
/// `window` x `window` neighbourhood (cut at the edges), its own class when it is among the most
/// frequent, else the smallest of them; `iterations` times, or until nothing changes. Missing
/// pixels stay missing and do not vote.
pub fn majority(
    classes: &[f64],
    nrows: usize,
    ncols: usize,
    window: usize,
    iterations: usize,
    n_jobs: i32,
) -> Vec<f64> {
    assert_eq!(classes.len(), nrows * ncols, "classes must be rows x cols");
    let (values, mut index) = class_index(classes);
    let nc = values.len();
    let leg = window / 2;
    for _ in 0..iterations {
        let mut next = vec![u32::MAX; nrows * ncols];
        parallel::for_each_row(
            &mut next,
            ncols,
            n_jobs,
            || vec![0u32; nc],
            |hist: &mut Vec<u32>, i, row| {
                hist.iter_mut().for_each(|h| *h = 0);
                let (r0, r1) = (i.saturating_sub(leg), (i + leg).min(nrows - 1));
                let column = |hist: &mut Vec<u32>, j: usize, add: bool| {
                    for r in r0..=r1 {
                        let c = index[r * ncols + j];
                        if c != u32::MAX {
                            if add {
                                hist[c as usize] += 1;
                            } else {
                                hist[c as usize] -= 1;
                            }
                        }
                    }
                };
                for j in 0..=leg.min(ncols - 1) {
                    column(hist, j, true);
                }
                for j in 0..ncols {
                    if j > 0 {
                        if j > leg {
                            column(hist, j - leg - 1, false);
                        }
                        if j + leg < ncols {
                            column(hist, j + leg, true);
                        }
                    }
                    let own = index[i * ncols + j];
                    if own == u32::MAX {
                        continue;
                    }
                    let mut best = own;
                    let mut top = hist[own as usize];
                    if nc <= window * window {
                        for (c, &h) in hist.iter().enumerate() {
                            if h > top {
                                (best, top) = (c as u32, h);
                            }
                        }
                    } else {
                        for r in r0..=r1 {
                            for jj in j.saturating_sub(leg)..=(j + leg).min(ncols - 1) {
                                let c = index[r * ncols + jj];
                                if c != u32::MAX {
                                    let h = hist[c as usize];
                                    if h > top || (h == top && best != own && c < best) {
                                        (best, top) = (c, h);
                                    }
                                }
                            }
                        }
                    }
                    row[j] = best;
                }
            },
        );
        let changed = next != index;
        index = next;
        if !changed {
            break;
        }
    }
    index
        .iter()
        .map(|&c| if c == u32::MAX { f64::NAN } else { values[c as usize] })
        .collect()
}

/// The neighbours of pixel `p` after it (right, down, and the two diagonals below with
/// `eight`), each pair of pixels once.
fn forward_neighbours(p: usize, nrows: usize, ncols: usize, eight: bool, mut f: impl FnMut(usize)) {
    let (i, j) = (p / ncols, p % ncols);
    if j + 1 < ncols {
        f(p + 1);
    }
    if i + 1 < nrows {
        f(p + ncols);
        if eight {
            if j > 0 {
                f(p + ncols - 1);
            }
            if j + 1 < ncols {
                f(p + ncols + 1);
            }
        }
    }
}

fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        parent[x as usize] = parent[parent[x as usize] as usize];
        x = parent[x as usize];
    }
    x
}

/// Minimum mapping unit by a sieve: the patches (pixels of one class connected 4- or, with
/// `eight`, 8-wise) of fewer than `min_size` pixels are merged, the smallest first, into the
/// neighbouring patch with which they share the longest border (on a tie, the largest, then the
/// smallest class), taking its class; a merged patch that joins others of its class grows into one.
/// A patch with no neighbour (surrounded by missing pixels) stays. Missing pixels stay missing.
pub fn sieve(classes: &[f64], nrows: usize, ncols: usize, min_size: usize, eight: bool) -> Vec<f64> {
    let n = nrows * ncols;
    assert_eq!(classes.len(), n, "classes must be rows x cols");
    // the patches
    let mut label = vec![u32::MAX; n];
    let mut class = vec![];
    let mut size: Vec<usize> = vec![];
    let mut stack = vec![];
    for start in 0..n {
        if label[start] != u32::MAX || classes[start].is_nan() {
            continue;
        }
        let id = class.len() as u32;
        let c = classes[start];
        label[start] = id;
        stack.push(start);
        let mut count = 0;
        while let Some(p) = stack.pop() {
            count += 1;
            let (i, j) = ((p / ncols) as isize, (p % ncols) as isize);
            for (di, dj) in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)] {
                if !eight && di != 0 && dj != 0 {
                    continue;
                }
                let (ii, jj) = (i + di, j + dj);
                if ii < 0 || jj < 0 || ii >= nrows as isize || jj >= ncols as isize {
                    continue;
                }
                let q = ii as usize * ncols + jj as usize;
                if label[q] == u32::MAX && classes[q] == c {
                    label[q] = id;
                    stack.push(q);
                }
            }
        }
        class.push(c);
        size.push(count);
    }
    let m = class.len();
    let small: Vec<bool> = size.iter().map(|&s| s < min_size).collect();
    if !small.iter().any(|&s| s) {
        return classes.to_vec();
    }
    // the borders of the small patches: (neighbour, pixel pairs)
    let mut border: Vec<Vec<(u32, u32)>> = vec![vec![]; m];
    for p in 0..n {
        let a = label[p];
        if a == u32::MAX {
            continue;
        }
        forward_neighbours(p, nrows, ncols, eight, |q| {
            let b = label[q];
            if b != u32::MAX && b != a {
                if small[a as usize] {
                    border[a as usize].push((b, 1));
                }
                if small[b as usize] {
                    border[b as usize].push((a, 1));
                }
            }
        });
    }
    let mut parent: Vec<u32> = (0..m as u32).collect();
    let mut heap: BinaryHeap<Reverse<(usize, u32)>> = (0..m as u32)
        .filter(|&x| small[x as usize])
        .map(|x| Reverse((size[x as usize], x)))
        .collect();
    let mut counts: HashMap<u32, u32> = HashMap::new();
    while let Some(Reverse((s, x))) = heap.pop() {
        if parent[x as usize] != x || size[x as usize] != s || s >= min_size {
            continue;
        }
        // the patches around x now, and the border shared with each
        counts.clear();
        let entries = std::mem::take(&mut border[x as usize]);
        for &(b, k) in &entries {
            let r = find(&mut parent, b);
            if r != x {
                *counts.entry(r).or_insert(0) += k;
            }
        }
        let mut around: Vec<(u32, u32)> = counts.iter().map(|(&r, &k)| (r, k)).collect();
        around.sort_unstable();
        let Some(&(to, _)) = around.iter().max_by(|a, b| {
            a.1.cmp(&b.1)
                .then(size[a.0 as usize].cmp(&size[b.0 as usize]))
                .then(class[b.0 as usize].total_cmp(&class[a.0 as usize]))
                .then(b.0.cmp(&a.0))
        }) else {
            continue;
        };
        // x joins `to`, and so do the patches of `to`'s class around x
        let joined: Vec<u32> = std::iter::once(x)
            .chain(
                around
                    .iter()
                    .filter(|&&(r, _)| r != to && class[r as usize] == class[to as usize])
                    .map(|&(r, _)| r),
            )
            .collect();
        for &y in &joined {
            parent[y as usize] = to;
            size[to as usize] += size[y as usize];
            if y == x {
                border[to as usize].extend(around.iter().copied());
            } else {
                let b = std::mem::take(&mut border[y as usize]);
                border[to as usize].extend(b);
            }
        }
        if size[to as usize] < min_size {
            heap.push(Reverse((size[to as usize], to)));
        }
    }
    (0..n)
        .map(|p| {
            if label[p] == u32::MAX {
                f64::NAN
            } else {
                class[find(&mut parent, label[p]) as usize]
            }
        })
        .collect()
}

/// Removes the short excursions of class series: in each pixel's series (pixels x dates) of
/// valid dates, a run of at most `max_length` dates of one class between two runs of another,
/// the same before and after (A B A), takes that class (A A A). The runs are those of the series
/// given (A B C B A with max_length 1: only C, between two B, changes). Missing dates stay
/// missing and do not break a run.
pub fn desawtooth(classes: &[f64], n_pixels: usize, n_dates: usize, max_length: usize, n_jobs: i32) -> Vec<f64> {
    assert_eq!(classes.len(), n_pixels * n_dates, "classes must be pixels x dates");
    let mut out = classes.to_vec();
    parallel::for_each_row(
        &mut out,
        n_dates,
        n_jobs,
        || (Vec::new(), Vec::new()),
        |(valid, runs): &mut (Vec<usize>, Vec<(usize, usize, f64)>), _, row| {
            valid.clear();
            valid.extend((0..row.len()).filter(|&t| !row[t].is_nan()));
            runs.clear();
            for (k, &t) in valid.iter().enumerate() {
                match runs.last_mut() {
                    Some(last) if last.2 == row[t] => last.1 = k + 1,
                    _ => runs.push((k, k + 1, row[t])),
                }
            }
            for r in 1..runs.len().saturating_sub(1) {
                let (before, (a, b, _), after) = (runs[r - 1].2, runs[r], runs[r + 1].2);
                if b - a <= max_length && before == after {
                    for &t in &valid[a..b] {
                        row[t] = before;
                    }
                }
            }
        },
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn majority_removes_salt_and_pepper() {
        let mut m = vec![1.0; 25];
        m[12] = 9.0;
        m[0] = f64::NAN;
        let f = majority(&m, 5, 5, 3, 1, 1);
        assert_eq!(f[12], 1.0);
        assert!(f[0].is_nan());
        // a tie keeps the pixel's class; else the smallest class of the most frequent
        let row = [1.0, 2.0, 2.0, 1.0];
        assert_eq!(majority(&row, 1, 4, 3, 1, 1), vec![1.0, 2.0, 2.0, 1.0]);
        let row = [2.0, 2.0, 9.0, 3.0, 3.0];
        assert_eq!(majority(&row, 1, 5, 5, 1, 1)[2], 2.0);
        // many classes (more than the window's pixels): a column of 1s among distinct classes
        let many: Vec<f64> = (0..100)
            .map(|v| if v % 10 == 5 { 1.0 } else { 1000.0 + v as f64 })
            .collect();
        let f = majority(&many, 10, 10, 3, 1, 1);
        assert_eq!((f[4], f[14], f[0]), (1.0, 1.0, 1000.0));
    }

    #[test]
    fn sieve_merges_small_patches_into_their_neighbour() {
        // 6 x 6: class 1 on the left, 2 on the right; a pixel of 3 inside the 1s, two of 4 on the border
        #[rustfmt::skip]
        let m = vec![
            1., 1., 1., 2., 2., 2.,
            1., 3., 1., 2., 2., 2.,
            1., 1., 1., 4., 2., 2.,
            1., 1., 1., 4., 2., 2.,
            1., 1., 1., 2., 2., 2.,
            1., 1., 1., 2., 2., f64::NAN,
        ];
        let s = sieve(&m, 6, 6, 3, false);
        assert_eq!(s[7], 1.0);
        // the two 4s share 4 pixel sides with the 2s and 2 with the 1s
        assert_eq!((s[15], s[21]), (2.0, 2.0));
        assert!(s[35].is_nan());
        assert_eq!(s.iter().filter(|v| **v == 2.0).count(), 17);
        // a small patch alone stays; min_size 1 changes nothing
        assert_eq!(sieve(&[5.0, f64::NAN], 1, 2, 10, true)[0], 5.0);
        assert_eq!(sieve(&m, 6, 6, 1, true)[7], 3.0);
    }

    #[test]
    fn sieve_joins_the_patches_it_connects() {
        // two patches of class 2 split by two pixels of 3: merged into the first, the 3s join the
        // two into one patch of 10 that stays with min_size 5
        #[rustfmt::skip]
        let m = vec![
            2., 2., 3., 2., 2.,
            2., 2., 3., 2., 2.,
            1., 1., 1., 1., 1.,
        ];
        let s = sieve(&m, 3, 5, 5, false);
        assert_eq!(&s[..10], &[2.0; 10]);
        assert_eq!(&s[10..], &[1.0; 5]);
    }

    #[test]
    fn desawtooth_flattens_excursions() {
        let n = f64::NAN;
        let series = [
            1., 2., 1., 1., 3., 3., 1., //
            1., 2., n, 1., 4., 2., 4., //
            5., 6., 7., 6., 5., 5., 5.,
        ];
        let out = desawtooth(&series, 3, 7, 1, 1);
        assert_eq!(&out[..7], &[1., 1., 1., 1., 3., 3., 1.]);
        assert_eq!(out[7..9], [1., 1.]);
        assert!(out[9].is_nan());
        assert_eq!(&out[10..14], &[1., 4., 4., 4.]);
        assert_eq!(&out[14..], &[5., 6., 6., 6., 5., 5., 5.]);
        let out2 = desawtooth(&series, 3, 7, 2, 1);
        assert_eq!(&out2[..7], &[1.; 7]);
    }

    #[test]
    fn label_segments_mean_median_majority() {
        // Segment 0 (5 pixels, 3 classes) chosen so Mean -> 0, Median -> 1, Majority -> 1
        // p0,p1: [0.9, 0.05, 0.05]; p2,p3,p4: [0.1, 0.48, 0.42]
        #[rustfmt::skip]
        let probs = [
            0.9, 0.9, 0.1, 0.1, 0.1, // class 0
            0.05, 0.05, 0.48, 0.48, 0.48, // class 1
            0.05, 0.05, 0.42, 0.42, 0.42, // class 2
        ];
        let segs = [0; 5];

        let mean_res = label_segments(&probs, &segs, 3, SegmentLabelMethod::Mean, 1);
        assert_eq!(mean_res.classes, vec![0; 5]);
        assert!((mean_res.probability[0] - 0.42).abs() < 1e-12);
        let want_ent_mean = (-0.42 * 0.42f64.ln() - 0.308 * 0.308f64.ln() - 0.272 * 0.272f64.ln()) / 3.0f64.ln();
        assert!((mean_res.entropy[0] - want_ent_mean).abs() < 1e-12);

        let med_res = label_segments(&probs, &segs, 3, SegmentLabelMethod::Median, 1);
        assert_eq!(med_res.classes, vec![1; 5]);
        assert!((med_res.probability[0] - 0.48).abs() < 1e-12);
        // Medians are [0.1, 0.48, 0.42], sum = 1.0
        let want_ent_med = (-0.1 * 0.1f64.ln() - 0.48 * 0.48f64.ln() - 0.42 * 0.42f64.ln()) / 3.0f64.ln();
        assert!((med_res.entropy[0] - want_ent_med).abs() < 1e-12);

        let maj_res = label_segments(&probs, &segs, 3, SegmentLabelMethod::Majority, 1);
        assert_eq!(maj_res.classes, vec![1; 5]);
        assert!((maj_res.probability[0] - 0.6).abs() < 1e-12);
        let want_ent_maj = (-0.4 * 0.4f64.ln() - 0.6 * 0.6f64.ln()) / 3.0f64.ln();
        assert!((maj_res.entropy[0] - want_ent_maj).abs() < 1e-12);

        // Even-length segment for median (average of middle two) & unnormalized entropy
        let even_probs = [
            0.2, 0.4, 0.8, 0.9, // class 0 sorted: 0.2, 0.4, 0.8, 0.9 -> 0.6
            0.3, 0.3, 0.3, 0.3, // class 1 sorted: 0.3 -> 0.3
        ];
        let even_med = label_segments(&even_probs, &[7; 4], 2, SegmentLabelMethod::Median, 1);
        assert_eq!(even_med.classes, vec![0; 4]);
        assert!((even_med.probability[0] - 0.6).abs() < 1e-12);
        // Normalized [0.6, 0.3] -> [2/3, 1/3]
        let p0: f64 = 2.0 / 3.0;
        let p1: f64 = 1.0 / 3.0;
        let want_even_ent = (-p0 * p0.ln() - p1 * p1.ln()) / 2.0f64.ln();
        assert!((even_med.entropy[0] - want_even_ent).abs() < 1e-12);
    }

    #[test]
    fn label_segments_ties_invalid_and_edge_cases() {
        // Tie-breaking: first index wins ties (pixel-level and segment-level)
        let tie_probs = [
            0.5, 0.5, // class 0
            0.5, 0.5, // class 1
            0.0, 0.0, // class 2
        ];
        for method in [
            SegmentLabelMethod::Mean,
            SegmentLabelMethod::Median,
            SegmentLabelMethod::Majority,
        ] {
            let res = label_segments(&tie_probs, &[0, 0], 3, method, 1);
            assert_eq!(res.classes, vec![0, 0]);
        }
        // Majority vote tie: pixel 0 votes 0, pixel 1 votes 1 -> tie -> class 0
        let vote_tie = [
            0.8, 0.2, // class 0
            0.2, 0.8, // class 1
        ];
        let maj_tie = label_segments(&vote_tie, &[1, 1], 2, SegmentLabelMethod::Majority, 1);
        assert_eq!(maj_tie.classes, vec![0, 0]);
        assert!((maj_tie.probability[0] - 0.5).abs() < 1e-12);
        assert!((maj_tie.entropy[0] - 1.0).abs() < 1e-12);

        // NaN pixel inside valid segment receives segment label; all-NaN segment and -1 stay invalid
        let mixed_probs = [
            0.8,
            f64::NAN,
            0.9,
            0.1,
            f64::NAN, // class 0
            0.2,
            0.5,
            0.1,
            0.9,
            0.4, // class 1
        ];
        let mixed_segs = [2, 2, 2, -1, 9];
        let res = label_segments(&mixed_probs, &mixed_segs, 2, SegmentLabelMethod::Mean, 1);
        assert_eq!(res.classes, vec![0, 0, 0, -1, -1]);
        assert!((res.probability[1] - 0.85).abs() < 1e-12);
        assert!(res.entropy[1].is_finite() && (0.0..=1.0).contains(&res.entropy[1]));
        assert!(res.probability[3].is_nan() && res.entropy[3].is_nan());
        assert!(res.probability[4].is_nan() && res.entropy[4].is_nan());

        // Single class -> entropy 0.0; pure one-hot -> entropy +0.0; all-zero -> entropy 0.0
        let single = label_segments(&[0.7, 0.9], &[0, 0], 1, SegmentLabelMethod::Mean, 1);
        assert_eq!(single.classes, vec![0, 0]);
        assert_eq!(single.entropy, vec![0.0, 0.0]);

        let onehot = label_segments(&[1.0, 0.0, 0.0], &[3], 3, SegmentLabelMethod::Mean, 1);
        assert_eq!(onehot.classes, vec![0]);
        assert_eq!(onehot.entropy[0].to_bits(), 0.0f64.to_bits());

        let zeros = label_segments(&[0.0, 0.0], &[3], 2, SegmentLabelMethod::Mean, 1);
        assert_eq!(zeros.classes, vec![0]);
        assert_eq!(zeros.entropy, vec![0.0]);

        // Empty input
        let empty = label_segments(&[], &[], 2, SegmentLabelMethod::Mean, 1);
        assert!(empty.classes.is_empty() && empty.probability.is_empty() && empty.entropy.is_empty());
    }

    #[test]
    fn label_segments_parallel_determinism() {
        let (nk, n_pix) = (4, 600);
        let probs: Vec<f64> = (0..nk * n_pix).map(|i| ((i * 37 + 11) % 100) as f64 / 100.0).collect();
        let segs: Vec<i32> = (0..n_pix)
            .map(|i| if i % 17 == 0 { -1 } else { ((i * 5) % 29) as i32 })
            .collect();
        for method in [
            SegmentLabelMethod::Mean,
            SegmentLabelMethod::Median,
            SegmentLabelMethod::Majority,
        ] {
            let one = label_segments(&probs, &segs, nk, method, 1);
            let many = label_segments(&probs, &segs, nk, method, 4);
            assert_eq!(one.classes, many.classes);
            assert_eq!(
                one.probability.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                many.probability.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                one.entropy.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                many.entropy.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            for (&c, &e) in one.classes.iter().zip(&one.entropy) {
                if c >= 0 {
                    assert!((0.0..=1.0).contains(&e));
                } else {
                    assert!(e.is_nan());
                }
            }
        }
    }
}
