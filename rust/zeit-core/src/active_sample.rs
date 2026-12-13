//! 2D spatial active sampling (uncertainty / AOA / high-confidence sampling)
//! with deterministic greedy Chebyshev non-maximum suppression.

use std::borrow::Cow;
use std::collections::HashMap;

use crate::parallel;

/// Selection mode for 2D spatial active sampling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleMode {
    /// Pick highest finite scores spaced apart by at least `window` pixels (e.g. entropy, DI).
    Maximum,
    /// Pick lowest finite scores spaced apart by at least `window` pixels.
    Minimum,
    /// Apply a 2D `window x window` median filter to suppress isolated/border pixels, then pick highest spaced scores.
    Confidence,
}

/// Parameters controlling [`sample_grid`] and [`sample_per_class`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleOptions {
    pub n: usize,
    /// Minimum Chebyshev spacing in pixels (`max(|r1-r2|, |c1-c2|) >= window`). Must be >= 1.
    pub window: usize,
    pub min_value: f64,
    pub max_value: f64,
    pub mode: SampleMode,
    pub n_jobs: i32,
}

impl Default for SampleOptions {
    fn default() -> Self {
        Self {
            n: 100,
            window: 10,
            min_value: f64::NEG_INFINITY,
            max_value: f64::INFINITY,
            mode: SampleMode::Maximum,
            n_jobs: -1,
        }
    }
}

/// A sampled pixel coordinate and its score (median-filtered when `Confidence` filtering ran).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampledPoint {
    pub row: usize,
    pub col: usize,
    pub value: f64,
}

fn validate_grid_and_options(
    score_len: usize,
    mask: Option<&[u8]>,
    nrows: usize,
    ncols: usize,
    opts: &SampleOptions,
) -> Result<usize, String> {
    let n_pixels = nrows
        .checked_mul(ncols)
        .ok_or_else(|| format!("grid dimensions ({nrows}, {ncols}) overflow usize"))?;
    if score_len != n_pixels {
        return Err(format!(
            "score length {score_len} does not match nrows * ncols ({n_pixels})"
        ));
    }
    if let Some(m) = mask {
        if m.len() != n_pixels {
            return Err(format!(
                "mask length {} does not match nrows * ncols ({n_pixels})",
                m.len()
            ));
        }
    }
    if opts.window < 1 {
        return Err(format!("window must be >= 1, got {}", opts.window));
    }
    if opts.min_value.is_nan() || opts.max_value.is_nan() || opts.min_value > opts.max_value {
        return Err(format!(
            "min_value ({}) and max_value ({}) must be non-NaN with min_value <= max_value",
            opts.min_value, opts.max_value
        ));
    }
    Ok(n_pixels)
}

fn median_in_place(buf: &mut [f64]) -> f64 {
    let n = buf.len();
    debug_assert!(n > 0);
    if n == 1 {
        return buf[0];
    }
    let hi = n / 2;
    let (left, mid_hi, _) = buf.select_nth_unstable_by(hi, f64::total_cmp);
    if n % 2 == 1 {
        *mid_hi
    } else {
        let mid_lo = left.iter().copied().max_by(f64::total_cmp).unwrap();
        let sum = mid_lo + *mid_hi;
        if sum.is_finite() {
            0.5 * sum
        } else {
            0.5 * mid_lo + 0.5 * (*mid_hi)
        }
    }
}

fn confidence_median_filter(
    score: &[f64],
    mask: Option<&[u8]>,
    nrows: usize,
    ncols: usize,
    window: usize,
    n_jobs: i32,
) -> Vec<f64> {
    let n_pixels = nrows * ncols;
    let mut filtered = parallel::uninit_f64(n_pixels);
    let rad = window / 2;
    let r_end_max = nrows - 1;
    let c_end_max = ncols - 1;
    let max_win_rows = rad.saturating_mul(2).saturating_add(1).min(nrows);
    let max_win_cols = rad.saturating_mul(2).saturating_add(1).min(ncols);
    let buf_cap = max_win_rows.saturating_mul(max_win_cols);

    parallel::for_each_row(
        &mut filtered,
        ncols,
        n_jobs,
        || Vec::<f64>::with_capacity(buf_cap),
        |buf, r, out_row| {
            let r0 = r.saturating_sub(rad);
            let r1 = r.saturating_add(rad).min(r_end_max);
            let row_off = r * ncols;
            for (c, out_cell) in out_row.iter_mut().enumerate() {
                let idx = row_off + c;
                if !score[idx].is_finite() || mask.is_some_and(|m| m[idx] == 0) {
                    *out_cell = f64::NAN;
                    continue;
                }
                let c0 = c.saturating_sub(rad);
                let c1 = c.saturating_add(rad).min(c_end_max);
                buf.clear();
                for rr in r0..=r1 {
                    let base = rr * ncols;
                    for cc in c0..=c1 {
                        let w_idx = base + cc;
                        let v = score[w_idx];
                        if v.is_finite() && mask.is_none_or(|m| m[w_idx] != 0) {
                            buf.push(v);
                        }
                    }
                }
                *out_cell = median_in_place(buf);
            }
        },
    );
    filtered
}

/// Samples up to `opts.n` points from a 2D row-major score grid `(nrows, ncols)` with
/// deterministic greedy Chebyshev non-maximum suppression (`max(|r1-r2|, |c1-c2|) >= opts.window`).
pub fn sample_grid(
    score: &[f64],
    mask: Option<&[u8]>,
    nrows: usize,
    ncols: usize,
    opts: &SampleOptions,
) -> Result<Vec<SampledPoint>, String> {
    let n_pixels = validate_grid_and_options(score.len(), mask, nrows, ncols, opts)?;
    if opts.n == 0 || nrows == 0 || ncols == 0 {
        return Ok(Vec::new());
    }

    let working: Cow<'_, [f64]> = if opts.mode == SampleMode::Confidence && opts.window >= 3 {
        Cow::Owned(confidence_median_filter(
            score,
            mask,
            nrows,
            ncols,
            opts.window,
            opts.n_jobs,
        ))
    } else {
        Cow::Borrowed(score)
    };
    let values: &[f64] = &working;
    debug_assert_eq!(values.len(), n_pixels);

    let mut candidates: Vec<(usize, usize, f64)> = Vec::new();
    for r in 0..nrows {
        let row_off = r * ncols;
        for c in 0..ncols {
            let idx = row_off + c;
            if mask.is_some_and(|m| m[idx] == 0) {
                continue;
            }
            let v = values[idx];
            if v.is_finite() && opts.min_value <= v && v <= opts.max_value {
                candidates.push((r, c, v));
            }
        }
    }

    match opts.mode {
        SampleMode::Maximum | SampleMode::Confidence => {
            candidates.sort_unstable_by(|a, b| {
                b.2.total_cmp(&a.2)
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| a.1.cmp(&b.1))
            });
        }
        SampleMode::Minimum => {
            candidates.sort_unstable_by(|a, b| {
                a.2.total_cmp(&b.2)
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| a.1.cmp(&b.1))
            });
        }
    }

    let w = opts.window;
    let cap = opts.n.min(candidates.len());
    // At most one accepted point can lie in any w x w cell (r / w, c / w).
    let mut grid: HashMap<(usize, usize), (usize, usize)> = HashMap::with_capacity(cap);
    let mut accepted = Vec::with_capacity(cap);

    for (r, c, v) in candidates {
        let gr = r / w;
        let gc = c / w;
        let mut blocked = false;
        'neighbors: for nr in gr.saturating_sub(1)..=gr + 1 {
            for nc in gc.saturating_sub(1)..=gc + 1 {
                if let Some(&(pr, pc)) = grid.get(&(nr, nc)) {
                    if pr.abs_diff(r) < w && pc.abs_diff(c) < w {
                        blocked = true;
                        break 'neighbors;
                    }
                }
            }
        }
        if !blocked {
            grid.insert((gr, gc), (r, c));
            accepted.push(SampledPoint {
                row: r,
                col: c,
                value: v,
            });
            if accepted.len() == opts.n {
                break;
            }
        }
    }

    Ok(accepted)
}

/// Samples up to `opts.n` points independently per class from a 3D `(n_classes, nrows, ncols)`
/// probability or score array.
pub fn sample_per_class(
    probs: &[f64],
    mask: Option<&[u8]>,
    n_classes: usize,
    nrows: usize,
    ncols: usize,
    opts: &SampleOptions,
) -> Result<Vec<Vec<SampledPoint>>, String> {
    if n_classes == 0 {
        return Err("n_classes must be positive".to_string());
    }
    let n_pixels = nrows
        .checked_mul(ncols)
        .ok_or_else(|| format!("grid dimensions ({nrows}, {ncols}) overflow usize"))?;
    let expected_len = n_classes
        .checked_mul(n_pixels)
        .ok_or_else(|| format!("array dimensions ({n_classes}, {nrows}, {ncols}) overflow usize"))?;
    if probs.len() != expected_len {
        return Err(format!(
            "probs length {} does not match n_classes * nrows * ncols ({expected_len})",
            probs.len()
        ));
    }
    validate_grid_and_options(n_pixels, mask, nrows, ncols, opts)?;

    let mut per_class = Vec::with_capacity(n_classes);
    for k in 0..n_classes {
        let slice = &probs[k * n_pixels..(k + 1) * n_pixels];
        per_class.push(sample_grid(slice, mask, nrows, ncols, opts)?);
    }
    Ok(per_class)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_chebyshev_spacing(points: &[SampledPoint], window: usize) {
        for i in 0..points.len() {
            for j in (i + 1)..points.len() {
                let dr = points[i].row.abs_diff(points[j].row);
                let dc = points[i].col.abs_diff(points[j].col);
                assert!(
                    dr.max(dc) >= window,
                    "points {:?} and {:?} violate window={window}",
                    points[i],
                    points[j]
                );
            }
        }
    }

    #[test]
    fn greedy_ordering_and_chebyshev_spacing() {
        // 5x5 grid with clear peak at (1,1), blocked neighbor (2,2), next valid peak at (1,4), etc.
        #[rustfmt::skip]
        let score = [
            0.1, 0.2, 0.3, 0.2, 0.1,
            0.2, 0.95, 0.85, 0.5, 0.80,
            0.3, 0.88, 0.92, 0.4, 0.6,
            0.1, 0.2, 0.3, 0.70, 0.5,
            0.75, 0.4, 0.3, 0.6, 0.65,
        ];
        let opts = SampleOptions {
            n: 10,
            window: 3,
            mode: SampleMode::Maximum,
            ..Default::default()
        };
        let pts = sample_grid(&score, None, 5, 5, &opts).unwrap();
        assert_chebyshev_spacing(&pts, 3);
        assert_eq!(
            pts,
            vec![
                SampledPoint {
                    row: 1,
                    col: 1,
                    value: 0.95
                },
                SampledPoint {
                    row: 1,
                    col: 4,
                    value: 0.80
                },
                SampledPoint {
                    row: 4,
                    col: 0,
                    value: 0.75
                },
                SampledPoint {
                    row: 4,
                    col: 4,
                    value: 0.65
                },
            ]
        );

        // Tie-breaking by (row, col)
        let tied = [0.5; 9];
        let tie_opts = SampleOptions {
            n: 4,
            window: 2,
            mode: SampleMode::Maximum,
            ..Default::default()
        };
        let tie_pts = sample_grid(&tied, None, 3, 3, &tie_opts).unwrap();
        assert_eq!(
            tie_pts,
            vec![
                SampledPoint {
                    row: 0,
                    col: 0,
                    value: 0.5
                },
                SampledPoint {
                    row: 0,
                    col: 2,
                    value: 0.5
                },
                SampledPoint {
                    row: 2,
                    col: 0,
                    value: 0.5
                },
                SampledPoint {
                    row: 2,
                    col: 2,
                    value: 0.5
                },
            ]
        );
        assert_chebyshev_spacing(&tie_pts, 2);

        // Random-like larger grid verifies spacing invariant across all pairs
        let (nrows, ncols, window) = (40, 50, 4);
        let grid: Vec<f64> = (0..nrows * ncols)
            .map(|i| ((i * 73 + 19) % 1000) as f64 / 1000.0)
            .collect();
        let many = sample_grid(
            &grid,
            None,
            nrows,
            ncols,
            &SampleOptions {
                n: 40,
                window,
                mode: SampleMode::Maximum,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(many.len(), 40);
        assert_chebyshev_spacing(&many, window);
    }

    #[test]
    fn minimum_mode_bounds_and_mask() {
        #[rustfmt::skip]
        let score = [
            f64::NAN, 0.10, 0.20, 0.30,
            0.05,     0.40, 0.50, 0.60,
            0.70,     0.80, 0.15, f64::INFINITY,
            0.90,     0.95, 0.25, 0.12,
        ];
        #[rustfmt::skip]
        let mask = [
            1, 1, 1, 1,
            0, 1, 1, 1, // (1,0)=0.05 masked out
            1, 1, 1, 1,
            1, 1, 1, 0, // (3,3)=0.12 masked out
        ];

        // Minimum mode with mask and min/max bounds
        let min_opts = SampleOptions {
            n: 5,
            window: 2,
            min_value: 0.15,
            max_value: 0.50,
            mode: SampleMode::Minimum,
            n_jobs: 1,
        };
        let min_pts = sample_grid(&score, Some(&mask), 4, 4, &min_opts).unwrap();
        assert_chebyshev_spacing(&min_pts, 2);
        // (0,1)=0.10 below min_value, (1,0)=0.05 masked, (3,3)=0.12 masked, NaN/Inf excluded.
        // Lowest eligible in [0.15, 0.50]: (2,2)=0.15, then (0,2)=0.20 (|0-2|=2 >= 2), then (1,1)=0.40?
        // Wait: (1,1) vs (2,2) has dr=1, dc=1 < 2 -> blocked! (0,2) vs (1,1) also blocked.
        // (3,2)=0.25 vs (2,2)=0.15 blocked. (0,3)=0.30 vs (0,2)=0.20 blocked!
        assert_eq!(
            min_pts,
            vec![
                SampledPoint {
                    row: 2,
                    col: 2,
                    value: 0.15
                },
                SampledPoint {
                    row: 0,
                    col: 2,
                    value: 0.20
                },
            ]
        );

        // Maximum mode with mask and window=1
        let max_opts = SampleOptions {
            n: 3,
            window: 1,
            min_value: 0.10,
            max_value: 0.90,
            mode: SampleMode::Maximum,
            n_jobs: 1,
        };
        let max_pts = sample_grid(&score, Some(&mask), 4, 4, &max_opts).unwrap();
        assert_eq!(
            max_pts,
            vec![
                SampledPoint {
                    row: 3,
                    col: 0,
                    value: 0.90
                },
                SampledPoint {
                    row: 2,
                    col: 1,
                    value: 0.80
                },
                SampledPoint {
                    row: 2,
                    col: 0,
                    value: 0.70
                },
            ]
        );
    }

    #[test]
    fn confidence_mode_suppresses_isolated_spike() {
        // 8x8 grid of low values (0.1), with:
        // - isolated single-pixel spike 0.99 at (1, 1)
        // - sustained 3x3 high-confidence core 0.85 around (5, 5)
        let (nrows, ncols) = (8, 8);
        let mut score = vec![0.1; nrows * ncols];
        score[1 * ncols + 1] = 0.99;
        for r in 4..=6 {
            for c in 4..=6 {
                score[r * ncols + c] = 0.85;
            }
        }
        // Also place a NaN inside the core edge and verify that NaN pixel itself is never sampled
        score[4 * ncols + 4] = f64::NAN;

        let opts = SampleOptions {
            n: 2,
            window: 3,
            min_value: 0.5,
            max_value: 1.0,
            mode: SampleMode::Confidence,
            n_jobs: 1,
        };
        let pts = sample_grid(&score, None, nrows, ncols, &opts).unwrap();
        // Isolated spike at (1, 1) has median 0.1 (< 0.5), so only core pixels qualify.
        // Center (5, 5) sees eight 0.85s and one NaN -> median 0.85!
        assert_eq!(pts.len(), 1);
        assert_eq!(pts[0].value, 0.85);
        assert!(pts[0].row >= 4 && pts[0].row <= 6 && pts[0].col >= 4 && pts[0].col <= 6);
        assert_ne!((pts[0].row, pts[0].col), (4, 4));
    }

    #[test]
    fn confidence_even_window_median_and_masked_neighbors() {
        // 2x2 grid with mask excluding (0, 1); window=3 exercises 2x2 corner window (even count vs odd)
        let score = [0.2, 0.9, 0.8, 0.6];
        let mask = [1, 0, 1, 1];
        // At (0,0): valid in window are [0.2, 0.8, 0.6] -> median 0.6
        // At (1,0): valid in window are [0.2, 0.8, 0.6] -> median 0.6
        // At (1,1): valid in window are [0.2, 0.8, 0.6] -> median 0.6
        // Let's also test an even count: 4 valid values [0.2, 0.4, 0.8, 0.9] in a 2x2 unmasked grid with window=3
        let even_score = [0.2, 0.4, 0.8, 0.9];
        let pts = sample_grid(
            &even_score,
            None,
            2,
            2,
            &SampleOptions {
                n: 1,
                window: 3,
                mode: SampleMode::Confidence,
                n_jobs: 1,
                ..Default::default()
            },
        )
        .unwrap();
        // Every cell has window over all 4 pixels -> median (0.4 + 0.8) / 2 = 0.6, tie-broken to (0, 0)
        assert_eq!(pts.len(), 1);
        assert_eq!(pts[0].row, 0);
        assert_eq!(pts[0].col, 0);
        assert!((pts[0].value - 0.6).abs() < 1e-12);

        // With mask excluding (0, 1)=0.9, at (0, 0) median is 0.6
        let masked_pts = sample_grid(
            &score,
            Some(&mask),
            2,
            2,
            &SampleOptions {
                n: 4,
                window: 3,
                mode: SampleMode::Confidence,
                n_jobs: 1,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            masked_pts,
            vec![SampledPoint {
                row: 0,
                col: 0,
                value: 0.6
            }]
        );
    }

    #[test]
    fn sample_per_class_and_error_cases() {
        // 2 classes on a 3x4 grid
        #[rustfmt::skip]
        let probs = [
            // class 0: sustained core at left
            0.9, 0.9, 0.1, 0.1,
            0.9, 0.9, 0.1, 0.1,
            0.9, 0.9, 0.1, 0.1,
            // class 1: sustained core at right
            0.1, 0.1, 0.8, 0.8,
            0.1, 0.1, 0.8, 0.8,
            0.1, 0.1, 0.8, 0.8,
        ];
        let opts = SampleOptions {
            n: 2,
            window: 3,
            min_value: 0.5,
            max_value: 1.0,
            mode: SampleMode::Confidence,
            n_jobs: 1,
        };
        let per = sample_per_class(&probs, None, 2, 3, 4, &opts).unwrap();
        assert_eq!(per.len(), 2);
        assert_eq!(per[0].len(), 1);
        assert_eq!(
            per[0][0],
            SampledPoint {
                row: 0,
                col: 0,
                value: 0.9
            }
        );
        assert_eq!(per[1].len(), 1);
        assert_eq!(
            per[1][0],
            SampledPoint {
                row: 0,
                col: 2,
                value: 0.8
            }
        );

        // Empty / n == 0 cases
        let empty = sample_grid(
            &[],
            None,
            0,
            0,
            &SampleOptions {
                n: 5,
                window: 3,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(empty.is_empty());
        let zero_n = sample_grid(
            &[0.5; 4],
            None,
            2,
            2,
            &SampleOptions {
                n: 0,
                window: 2,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(zero_n.is_empty());

        // Validation errors
        assert!(sample_grid(&[1.0; 3], None, 2, 2, &SampleOptions::default()).is_err());
        assert!(sample_grid(&[1.0; 4], Some(&[1; 3]), 2, 2, &SampleOptions::default()).is_err());
        assert!(sample_grid(
            &[1.0; 4],
            None,
            2,
            2,
            &SampleOptions {
                window: 0,
                ..Default::default()
            }
        )
        .is_err());
        assert!(sample_grid(
            &[1.0; 4],
            None,
            2,
            2,
            &SampleOptions {
                min_value: f64::NAN,
                ..Default::default()
            }
        )
        .is_err());
        assert!(sample_grid(
            &[1.0; 4],
            None,
            2,
            2,
            &SampleOptions {
                min_value: 0.8,
                max_value: 0.2,
                ..Default::default()
            }
        )
        .is_err());
        assert!(sample_per_class(&probs, None, 0, 3, 4, &opts).is_err());
        assert!(sample_per_class(&probs[..12], None, 2, 3, 4, &opts).is_err());
        assert!(sample_per_class(&probs, Some(&[1; 5]), 2, 3, 4, &opts).is_err());
    }

    #[test]
    fn confidence_parallel_determinism() {
        let (nrows, ncols) = (40, 50);
        let mut score = vec![0.0; nrows * ncols];
        let mut mask = vec![1u8; nrows * ncols];
        for r in 0..nrows {
            for c in 0..ncols {
                let idx = r * ncols + c;
                if (r * 7 + c * 13) % 19 == 0 {
                    score[idx] = f64::NAN;
                } else if (r + c) % 23 == 0 {
                    mask[idx] = 0;
                    score[idx] = 0.99;
                } else {
                    score[idx] = ((r * 31 + c * 17) % 100) as f64 / 100.0;
                }
            }
        }
        let opts1 = SampleOptions {
            n: 25,
            window: 5,
            min_value: 0.2,
            max_value: 0.95,
            mode: SampleMode::Confidence,
            n_jobs: 1,
        };
        let opts4 = SampleOptions { n_jobs: 4, ..opts1 };
        let p1 = sample_grid(&score, Some(&mask), nrows, ncols, &opts1).unwrap();
        let p4 = sample_grid(&score, Some(&mask), nrows, ncols, &opts4).unwrap();
        assert_eq!(p1, p4);
        assert_chebyshev_spacing(&p1, 5);
    }
}
