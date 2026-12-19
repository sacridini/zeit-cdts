//! The noise filter of the quality masks: removes the outliers of a series (observations further from
//! the line between their neighbours than the noise of the series allows) and restores the inliers
//! the quality screening had masked (observations well within the noise).
//!
//! Ported from FORCE (Framework for Operational Radiometric Correction for Environmental
//! monitoring), Copyright (C) 2013-2025 David Frantz, GPL-3.0-or-later,
//! https://github.com/davidfrantz/force, src/modules: higher-level/quality-hl.c (`screen_noise`,
//! ABOVE_NOISE and BELOW_NOISE), as FORCE calls it in tasks-hl.c on the shortest wavelength band
//! (the blue one) of ARD or QAI input, right after the QAI screening.
//!
//! The port is literal, down to what looks like a slip, so that the masks are FORCE's:
//!
//! * The series is `short` (int16, reflectance times 10000) and the days `int` (`ce` of the FORCE
//!   calendar, `year * 365 + doy`, no leap days). The slope `(D - E) / (ce_D - ce_E)` is an
//!   **integer** division (truncated towards zero) and the residual `|M - slope * (ce_M - ce_E) - E|`
//!   is computed in integers as well (M the observation, E its previous and D its next valid
//!   observation), then converted to `float`. The squares are summed and the noise (the root mean
//!   square of the residuals) is computed in `float` (f32).
//! * With `ce_D == ce_E` (two observations on the same day: Sentinel-2A and 2B, or 29 February and
//!   1 March) FORCE uses `|M - (D - E) / 2.0|`: a slip, it should be `(D + E) / 2`. Kept in the
//!   `Force` arithmetic.
//! * The search for the neighbours is stateful: it resumes at the previous `t_left`, not at 0, and
//!   `t_first` is only set where no valid observation to the left was found yet in that scan, so
//!   the end rules (a candidate that is the first or the last observation) depend on that state.
//! * The loop removes the candidate of the largest residual while that residual over the noise is
//!   above `above` and more than 2 residuals are left. With `above = 0` and `below > 0` that is
//!   every iteration, until `n <= 2`: the series is emptied as far as FORCE does. The noise is the
//!   last one computed; if none was (fewer than 2 residuals at the first pass) nothing is restored.
//! * The restoration visits every masked observation that is not no-data and was not removed, with
//!   the neighbours taken from the mask as updated (an observation restored counts as valid for the
//!   next ones), and restores it when its residual over the noise is below `below`. The first and
//!   the last observation are never the middle of a residual, so neither is ever restored.
//! * `above == 0 && below == 0`, or fewer than 3 dates, change nothing.
//!
//! `Arithmetic::Float` differs in the residual only: the slope in f64, `|M - slope * dt - E|`, and
//! `(D + E) / 2` for equal days. Everything else, the f32 sums included, is the same.

use crate::parallel;
use std::sync::atomic::{AtomicU64, Ordering};

/// FORCE's `INT_MAX`, the start value of the noise (as `float`: 2147483648).
const INT_MAX: f32 = i32::MAX as f32;

/// How the residual of an observation against the line of its neighbours is computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arithmetic {
    /// FORCE's: the slope an integer division, and `(D - E) / 2` for the same day.
    Force,
    /// The slope in floating point, and the mean `(D + E) / 2` for the same day.
    Float,
}

impl Arithmetic {
    pub fn parse(s: &str) -> Result<Arithmetic, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "force" => Ok(Arithmetic::Force),
            "float" => Ok(Arithmetic::Float),
            other => Err(format!("arithmetic must be \"force\" or \"float\", got {other:?}")),
        }
    }
}

/// The residual `y_hat` of the observation `m` (day `ce_m`) against its neighbours `e` (before) and
/// `d` (after), as the `float` FORCE stores.
#[inline]
fn residual(arith: Arithmetic, m: i16, e: i16, d: i16, ce_m: i32, ce_e: i32, ce_d: i32) -> f32 {
    if arith == Arithmetic::Force && ce_d != ce_e {
        // int32 where it cannot overflow: |d - e| <= 65535 and |slope| <= |d - e|, so with |dce|, |dt| <= 16384
        // |slope * dt| < 2^30 and the whole expression is below 2^31; the values are those of the i64 below
        let dce = i64::from(ce_d) - i64::from(ce_e);
        let dt = i64::from(ce_m) - i64::from(ce_e);
        if dce.abs() <= 16384 && dt.abs() <= 16384 {
            let (m, e, d) = (i32::from(m), i32::from(e), i32::from(d));
            let r = m - (d - e) / dce as i32 * dt as i32 - e;
            return (r.unsigned_abs() as f64) as f32;
        }
    }
    let (m, e, d) = (i64::from(m), i64::from(e), i64::from(d));
    if ce_d == ce_e {
        let v = match arith {
            Arithmetic::Force => m as f64 - (d - e) as f64 / 2.0,
            Arithmetic::Float => m as f64 - (d + e) as f64 / 2.0,
        };
        v.abs() as f32
    } else {
        let dce = i64::from(ce_d) - i64::from(ce_e);
        let dt = i64::from(ce_m) - i64::from(ce_e);
        match arith {
            // int arithmetic, `/` truncates towards zero as C's; then fabs(int) as double, to float
            Arithmetic::Force => ((m - (d - e) / dce * dt - e) as f64).abs() as f32,
            Arithmetic::Float => (m as f64 - (d - e) as f64 / dce as f64 * dt as f64 - e as f64).abs() as f32,
        }
    }
}

/// One series: `msk` is the mask (updated), `dat` the values, `ce` the days. Returns the number of
/// observations removed and restored.
#[allow(clippy::too_many_arguments)]
fn screen_series(
    dat: &[i16],
    msk: &mut [bool],
    removed: &mut [bool],
    ce: &[i32],
    above: f32,
    below: f32,
    nodata: i16,
    arith: Arithmetic,
) -> (u64, u64) {
    let nt = dat.len();
    let (msk, removed, ce) = (&mut msk[..nt], &mut removed[..nt], &ce[..nt]); // one length, for the bounds checks
    let mut rel_noise = INT_MAX;
    let mut noise = INT_MAX;
    let mut n = nt;
    let (mut nout, mut nadd) = (0u64, 0u64);
    removed.fill(false);

    while rel_noise > above && n > 2 {
        let (mut t_left, mut t_right, mut t_first, mut t_last) = (0usize, 0usize, 0usize, 0usize);
        n = 0;
        let mut maxr = 0f32;
        let mut ssqr = 0f32;
        let mut t_maxr = 0usize;

        for t_mid in 1..nt - 1 {
            if !msk[t_mid] {
                continue;
            }
            let mut valid_left = false;
            let mut valid_right = false;

            // the previous and the next valid observation, the search resuming at t_left
            for (t, &valid) in msk.iter().enumerate().skip(t_left) {
                if !valid {
                    continue;
                }
                if t < t_mid {
                    t_left = t;
                    if !valid_left {
                        t_first = t;
                    }
                    valid_left = true;
                } else if t > t_mid {
                    if !valid_right {
                        t_right = t;
                        t_last = t;
                        valid_right = true;
                    } else {
                        t_last = t;
                        break;
                    }
                }
            }

            if !valid_left || !valid_right {
                continue;
            }

            let y_hat = residual(arith, dat[t_mid], dat[t_left], dat[t_right], ce[t_mid], ce[t_left], ce[t_right]);
            let (m, e, d) = (i32::from(dat[t_mid]), i32::from(dat[t_left]), i32::from(dat[t_right]));
            let mut t_max = t_mid;
            if t_left == t_first && (e - d).abs() > (m - d).abs() {
                t_max = t_left;
            } else if t_right == t_last && (e - d).abs() > (m - e).abs() {
                t_max = t_right;
            }

            if y_hat > maxr {
                maxr = y_hat;
                t_maxr = t_max;
            }
            ssqr += y_hat * y_hat;
            n += 1;
        }

        if n < 2 {
            continue;
        }

        noise = ((ssqr / n as f32) as f64).sqrt() as f32;
        rel_noise = maxr / noise;

        if rel_noise > above {
            msk[t_maxr] = false;
            removed[t_maxr] = true;
            nout += 1;
        }
    }

    if noise == INT_MAX {
        return (nout, nadd);
    }

    let mut t_left = 0usize;
    for t_mid in 1..nt - 1 {
        if msk[t_mid] || dat[t_mid] == nodata || removed[t_mid] {
            continue;
        }
        let mut valid_left = false;
        let mut valid_right = false;
        let mut t_right = 0usize;
        let mut t = t_left;
        while t < nt {
            if msk[t] {
                if t < t_mid {
                    t_left = t;
                    valid_left = true;
                } else if t > t_mid {
                    t_right = t;
                    valid_right = true;
                    break;
                }
            }
            t += 1;
        }
        if !valid_left || !valid_right {
            continue;
        }
        let y_hat = residual(arith, dat[t_mid], dat[t_left], dat[t_right], ce[t_mid], ce[t_left], ce[t_right]);
        rel_noise = y_hat / noise;
        if rel_noise < below {
            msk[t_mid] = true;
            nadd += 1;
        }
    }
    (nout, nadd)
}

fn check(dat: usize, valid: usize, n_pixels: usize, nt: usize, ce: &[i32], above: f32, below: f32) -> Result<(), String> {
    if dat != n_pixels * nt || valid != n_pixels * nt {
        return Err("dat and valid must be n_pixels x nt".into());
    }
    if ce.len() != nt {
        return Err("one day (ce) for each date".into());
    }
    if !(above >= 0.0) || !(below >= 0.0) || !above.is_finite() || !below.is_finite() {
        return Err("above and below must be finite and not negative".into());
    }
    Ok(())
}

/// Pixels per block of `screen_noise_cube`: the block (3 bytes per value: int16 and two masks) stays in the
/// cache of a core while its series are screened.
const BLOCK: usize = 64;

fn check_scale_offset(nt: usize, scale: &[f64], offset: &[f64]) -> Result<(), String> {
    if scale.len() != nt || offset.len() != nt {
        return Err("scale and offset must have length nt".into());
    }
    Ok(())
}

/// Shared 64-pixel L1-cache tile loop for cube-layout noise screening.
#[allow(clippy::too_many_arguments)]
fn screen_noise_cube_with<F>(
    valid: &[bool],
    nt: usize,
    n_pixels: usize,
    ce: &[i32],
    above: f32,
    below: f32,
    nodata: i16,
    arith: Arithmetic,
    n_jobs: i32,
    fill_tile: F,
) -> Result<(Vec<bool>, u64, u64), String>
where
    F: Fn(&mut [i16], usize, usize, usize, usize) + Sync,
{
    check(nt * n_pixels, valid.len(), n_pixels, nt, ce, above, below)?;
    if (above == 0.0 && below == 0.0) || nt < 3 || n_pixels == 0 {
        return Ok((valid.to_vec(), 0, 0));
    }
    let mut out = vec![false; nt * n_pixels];
    let shared = parallel::Shared::new(&mut out);
    let (nout, nadd) = (AtomicU64::new(0), AtomicU64::new(0));
    let n_blocks = n_pixels.div_ceil(BLOCK);
    let work = |(d, m, r): &mut (Vec<i16>, Vec<bool>, Vec<bool>), b: usize| {
        let p0 = b * BLOCK;
        let w = BLOCK.min(n_pixels - p0);
        fill_tile(d, p0, w, nt, n_pixels);
        for t in 0..nt {
            let src_v = &valid[t * n_pixels + p0..][..w];
            for p in 0..w {
                m[p * nt + t] = src_v[p];
            }
        }
        let (mut o, mut a) = (0u64, 0u64);
        for p in 0..w {
            let (po, pa) = screen_series(
                &d[p * nt..(p + 1) * nt],
                &mut m[p * nt..(p + 1) * nt],
                &mut r[..nt],
                ce,
                above,
                below,
                nodata,
                arith,
            );
            o += po;
            a += pa;
        }
        for t in 0..nt {
            // SAFETY: the blocks cover disjoint columns, so these w elements of row t belong to this block only
            let dst = unsafe { shared.slice_mut(t * n_pixels + p0..t * n_pixels + p0 + w) };
            for p in 0..w {
                dst[p] = m[p * nt + t];
            }
        }
        nout.fetch_add(o, Ordering::Relaxed);
        nadd.fetch_add(a, Ordering::Relaxed);
    };
    let init = || (vec![0i16; BLOCK * nt], vec![false; BLOCK * nt], vec![false; nt]);
    let threads = parallel::threads(n_jobs);
    if threads == 1 {
        let mut buf = init();
        (0..n_blocks).for_each(|b| work(&mut buf, b));
    } else {
        use rayon::prelude::*;
        parallel::pool(threads).install(|| (0..n_blocks).into_par_iter().for_each_init(init, |buf, b| work(buf, b)));
    }
    Ok((out, nout.into_inner(), nadd.into_inner()))
}

/// `screen_noise_batch` for the layout of a cube, `dat` and `valid` (nt, pixels) C-order (the time axis
/// first, as `cube.reshape(t, -1)`): no transposition by the caller. The returned mask has the same layout.
/// Each thread takes blocks of pixels, copies them to series (a transposition in a buffer that stays in
/// the cache), screens each series with `screen_series` and writes the masks back; the result is that of
/// `screen_noise_batch` on the transposed arrays.
#[allow(clippy::too_many_arguments)]
pub fn screen_noise_cube(
    dat: &[i16],
    valid: &[bool],
    nt: usize,
    n_pixels: usize,
    ce: &[i32],
    above: f32,
    below: f32,
    nodata: i16,
    arith: Arithmetic,
    n_jobs: i32,
) -> Result<(Vec<bool>, u64, u64), String> {
    if dat.len() != nt * n_pixels {
        return Err("dat and valid must be n_pixels x nt".into());
    }
    screen_noise_cube_with(valid, nt, n_pixels, ce, above, below, nodata, arith, n_jobs, |d, p0, w, nt, n_pixels| {
        for t in 0..nt {
            let src_d = &dat[t * n_pixels + p0..][..w];
            for p in 0..w {
                d[p * nt + t] = src_d[p];
            }
        }
    })
}

/// Zero-copy cube-layout noise screening on `u16` digital numbers with per-date `scale` and `offset`.
/// Pre-folds `s = scale[t] * mult` and `o = offset[t] * mult` once per date and scales `raw as f64 * s + o`
/// in `f64` (avoiding intermediate ULP loss for e.g. Sentinel-2 PB 04.00 `1e-4 * 10000.0 == 1.0`), mapping
/// `raw_nodata` and `NaN` to `nodata`.
#[allow(clippy::too_many_arguments)]
pub fn screen_noise_cube_u16(
    dat: &[u16],
    valid: &[bool],
    nt: usize,
    n_pixels: usize,
    ce: &[i32],
    scale: &[f64],
    offset: &[f64],
    mult: f64,
    raw_nodata: u16,
    above: f32,
    below: f32,
    nodata: i16,
    arith: Arithmetic,
    n_jobs: i32,
) -> Result<(Vec<bool>, u64, u64), String> {
    if dat.len() != nt * n_pixels {
        return Err("dat and valid must be n_pixels x nt".into());
    }
    check_scale_offset(nt, scale, offset)?;
    screen_noise_cube_with(valid, nt, n_pixels, ce, above, below, nodata, arith, n_jobs, |d, p0, w, nt, n_pixels| {
        for t in 0..nt {
            let src_d = &dat[t * n_pixels + p0..][..w];
            let (s_t, o_t) = (scale[t] * mult, offset[t] * mult);
            for p in 0..w {
                let raw = src_d[p];
                d[p * nt + t] = if raw == raw_nodata {
                    nodata
                } else {
                    let x = raw as f64 * s_t + o_t;
                    if x.is_nan() {
                        nodata
                    } else {
                        x.trunc().clamp(-32768.0, 32767.0) as i16
                    }
                };
            }
        }
    })
}

/// Zero-copy cube-layout noise screening on `f32` values with per-date `scale` and `offset`.
/// Pre-folds `s = scale[t] * mult` and `o = offset[t] * mult` once per date and scales `raw as f64 * s + o`
/// in `f64`, mapping non-finite values and optional `raw_nodata` to `nodata`.
#[allow(clippy::too_many_arguments)]
pub fn screen_noise_cube_f32(
    dat: &[f32],
    valid: &[bool],
    nt: usize,
    n_pixels: usize,
    ce: &[i32],
    scale: &[f64],
    offset: &[f64],
    mult: f64,
    has_raw_nodata: bool,
    raw_nodata: f64,
    above: f32,
    below: f32,
    nodata: i16,
    arith: Arithmetic,
    n_jobs: i32,
) -> Result<(Vec<bool>, u64, u64), String> {
    if dat.len() != nt * n_pixels {
        return Err("dat and valid must be n_pixels x nt".into());
    }
    check_scale_offset(nt, scale, offset)?;
    screen_noise_cube_with(valid, nt, n_pixels, ce, above, below, nodata, arith, n_jobs, |d, p0, w, nt, n_pixels| {
        for t in 0..nt {
            let src_d = &dat[t * n_pixels + p0..][..w];
            let (s_t, o_t) = (scale[t] * mult, offset[t] * mult);
            for p in 0..w {
                let raw = src_d[p];
                d[p * nt + t] = if !raw.is_finite() || (has_raw_nodata && (raw as f64) == raw_nodata) {
                    nodata
                } else {
                    let x = raw as f64 * s_t + o_t;
                    if !x.is_finite() {
                        nodata
                    } else {
                        x.trunc().clamp(-32768.0, 32767.0) as i16
                    }
                };
            }
        }
    })
}

/// Zero-copy cube-layout noise screening on `f64` values with per-date `scale` and `offset`.
/// Pre-folds `s = scale[t] * mult` and `o = offset[t] * mult` once per date and scales `raw * s + o`
/// in `f64`, mapping non-finite values and optional `raw_nodata` to `nodata`.
#[allow(clippy::too_many_arguments)]
pub fn screen_noise_cube_f64(
    dat: &[f64],
    valid: &[bool],
    nt: usize,
    n_pixels: usize,
    ce: &[i32],
    scale: &[f64],
    offset: &[f64],
    mult: f64,
    has_raw_nodata: bool,
    raw_nodata: f64,
    above: f32,
    below: f32,
    nodata: i16,
    arith: Arithmetic,
    n_jobs: i32,
) -> Result<(Vec<bool>, u64, u64), String> {
    if dat.len() != nt * n_pixels {
        return Err("dat and valid must be n_pixels x nt".into());
    }
    check_scale_offset(nt, scale, offset)?;
    screen_noise_cube_with(valid, nt, n_pixels, ce, above, below, nodata, arith, n_jobs, |d, p0, w, nt, n_pixels| {
        for t in 0..nt {
            let src_d = &dat[t * n_pixels + p0..][..w];
            let (s_t, o_t) = (scale[t] * mult, offset[t] * mult);
            for p in 0..w {
                let raw = src_d[p];
                d[p * nt + t] = if !raw.is_finite() || (has_raw_nodata && raw == raw_nodata) {
                    nodata
                } else {
                    let x = raw * s_t + o_t;
                    if !x.is_finite() {
                        nodata
                    } else {
                        x.trunc().clamp(-32768.0, 32767.0) as i16
                    }
                };
            }
        }
    })
}

/// The mask after the noise filter of every series: `dat` (pixels, nt) int16 (`nodata` marks a missing
/// value), `valid` (pixels, nt) the mask of the quality screening (true: usable), `ce` the day of each
/// date (FORCE's calendar). Returns the new mask (pixels, nt) and the totals of observations removed
/// and restored. `above` and `below` are the limits of the residual over the noise (FORCE's
/// ABOVE_NOISE and BELOW_NOISE, 3 and 1 by default there); 0 and 0 leaves the mask as it is.
#[allow(clippy::too_many_arguments)]
pub fn screen_noise_batch(
    dat: &[i16],
    valid: &[bool],
    n_pixels: usize,
    nt: usize,
    ce: &[i32],
    above: f32,
    below: f32,
    nodata: i16,
    arith: Arithmetic,
    n_jobs: i32,
) -> Result<(Vec<bool>, u64, u64), String> {
    check(dat.len(), valid.len(), n_pixels, nt, ce, above, below)?;
    let mut out = valid.to_vec();
    if (above == 0.0 && below == 0.0) || nt < 3 || n_pixels == 0 {
        return Ok((out, 0, 0));
    }
    let (nout, nadd) = (AtomicU64::new(0), AtomicU64::new(0));
    parallel::for_each_row(
        &mut out,
        nt,
        n_jobs,
        || vec![false; nt],
        |removed, p, msk| {
            let (o, a) = screen_series(&dat[p * nt..(p + 1) * nt], msk, removed, ce, above, below, nodata, arith);
            nout.fetch_add(o, Ordering::Relaxed);
            nadd.fetch_add(a, Ordering::Relaxed);
        },
    );
    Ok((out, nout.into_inner(), nadd.into_inner()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One series on consecutive days (ce 1, 2, ...), all valid, unless `valid` says otherwise.
    fn run(dat: &[i16], valid: &[bool], ce: &[i32], above: f32, below: f32, arith: Arithmetic) -> (Vec<bool>, u64, u64) {
        screen_noise_batch(dat, valid, 1, dat.len(), ce, above, below, -9999, arith, 1).unwrap()
    }

    fn days(n: usize) -> Vec<i32> {
        (1..=n as i32).collect()
    }

    /// A series of 20 days that alternates 1000 and 1010 (a little noise: a series with none has the noise 0,
    /// and nothing is restored against it).
    fn base() -> Vec<i16> {
        (0..20).map(|i| 1000 + 10 * (i % 2) as i16).collect()
    }

    #[test]
    fn a_spike_is_removed() {
        let mut dat = base();
        dat[5] += 2000;
        let (m, nout, nadd) = run(&dat, &[true; 20], &days(20), 3.0, 1.0, Arithmetic::Force);
        assert!(!m[5]);
        assert_eq!(m.iter().filter(|&&v| v).count(), 19);
        assert_eq!((nout, nadd), (1, 0));
    }

    #[test]
    fn a_dip_is_removed() {
        let mut dat = base();
        dat[7] -= 900;
        let (m, nout, _) = run(&dat, &[true; 20], &days(20), 3.0, 1.0, Arithmetic::Force);
        assert!(!m[7]);
        assert_eq!(nout, 1);
    }

    #[test]
    fn a_masked_coherent_observation_is_restored() {
        let mut dat = base();
        dat[8] += 2000; // a spike
        let mut valid = vec![true; 20];
        valid[4] = false; // 1000 between 1010 and 1010: residual 10, noise 10: not below 1
        valid[5] = false; // 1010 between 1000 and 1000... its neighbours 4 and 6 are 1000 (4 is masked)
        dat[5] = 1005; // exactly on the line of its valid neighbours 3 and 6 (1010 and 1000): residual 0
        let (m, nout, nadd) = run(&dat, &valid, &days(20), 3.0, 1.0, Arithmetic::Force);
        assert!(!m[8], "removed");
        assert!(m[5], "restored");
        assert_eq!((nout, nadd >= 1), (1, true));
    }

    #[test]
    fn nodata_is_never_restored() {
        let mut dat = base();
        dat[8] += 2000;
        dat[5] = -9999;
        let mut valid = vec![true; 20];
        valid[5] = false;
        let (m, _, _) = run(&dat, &valid, &days(20), 3.0, 1.0, Arithmetic::Force);
        assert!(!m[5]);
        assert!(!m[8]);
    }

    #[test]
    fn both_limits_at_zero_or_two_dates_change_nothing() {
        let mut dat = base();
        dat[5] += 2000;
        let valid = vec![true; 20];
        let (m, o, a) = run(&dat, &valid, &days(20), 0.0, 0.0, Arithmetic::Force);
        assert_eq!((m, o, a), (valid.clone(), 0, 0));
        let (m, o, a) = run(&[1000, 5000], &[true, true], &days(2), 3.0, 1.0, Arithmetic::Force);
        assert_eq!((m, o, a), (vec![true, true], 0, 0));
    }

    #[test]
    fn the_first_observation_can_be_the_candidate() {
        // the residual of the first middle is large and the first observation is the far one
        let mut dat = base();
        dat[0] = 5000;
        dat[1] = 1200;
        let (m, nout, _) = run(&dat, &[true; 20], &days(20), 3.0, 1.0, Arithmetic::Force);
        assert!(!m[0], "{m:?}");
        assert!(nout >= 1); // the 1200 next to it may follow in the next pass
    }

    #[test]
    fn the_last_observation_can_be_the_candidate() {
        let mut dat = base();
        dat[19] = 5000;
        dat[18] = 1200;
        let (m, nout, _) = run(&dat, &[true; 20], &days(20), 3.0, 1.0, Arithmetic::Force);
        assert!(!m[19], "{m:?}");
        assert!(nout >= 1);
    }

    #[test]
    fn the_slope_is_an_integer_division_in_force_and_float_otherwise() {
        // E = 0 at ce 0, D = 7 at ce 4, M = 3 at ce 2: the slope 7 / 4 truncates to 1 (force), 1.75 (float)
        let r_force = residual(Arithmetic::Force, 3, 0, 7, 2, 0, 4);
        let r_float = residual(Arithmetic::Float, 3, 0, 7, 2, 0, 4);
        assert_eq!(r_force, 1.0); // |3 - 1 * 2 - 0|
        assert_eq!(r_float, 0.5); // |3 - 1.75 * 2 - 0|
        // truncation towards zero for a negative slope: -7 / 4 = -1
        assert_eq!(residual(Arithmetic::Force, -3, 0, -7, 2, 0, 4), 1.0);
    }

    #[test]
    fn the_same_day_uses_d_minus_e_in_force_and_the_mean_otherwise() {
        // M = 10, E = 4, D = 8 on the same day: |10 - (8 - 4) / 2| = 8 (force), |10 - 6| = 4 (float)
        assert_eq!(residual(Arithmetic::Force, 10, 4, 8, 5, 5, 5), 8.0);
        assert_eq!(residual(Arithmetic::Float, 10, 4, 8, 5, 5, 5), 4.0);
    }

    #[test]
    fn nothing_is_restored_when_no_noise_was_computed() {
        // 3 dates: one residual (n = 1 < 2), the noise stays INT_MAX, the masked one is not restored
        let (m, _, nadd) = run(&[1000, 1000, 1000], &[true, false, true], &days(3), 3.0, 1.0, Arithmetic::Force);
        assert_eq!(m, vec![true, false, true]);
        assert_eq!(nadd, 0);
    }

    #[test]
    fn above_zero_empties_the_series_down_to_two() {
        // FORCE's behaviour: above = 0 removes while any residual is above 0 and n > 2
        let dat: Vec<i16> = vec![1000, 1100, 900, 1300, 800, 1200, 1000];
        let (m, nout, _) = run(&dat, &[true; 7], &days(7), 0.0, 1.0, Arithmetic::Force);
        assert!(m.iter().filter(|&&v| v).count() >= 2);
        assert!(nout >= 1);
    }

    #[test]
    fn rows_are_independent_and_threads_do_not_change_the_result() {
        let nt = 20;
        let b = base();
        let mut dat: Vec<i16> = (0..3).flat_map(|_| b.clone()).collect();
        dat[5] += 3000;
        dat[nt + 9] -= 900;
        let valid = vec![true; nt * 3];
        let ce = days(nt);
        let one = screen_noise_batch(&dat, &valid, 3, nt, &ce, 3.0, 1.0, -9999, Arithmetic::Force, 1).unwrap();
        let four = screen_noise_batch(&dat, &valid, 3, nt, &ce, 3.0, 1.0, -9999, Arithmetic::Force, 4).unwrap();
        assert_eq!(one, four);
        assert!(!one.0[5] && !one.0[nt + 9]);
        assert_eq!(one.1, 2);
    }

    #[test]
    fn the_int32_residual_is_the_int64_one() {
        let mut s = 99u64;
        let mut next = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) as i64
        };
        let ext = [i16::MIN, i16::MAX, 0, -1, 1];
        for i in 0..200_000 {
            let v = |n: &mut dyn FnMut() -> i64| if i % 3 == 0 { ext[(n() % 5) as usize] } else { (n() % 65536 - 32768) as i16 };
            let (m, e, d) = (v(&mut next), v(&mut next), v(&mut next));
            let span = [3i64, 400, 16384, 16385, 40000][(next() % 5) as usize];
            let ce_e = 700000 + (next() % 1000) as i32;
            let ce_d = ce_e + (next() % span) as i32 - (if i % 7 == 0 { span / 2 } else { 0 }) as i32;
            let ce_m = ce_e + (next() % span) as i32 - (if i % 11 == 0 { span / 2 } else { 0 }) as i32;
            let r = residual(Arithmetic::Force, m, e, d, ce_m, ce_e, ce_d);
            let (m, e, d) = (i64::from(m), i64::from(e), i64::from(d));
            let want = if ce_d == ce_e {
                (m as f64 - (d - e) as f64 / 2.0).abs() as f32
            } else {
                let (dce, dt) = (i64::from(ce_d) - i64::from(ce_e), i64::from(ce_m) - i64::from(ce_e));
                ((m - (d - e) / dce * dt - e) as f64).abs() as f32
            };
            assert_eq!(r, want);
        }
    }

    #[test]
    fn the_cube_layout_is_the_batch_transposed() {
        // 150 series (blocks of 64 and a partial one), gaps in the days, noise, spikes and masked dates
        let (nt, np) = (40usize, 150usize);
        let mut s = 12345u64;
        let mut next = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) as i64
        };
        let mut ce = Vec::new();
        let mut day = 730000;
        for _ in 0..nt {
            day += 1 + (next() % 20) as i32 * if next() % 7 == 0 { 2000 } else { 1 }; // some gaps beyond the int32 fast path
            ce.push(day);
        }
        let dat: Vec<i16> = (0..np * nt).map(|_| (1000 + next() % 200 + if next() % 30 == 0 { 3000 } else { 0 }) as i16).collect();
        let valid: Vec<bool> = (0..np * nt).map(|_| next() % 5 != 0).collect();
        let tr = |v: &[bool]| (0..nt).flat_map(|t| (0..np).map(move |p| (t, p))).map(|(t, p)| v[p * nt + t]).collect::<Vec<_>>();
        let tr16 = |v: &[i16]| (0..nt).flat_map(|t| (0..np).map(move |p| (t, p))).map(|(t, p)| v[p * nt + t]).collect::<Vec<_>>();
        for arith in [Arithmetic::Force, Arithmetic::Float] {
            let (m, o, a) = screen_noise_batch(&dat, &valid, np, nt, &ce, 3.0, 1.0, -9999, arith, 1).unwrap();
            for jobs in [1, 3] {
                let (mc, oc, ac) = screen_noise_cube(&tr16(&dat), &tr(&valid), nt, np, &ce, 3.0, 1.0, -9999, arith, jobs).unwrap();
                assert_eq!((tr(&m), o, a), (mc, oc, ac));
            }
        }
    }

    #[test]
    fn scaled_cube_variants_match_i16_cube() {
        let (nt, np) = (16usize, 130usize);
        let mut s = 777u64;
        let mut next = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) as i64
        };
        let ce: Vec<i32> = (0..nt).map(|t| 730000 + t as i32 * 5).collect();
        let scale: Vec<f64> = (0..nt).map(|t| if t % 2 == 0 { 1e-4 } else { 0.0000275 }).collect();
        let offset: Vec<f64> = (0..nt).map(|t| if t % 2 == 0 { 0.0 } else { -0.2 }).collect();
        let mult = 10000.0f64;
        let valid: Vec<bool> = (0..nt * np).map(|_| next() % 5 != 0).collect();

        // u16 parity
        let u16_dat: Vec<u16> = (0..nt * np)
            .map(|i| if i % 37 == 0 { 0 } else { (1000 + next() % 20000) as u16 })
            .collect();
        let i16_from_u16: Vec<i16> = (0..nt)
            .flat_map(|t| {
                let (s_t, o_t) = (scale[t] * mult, offset[t] * mult);
                u16_dat[t * np..(t + 1) * np].iter().map(move |&raw| {
                    if raw == 0 {
                        -9999
                    } else {
                        (raw as f64 * s_t + o_t).trunc().clamp(-32768.0, 32767.0) as i16
                    }
                })
            })
            .collect();
        let want_u16 = screen_noise_cube(&i16_from_u16, &valid, nt, np, &ce, 3.0, 1.0, -9999, Arithmetic::Force, 1).unwrap();
        for jobs in [1, 3] {
            let got = screen_noise_cube_u16(
                &u16_dat, &valid, nt, np, &ce, &scale, &offset, mult, 0, 3.0, 1.0, -9999, Arithmetic::Force, jobs,
            )
            .unwrap();
            assert_eq!(got, want_u16);
        }

        // f32 and f64 parity
        let f32_dat: Vec<f32> = (0..nt * np)
            .map(|i| {
                if i % 41 == 0 {
                    f32::NAN
                } else if i % 53 == 0 {
                    -999.0
                } else {
                    0.05 + (next() % 1000) as f32 * 0.0005
                }
            })
            .collect();
        let f64_dat: Vec<f64> = f32_dat.iter().map(|&v| v as f64).collect();
        let i16_from_f: Vec<i16> = (0..nt)
            .flat_map(|t| {
                let (s_t, o_t) = (scale[t] * mult, offset[t] * mult);
                f64_dat[t * np..(t + 1) * np].iter().map(move |&raw| {
                    if !raw.is_finite() || raw == -999.0 {
                        -9999
                    } else {
                        let x = raw * s_t + o_t;
                        if !x.is_finite() { -9999 } else { x.trunc().clamp(-32768.0, 32767.0) as i16 }
                    }
                })
            })
            .collect();
        let want_f = screen_noise_cube(&i16_from_f, &valid, nt, np, &ce, 3.0, 1.0, -9999, Arithmetic::Force, 1).unwrap();
        for jobs in [1, 3] {
            let got32 = screen_noise_cube_f32(
                &f32_dat, &valid, nt, np, &ce, &scale, &offset, mult, true, -999.0, 3.0, 1.0, -9999,
                Arithmetic::Force, jobs,
            )
            .unwrap();
            let got64 = screen_noise_cube_f64(
                &f64_dat, &valid, nt, np, &ce, &scale, &offset, mult, true, -999.0, 3.0, 1.0, -9999,
                Arithmetic::Force, jobs,
            )
            .unwrap();
            assert_eq!(got32, want_f);
            assert_eq!(got64, want_f);
        }

        // Sentinel-2 PB 04.00 exactness: pre-folding avoids (5100 * 1e-4 - 0.5) * 10000.0 = 99.99999999999998 -> 99.
        let s2_u16 = [5100u16, 1300, 1100, 1200, 1000, 1300]; // (raw * 1e-4 - 0.1) * 10000 -> [4100, 300, 100, 200, 0, 300]
        let s2_scale = [1e-4f64; 6];
        let s2_off = [-0.1f64; 6];
        let s2_ce = [1i32, 2, 3, 4, 5, 6];
        let s2_valid = [true; 6];
        let s2_i16: [i16; 6] = [4100, 300, 100, 200, 0, 300];
        let want_s2 = screen_noise_cube(&s2_i16, &s2_valid, 6, 1, &s2_ce, 3.0, 1.0, -9999, Arithmetic::Force, 1).unwrap();
        let got_s2 = screen_noise_cube_u16(
            &s2_u16, &s2_valid, 6, 1, &s2_ce, &s2_scale, &s2_off, 10000.0, 0, 3.0, 1.0, -9999, Arithmetic::Force, 1,
        )
        .unwrap();
        assert_eq!(got_s2, want_s2);
    }

    #[test]
    fn bad_arguments_are_errors() {
        let e = screen_noise_batch(&[1, 2, 3], &[true; 3], 1, 3, &[1, 2, 3], -1.0, 1.0, -9999, Arithmetic::Force, 1);
        assert!(e.is_err());
        assert!(Arithmetic::parse("x").is_err());
    }
}
