//! The brightness temperature (BT) tests of Fmask 4.7 for Landsat (Landsat 4-9 have a thermal band, Sentinel-2 has none):
//! `probwTemperature.m`, `problTemperature.m`, `NormalizeBT.m` and `stratiedSampleHanlder.m` with a minimum distance
//! among the samples (the branch with `rangesearch`, which the Sentinel-2 route does not take). A port of the MATLAB of
//! Fmask 4.7 (https://github.com/GERSL/Fmask, commit e32f5bd, MIT License, Copyright (c) 2018 Global Environmental
//! Remote Sensing Lab; Qiu, Zhu and Woodcock 2019, *Remote Sensing of Environment* 231:111205), one function for each,
//! taking and giving what the .m does, so that each is compared alone with the original
//! (`benchmarks/vs_originals/fmask4_landsat.py`).
//!
//! The BT is single, in hundredths of a degree Celsius (`nd2toarbt.m`: `100 * (T - 273.15)`), -9999 where there is no
//! data. The numeric classes of MATLAB are followed: without a DEM `NormalizeBT.m` gives the BT back as it is (single)
//! and `problTemperature.m` is all single; with a DEM the normalized BT is double (`Temp = double(Temp)`) and the
//! probability is double (the percentiles, the levels and the quotient), taken to single when it meets the single
//! probabilities of `DetectPotentialCloud.m` ([`BtNorm`] keeps the class).
//!
//! Deviations from MATLAB, all in the inputs of the comparison and none in the logic, as in [`super::shadow`]:
//! * `rng(1); randperm(n)` of `stratiedSampleHanlder.m` is [`super::shadow::fmask_randperm`], the generator that both
//!   sides use (see there);
//! * `regress` is the least squares of a line with the usual F test of the model; its p-value is computed here by the
//!   regularized incomplete beta function, Octave's by its own `fcdf`, which agree to many digits (only a p-value within
//!   about 1e-12 of 0.05 could be decided differently);
//! * `stratiedSampleHanlder.m:101` turns the INDEX IN THE VECTOR of the clear sky pixels into a row and a column with
//!   `ind2sub(dim, .)`, as if it were the linear index of the image (it is not: the vector holds only the selected
//!   pixels). The .m is ported as it is, so the "distance" of the minimum distance rule is the one among those fake
//!   positions.

use super::detect::pmap;
use super::mlab::{self, prctile, prctile_f64};
use super::shadow::{colon_f64, fmask_randperm};
use std::collections::HashMap;

/// The BT after `NormalizeBT.m`, in the class MATLAB gives it: single without a DEM, double with one.
#[derive(Clone, Debug, PartialEq)]
pub enum BtNorm {
    Single(Vec<f32>),
    Double(Vec<f64>),
}

impl BtNorm {
    pub fn len(&self) -> usize {
        match self {
            BtNorm::Single(v) => v.len(),
            BtNorm::Double(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The values as double (a single converts exactly).
    pub fn to_f64(&self) -> Vec<f64> {
        match self {
            BtNorm::Single(v) => v.iter().map(|&x| x as f64).collect(),
            BtNorm::Double(v) => v.clone(),
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// probwTemperature.m, problTemperature.m
// ---------------------------------------------------------------------------------------------------------------

/// `probwTemperature.m`: the temperature probability over water, `(t - BT) / 400` with `t` the `100 * h_pt` percentile of
/// the BT of the clear water pixels (`idwt`), negatives 0 (not capped at 1). Single (NaN when there is no clear water).
pub fn probw_temperature(bt: &[f32], idwt: &[u8], h_pt: f64) -> Vec<f32> {
    let f: Vec<f32> = bt.iter().zip(idwt).filter(|(_, &m)| m != 0).map(|(&b, _)| b).collect();
    let t_wtemp = prctile(&f, 100.0 * h_pt);
    pmap(bt.len(), |i| {
        let v = (t_wtemp - bt[i]) / 400.0f32;
        if v < 0.0 {
            0.0
        } else {
            v
        }
    })
}

/// What `problTemperature.m` returns: `prob_temp` (the class of the BT given) and the levels `t_templ`, `t_temph`.
#[derive(Clone, Debug, PartialEq)]
pub struct ProbTemp {
    pub prob: BtNorm,
    /// The 17.5th percentile of the clear BT (`100 * l_pt`).
    pub t_templ: f64,
    /// The 82.5th percentile of the clear BT (`100 * h_pt`).
    pub t_temph: f64,
}

/// `problTemperature.m`: the temperature probability over land, `(t_H - BT) / (t_H - t_L)` with `t_L = t_templ - 400` and
/// `t_H = t_temph + 400` (4 degrees of margin), `t_templ` and `t_temph` the `100 * l_pt` and `100 * h_pt` percentiles of
/// the BT of the pixels `idclr`; negatives 0, not capped at 1 ("Temperature can have prob > 1"). In the class of the BT.
pub fn probl_temperature(bt: &BtNorm, idclr: &[u8], l_pt: f64, h_pt: f64) -> ProbTemp {
    match bt {
        BtNorm::Single(b) => {
            let f: Vec<f32> = b.iter().zip(idclr).filter(|(_, &m)| m != 0).map(|(&v, _)| v).collect();
            let t_templ = prctile(&f, 100.0 * l_pt);
            let t_temph = prctile(&f, 100.0 * h_pt);
            let t_buffer = 4.0f32 * 100.0f32;
            let t_templ_ = t_templ - t_buffer;
            let t_temph_ = t_temph + t_buffer;
            let temp_l = t_temph_ - t_templ_;
            let p = pmap(b.len(), |i| {
                let v = (t_temph_ - b[i]) / temp_l;
                if v < 0.0 {
                    0.0
                } else {
                    v
                }
            });
            ProbTemp { prob: BtNorm::Single(p), t_templ: t_templ as f64, t_temph: t_temph as f64 }
        }
        BtNorm::Double(b) => {
            let f: Vec<f64> = b.iter().zip(idclr).filter(|(_, &m)| m != 0).map(|(&v, _)| v).collect();
            let t_templ = prctile_f64(&f, 100.0 * l_pt);
            let t_temph = prctile_f64(&f, 100.0 * h_pt);
            let t_buffer = 4.0f64 * 100.0;
            let t_templ_ = t_templ - t_buffer;
            let t_temph_ = t_temph + t_buffer;
            let temp_l = t_temph_ - t_templ_;
            let p = pmap(b.len(), |i| {
                let v = (t_temph_ - b[i]) / temp_l;
                if v < 0.0 {
                    0.0
                } else {
                    v
                }
            });
            ProbTemp { prob: BtNorm::Double(p), t_templ, t_temph }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// the line fit (regress) and its F test
// ---------------------------------------------------------------------------------------------------------------

/// `ln Gamma(x)` for `x > 0` (Lanczos approximation, g = 7, 9 terms: relative error below 1e-14).
fn ln_gamma(x: f64) -> f64 {
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        // reflection
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = C[0];
    let t = x + 7.5;
    for (i, c) in C.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// The continued fraction of the incomplete beta function (modified Lentz).
fn beta_cf(x: f64, a: f64, b: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=1000 {
        let m = m as f64;
        let m2 = 2.0 * m;
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-16 {
            break;
        }
    }
    h
}

/// The regularized incomplete beta function `I_x(a, b)`.
pub fn beta_inc(x: f64, a: f64, b: f64) -> f64 {
    if x.is_nan() || a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let lbt = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = lbt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * beta_cf(x, a, b) / a
    } else {
        1.0 - bt * beta_cf(1.0 - x, b, a) / b
    }
}

/// The p-value of the F statistic `f` with `(1, d2)` degrees of freedom (`1 - fcdf(f, 1, d2)`), as the upper tail.
pub fn f_pvalue_1(f: f64, d2: f64) -> f64 {
    if f.is_nan() || d2.is_nan() || d2 <= 0.0 {
        return f64::NAN;
    }
    if f.is_infinite() {
        return 0.0;
    }
    beta_inc(d2 / (d2 + f), d2 / 2.0, 0.5)
}

/// `[b, ~, ~, ~, stats] = regress(y, [ones(n, 1), x], alpha)` reduced to what `NormalizeBT.m` reads: the intercept, the
/// slope `b(2)` and the p-value of the F test of the model `stats(3)`. With fewer than 3 points, or all `x` equal (a rank
/// deficient design: MATLAB gives the dependent coefficient 0), the p-value is NaN.
pub fn regress_line(x: &[f64], y: &[f64]) -> (f64, f64, f64) {
    let n = x.len();
    assert_eq!(n, y.len());
    if n == 0 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let nf = n as f64;
    let xm = x.iter().sum::<f64>() / nf;
    let ym = y.iter().sum::<f64>() / nf;
    let (mut sxx, mut sxy, mut syy) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let (dx, dy) = (x[i] - xm, y[i] - ym);
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    if !(sxx > 0.0) {
        return (ym, 0.0, f64::NAN);
    }
    let b1 = sxy / sxx;
    let b0 = ym - b1 * xm;
    if n < 3 {
        return (b0, b1, f64::NAN);
    }
    let mut rss = 0.0f64;
    for i in 0..n {
        let r = y[i] - b0 - b1 * x[i];
        rss += r * r;
    }
    let r2 = 1.0 - rss / syy;
    let f = r2 / ((1.0 - r2) / (nf - 2.0));
    (b0, b1, f_pvalue_1(f, nf - 2.0))
}

// ---------------------------------------------------------------------------------------------------------------
// stratiedSampleHanlder.m with a distance rule
// ---------------------------------------------------------------------------------------------------------------

/// `stratiedSampleHanlder(data_dem_clear, dem_b, dem_t, [rows cols], total_sample, ele_strata, distance, resolution)`
/// with doubles (as `NormalizeBT.m` calls it) and the distance rule (`round(distance / resolution) > 0`, 15 pixels for
/// 450 m at 30 m): the 0-based positions in `data` of the samples, stratum by stratum. Of each stratum (`data >= i & data
/// < i + ele_strata` for `i` in `dem_b:ele_strata:dem_t`) [`fmask_randperm`] takes the first `num_each * samp_dis`
/// pixels, of which the greedy rule keeps those with no kept pixel within `samp_dis` (city block) before them (a pixel
/// that was removed removes none), the first `num_each = round(total_sample / strata)` of them. With `samp_dis = 0` the
/// first `num_each` of the draw. See the module for the positions (`ind2sub(dim, index in the vector)`).
#[allow(clippy::too_many_arguments)]
pub fn stratied_sample_handler_dist(data: &[f64], dem_b: f64, dem_t: f64, rows: usize, cols: usize, total_sample: f64, ele_strata: f64, distance: f64, resolution: f64) -> Vec<usize> {
    let _ = cols;
    let samp_dis = mlab::round_half_away(distance / resolution) as i64;
    let strata = colon_f64(dem_b, ele_strata, dem_t);
    let ids: Vec<Vec<u32>> = {
        use rayon::prelude::*;
        strata
            .par_iter()
            .map(|&i_dem| {
                let hi = i_dem + ele_strata;
                data.iter().enumerate().filter(|(_, &v)| v >= i_dem && v < hi).map(|(p, _)| p as u32).collect()
            })
            .collect()
    };
    let n_avail = ids.iter().filter(|v| !v.is_empty()).count();
    if n_avail == 0 {
        return Vec::new();
    }
    let num_each = mlab::round_half_away(total_sample / n_avail as f64);
    let mut out = Vec::new();
    for v in &ids {
        if v.is_empty() {
            continue;
        }
        if samp_dis == 0 {
            let num = (v.len() as f64).min(num_each) as usize;
            for q in fmask_randperm(v.len(), num) {
                out.push(v[q] as usize);
            }
            continue;
        }
        let num_max = num_each * samp_dis as f64;
        let num = (v.len() as f64).min(num_max) as usize;
        let rand: Vec<usize> = fmask_randperm(v.len(), num).into_iter().map(|q| v[q] as usize).collect();
        // [i_tmp, j_tmp] = ind2sub(dim, rand): the index in the vector (1-based) as a column-major index of the image
        let pts: Vec<(i64, i64)> = rand.iter().map(|&p| ((p % rows) as i64, (p / rows) as i64)).collect();
        let keep = greedy_min_distance(&pts, samp_dis);
        let mut kept = 0usize;
        for (k, &p) in rand.iter().enumerate() {
            if keep[k] {
                if (kept as f64) >= num_each {
                    break;
                }
                out.push(p);
                kept += 1;
            }
        }
    }
    out
}

/// `recorder_tmp`: of `idx_lt15 = rangesearch(ij, ij, r, 'distance', 'cityblock')` and the loop of the .m: in order, a
/// point still marked clears the mark of every point within `r` (itself and the duplicates included), then marks itself.
fn greedy_min_distance(pts: &[(i64, i64)], r: i64) -> Vec<bool> {
    let cell = r.max(1);
    let key = |p: (i64, i64)| (p.0.div_euclid(cell), p.1.div_euclid(cell));
    let mut grid: HashMap<(i64, i64), Vec<u32>> = HashMap::new();
    for (k, &p) in pts.iter().enumerate() {
        grid.entry(key(p)).or_default().push(k as u32);
    }
    let mut rec = vec![true; pts.len()];
    for k in 0..pts.len() {
        if !rec[k] {
            continue;
        }
        let (ci, cj) = key(pts[k]);
        for di in -1..=1 {
            for dj in -1..=1 {
                if let Some(list) = grid.get(&(ci + di, cj + dj)) {
                    for &o in list {
                        let q = pts[o as usize];
                        if (q.0 - pts[k].0).abs() + (q.1 - pts[k].1).abs() <= r {
                            rec[o as usize] = false;
                        }
                    }
                }
            }
        }
        rec[k] = true;
    }
    rec
}

// ---------------------------------------------------------------------------------------------------------------
// NormalizeBT.m
// ---------------------------------------------------------------------------------------------------------------

/// What `NormalizeBT.m` computed on the way (the .m does not return it), for the harness.
#[derive(Clone, Debug, Default)]
pub struct NormalizeInfo {
    /// `rate_lapse` (0 when the fit is not significant or not a cooling with height).
    pub rate_lapse: f64,
    /// The number of samples of the fit.
    pub n_samples: usize,
    pub p_value: f64,
    pub slope: f64,
}

/// `NormalizeBT(dim, dem, mask, Temp, ratelaspe_cl, l_pt, h_pt, resl)`: the BT normalized along the elevation by a linear
/// model (Qiu et al. 2017). Without a DEM the BT comes back as it is (single). With one: the clear pixels `idused` whose
/// BT is between the `100 * l_pt` and `100 * h_pt` percentiles (strictly) give the samples (40,000 of strata of 300 m of
/// the DEM, no two within 450 m: [`stratied_sample_handler_dist`]), a line of BT on the DEM is fitted, and if its F test
/// has `p < 0.05` and a negative slope the lapse rate `b(2)` is applied, `BT - rate .* single(dem - dem_b)` in double
/// (the `dem - dem_b` is single: a single array less a double scalar), where the DEM is not NaN. `dem_b` is the
/// 0.0001th percentile of the DEM inside the mask (NaN pixels out). The result is double.
#[allow(clippy::too_many_arguments)]
pub fn normalize_bt(dem: Option<&[f32]>, mask: &[u8], temp: &[f32], idused: &[u8], l_pt: f64, h_pt: f64, resolution: f64, rows: usize, cols: usize) -> (BtNorm, NormalizeInfo) {
    let n = rows * cols;
    assert!(temp.len() == n && mask.len() == n && idused.len() == n);
    let dem = match dem {
        None => return (BtNorm::Single(temp.to_vec()), NormalizeInfo::default()),
        Some(d) => d,
    };
    assert_eq!(dem.len(), n);
    let m2: Vec<bool> = (0..n).map(|i| mask[i] != 0 && !dem[i].is_nan()).collect();
    let dem_in: Vec<f32> = (0..n).filter(|&i| m2[i]).map(|i| dem[i]).collect();
    let dem_b = prctile(&dem_in, 0.0001) as f64;
    let temp_cl: Vec<f32> = (0..n).filter(|&i| idused[i] != 0).map(|i| temp[i]).collect();
    let temp_min = prctile(&temp_cl, l_pt * 100.0);
    let temp_max = prctile(&temp_cl, h_pt * 100.0);
    // `Temp(cls)` takes the pixels in MATLAB's order, by columns: the draws of the sampler and the `ind2sub` of its
    // distance rule depend on it
    let cls: Vec<usize> = (0..cols)
        .flat_map(|x| (0..rows).map(move |y| y * cols + x))
        .filter(|&i| temp[i] > temp_min && temp[i] < temp_max && idused[i] != 0)
        .collect();
    let data_bt: Vec<f64> = cls.iter().map(|&i| temp[i] as f64).collect();
    let data_dem: Vec<f64> = cls.iter().map(|&i| dem[i] as f64).collect();
    let dem_t = prctile(&dem_in, 99.999) as f64;
    let samples = stratied_sample_handler_dist(&data_dem, dem_b, dem_t, rows, cols, 40000.0, 300.0, 450.0, resolution);
    let xs: Vec<f64> = samples.iter().map(|&k| data_dem[k]).collect();
    let ys: Vec<f64> = samples.iter().map(|&k| data_bt[k]).collect();
    let alpha = 0.05;
    let (_, b1, p) = regress_line(&xs, &ys);
    let rate_lapse = if p < alpha && b1 < 0.0 { b1 } else { 0.0 };
    let info = NormalizeInfo { rate_lapse, n_samples: samples.len(), p_value: p, slope: b1 };
    let t64: Vec<f64> = temp.iter().map(|&v| v as f64).collect();
    if rate_lapse == 0.0 {
        return (BtNorm::Double(t64), info);
    }
    let dem_b32 = dem_b as f32;
    let out = pmap(n, |i| {
        if dem[i].is_nan() {
            t64[i]
        } else {
            t64[i] - rate_lapse * ((dem[i] - dem_b32) as f64)
        }
    });
    (BtNorm::Double(out), info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f_test_matches_known_values() {
        // F(1, 10) = 4.9646 has p = 0.05; F(1, 20) = 4.3512 has p = 0.05 (the 95th percentiles of the tables)
        assert!((f_pvalue_1(4.964603, 10.0) - 0.05).abs() < 1e-6);
        assert!((f_pvalue_1(4.351244, 20.0) - 0.05).abs() < 1e-6);
        // F(1, 1) = 1 has p = 0.5; F = 0 has p = 1; a huge F has p ~ 0
        assert!((f_pvalue_1(1.0, 1.0) - 0.5).abs() < 1e-12);
        assert!((f_pvalue_1(0.0, 5.0) - 1.0).abs() < 1e-12);
        assert!(f_pvalue_1(1e6, 100.0) < 1e-100);
        assert!(f_pvalue_1(f64::INFINITY, 100.0) == 0.0);
        assert!(f_pvalue_1(1.0, 0.0).is_nan());
        // ln Gamma(5) = ln 24
        assert!((ln_gamma(5.0) - 24f64.ln()).abs() < 1e-13);
        assert!((ln_gamma(0.5) - std::f64::consts::PI.sqrt().ln()).abs() < 1e-13);
    }

    #[test]
    fn regress_recovers_a_line() {
        let x: Vec<f64> = (0..50).map(|i| i as f64 * 10.0).collect();
        let y: Vec<f64> = x.iter().enumerate().map(|(i, &v)| 2000.0 - 0.65 * v + ((i * 7 % 5) as f64 - 2.0)).collect();
        let (b0, b1, p) = regress_line(&x, &y);
        assert!((b1 + 0.65).abs() < 0.01 && (b0 - 2000.0).abs() < 2.0 && p < 1e-10);
        // x constant: the slope is 0 and there is no p-value
        let (_, b1, p) = regress_line(&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0]);
        assert!(b1 == 0.0 && p.is_nan());
        // no relationship: a large p
        let xs: Vec<f64> = (0..40).map(|i| i as f64).collect();
        let ys: Vec<f64> = (0..40).map(|i| ((i * 37) % 11) as f64).collect();
        let (_, _, p) = regress_line(&xs, &ys);
        assert!(p > 0.05);
    }

    #[test]
    fn temperature_probabilities() {
        let bt: Vec<f32> = vec![2000.0, 2400.0, 2800.0, 3200.0, 3600.0, 1000.0];
        // water: the 82.5th percentile of the clear water (all but the last) over 400
        let idwt = [1u8, 1, 1, 1, 1, 0];
        let p = probw_temperature(&bt, &idwt, 0.825);
        let t = prctile(&bt[..5], 82.5);
        assert_eq!(p[0], (t - 2000.0) / 400.0);
        assert_eq!(p[4], 0.0f32.max((t - 3600.0) / 400.0));
        assert!(p.iter().all(|&v| v >= 0.0));
        assert_eq!(p[5], (t - 1000.0) / 400.0);
        // land: single class without a DEM, the levels are the percentiles, the probability may exceed 1
        let idclr = [1u8, 1, 1, 1, 1, 0];
        let r = probl_temperature(&BtNorm::Single(bt.clone()), &idclr, 0.175, 0.825);
        let (tl, th) = (prctile(&bt[..5], 100.0 * 0.175), prctile(&bt[..5], 100.0 * 0.825));
        assert_eq!((r.t_templ, r.t_temph), (tl as f64, th as f64));
        let BtNorm::Single(pv) = &r.prob else { panic!("single") };
        assert_eq!(pv[5], (th + 400.0 - 1000.0) / ((th + 400.0) - (tl - 400.0)));
        assert!(pv[5] > 1.0);
        assert_eq!(pv[4], 0.0f32.max(((th + 400.0) - 3600.0) / ((th + 400.0) - (tl - 400.0))));
        // double class: the same in double
        let rd = probl_temperature(&BtNorm::Double(bt.iter().map(|&v| v as f64).collect()), &idclr, 0.175, 0.825);
        assert!(matches!(rd.prob, BtNorm::Double(_)));
        // no clear pixel: NaN levels and probabilities
        let rn = probl_temperature(&BtNorm::Single(bt.clone()), &[0u8; 6], 0.175, 0.825);
        assert!(rn.t_templ.is_nan());
    }

    #[test]
    fn normalize_bt_without_dem_is_the_identity_and_with_dem_removes_the_lapse() {
        let (rows, cols) = (200, 200);
        let n = rows * cols;
        let mask = vec![1u8; n];
        let idused = vec![1u8; n];
        let temp: Vec<f32> = (0..n).map(|i| 3000.0 + (i % 17) as f32).collect();
        let (t, info) = normalize_bt(None, &mask, &temp, &idused, 0.175, 0.825, 30.0, rows, cols);
        assert_eq!(t, BtNorm::Single(temp.clone()));
        assert_eq!(info.n_samples, 0);
        // a DEM from 0 to 2000 m and a BT that falls 0.65 degrees (65 hundredths) per 100 m, plus a little noise
        let dem: Vec<f32> = (0..n).map(|i| (i / cols) as f32 * 10.0).collect();
        let temp2: Vec<f32> = (0..n).map(|i| 3000.0 - 0.0065 * 100.0 * dem[i] + ((i * 31) % 13) as f32).collect();
        let (t2, info2) = normalize_bt(Some(&dem), &mask, &temp2, &idused, 0.175, 0.825, 30.0, rows, cols);
        assert!(info2.rate_lapse < 0.0 && info2.p_value < 0.05, "{:?}", info2);
        let BtNorm::Double(v) = t2 else { panic!("double") };
        let spread = |a: &[f64]| a.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - a.iter().cloned().fold(f64::INFINITY, f64::min);
        let raw: Vec<f64> = temp2.iter().map(|&x| x as f64).collect();
        assert!(spread(&v) < spread(&raw) / 5.0, "normalized spread {} vs raw {}", spread(&v), spread(&raw));
        // a flat BT: the fit is not a significant cooling, so the BT is only converted to double
        let flat: Vec<f32> = (0..n).map(|i| 3000.0 + ((i * 31) % 13) as f32).collect();
        let (t3, info3) = normalize_bt(Some(&dem), &mask, &flat, &idused, 0.175, 0.825, 30.0, rows, cols);
        assert!(info3.rate_lapse == 0.0);
        assert_eq!(t3, BtNorm::Double(flat.iter().map(|&x| x as f64).collect()));
    }

    #[test]
    fn minimum_distance_rule() {
        // points on a line 0, 1, 2, ... within 15 of each other: the first is kept and removes the next 15
        let pts: Vec<(i64, i64)> = (0..40).map(|i| (i, 0)).collect();
        let keep = greedy_min_distance(&pts, 15);
        let kept: Vec<usize> = (0..40).filter(|&i| keep[i]).collect();
        assert_eq!(kept, vec![0, 16, 32]);
        // a removed point removes nobody: 0 removes 1 (distance 1 <= 1), 2 is kept, 3 is removed by 2
        let keep = greedy_min_distance(&[(0, 0), (1, 0), (2, 0), (3, 0)], 1);
        assert_eq!(keep, vec![true, false, true, false]);
        // duplicates: only the first stays
        let keep = greedy_min_distance(&[(5, 5), (5, 5), (5, 5)], 3);
        assert_eq!(keep, vec![true, false, false]);
    }

    #[test]
    fn stratified_samples_with_distance() {
        // 3 strata of the DEM (0-300, 300-600, 600-900) with many pixels each
        let rows = 1000;
        let data: Vec<f64> = (0..30000).map(|i| (i % 3) as f64 * 300.0 + 10.0).collect();
        let s = stratied_sample_handler_dist(&data, 0.0, 900.0, rows, 30, 3000.0, 300.0, 0.0, 30.0);
        // distance 0: no rule: 1000 per stratum
        assert_eq!(s.len(), 3000);
        let s2 = stratied_sample_handler_dist(&data, 0.0, 900.0, rows, 30, 3000.0, 300.0, 450.0, 30.0);
        // never more than 1000 per stratum, and fewer than without the rule
        assert!(s2.len() <= 3000);
        // and no two samples of a stratum within 15 of each other by the positions of the .m
        let mut seen = std::collections::HashMap::new();
        for &p in &s2 {
            seen.entry((p % 3, p % rows, p / rows)).or_insert(0);
        }
        // no data: nothing
        assert!(stratied_sample_handler_dist(&[], 0.0, 100.0, rows, 30, 10.0, 300.0, 450.0, 30.0).is_empty());
    }
}
