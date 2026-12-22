//! Speckle filters of radar backscatter in linear power: the multitemporal filter of Quegan and Yu, the filter of Lee
//! and his refined filter with edge-aligned windows.
//!
//! Written from the papers: Quegan and Yu (2001, IEEE TGRS 39:2373-2379, the form for uncorrelated channels),
//! J.-S. Lee (1980, IEEE TPAMI 2:165-168) and J.-S. Lee (1981, Computer Graphics and Image Processing 15:380-389) with
//! the eight edge-aligned windows chosen by the gradients of nine 3 x 3 sub-windows, as S1TBX and Lemoine apply them
//! to Sentinel-1.
//!
//! A value is missing if it is NaN, infinite, among `missing` or not positive. The statistics of a window use its valid
//! pixels only, the window truncated at the border of the image. Every window sum adds the columns of the window in
//! the same order (rows first, then columns, no running sum or summed-area table), so a pixel filtered inside a block
//! with a halo of `window / 2` has the same bits as in the whole image.

use crate::parallel::{pool, threads, Shared};
use crate::sample64::{present, Sample64};
use rayon::prelude::*;

/// Rows per job.
const ROWS: usize = 16;

/// The radius of the window of the refined filter (7 x 7).
const REFINED_RADIUS: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    /// Quegan and Yu (2001): the other dates of the series reduce the speckle of each one.
    Quegan,
    /// Lee (1980); `cu2` is the squared coefficient of variation of the speckle, `1 / ENL`.
    Lee { cu2: f64 },
    /// Lee (1981); `cu2 = None` estimates it at each pixel from the 3 x 3 sub-windows.
    RefinedLee { cu2: Option<f64> },
}

#[inline(always)]
fn valid<T: Sample64>(v: T, missing: &[f64]) -> Option<f64> {
    let v = v.to_f64();
    (present(v, missing) && v > 0.0).then_some(v)
}

/// The sums of the windows of radius `r` centred at the row `cy` and the columns `-pad..nx + pad` (all of which may
/// fall outside the image; the window is truncated to it).
#[derive(Default)]
struct Sums {
    cs: Vec<f64>,
    cq: Vec<f64>,
    cn: Vec<u32>,
    s: Vec<f64>,
    q: Vec<f64>,
    n: Vec<u32>,
}

impl Sums {
    #[allow(clippy::too_many_arguments)]
    fn fill<T: Sample64>(
        &mut self,
        plane: &[T],
        ny: usize,
        nx: usize,
        cy: isize,
        r: usize,
        pad: usize,
        missing: &[f64],
    ) {
        self.cs.clear();
        self.cs.resize(nx, 0.0);
        self.cq.clear();
        self.cq.resize(nx, 0.0);
        self.cn.clear();
        self.cn.resize(nx, 0);
        let lo = (cy - r as isize).max(0) as usize;
        let hi = (cy + r as isize + 1).clamp(0, ny as isize) as usize;
        for y in lo..hi.max(lo) {
            for (x, &v) in plane[y * nx..(y + 1) * nx].iter().enumerate() {
                if let Some(v) = valid(v, missing) {
                    self.cs[x] += v;
                    self.cq[x] += v * v;
                    self.cn[x] += 1;
                }
            }
        }
        let w = nx + 2 * pad;
        self.s.clear();
        self.s.resize(w, 0.0);
        self.q.clear();
        self.q.resize(w, 0.0);
        self.n.clear();
        self.n.resize(w, 0);
        for i in 0..w {
            let cx = i as isize - pad as isize;
            let lo = (cx - r as isize).max(0) as usize;
            let hi = (cx + r as isize + 1).clamp(0, nx as isize) as usize;
            let (mut s, mut q, mut n) = (0.0, 0.0, 0);
            for x in lo..hi.max(lo) {
                s += self.cs[x];
                q += self.cq[x];
                n += self.cn[x];
            }
            self.s[i] = s;
            self.q[i] = q;
            self.n[i] = n;
        }
    }
}

/// `m + b (v - m)` with `b = (var - m² cu2) / (1 + cu2) / var`, not below 0; the mean for a window without variance.
#[inline]
fn mmse(v: f64, m: f64, var: f64, cu2: f64) -> f64 {
    if !(var > 0.0) {
        return m;
    }
    let b = ((var - m * m * cu2) / (1.0 + cu2) / var).max(0.0);
    m + b * (v - m)
}

/// The offsets `(dy, dx)` of the eight edge-aligned windows, row by row. Window `2 i` is the lower half of the 7 x 7
/// window (with the centre row) turned clockwise `i` times by 90 degrees, window `2 i + 1` its lower left triangle
/// (with the diagonal) turned the same way.
fn directional_windows() -> [Vec<(isize, isize)>; 8] {
    let r = REFINED_RADIUS as isize;
    std::array::from_fn(|j| {
        let mut offsets = Vec::new();
        for dy in -r..=r {
            for dx in -r..=r {
                // turn the offset back, counterclockwise, and test it against the unturned window
                let (mut y, mut x) = (dy, dx);
                for _ in 0..j / 2 {
                    (y, x) = (-x, y);
                }
                let inside = if j % 2 == 0 { y >= 0 } else { x <= y };
                if inside {
                    offsets.push((dy, dx));
                }
            }
        }
        offsets
    })
}

/// Which of the eight windows lies on the side of the centre, given the means of the nine sub-windows (row by row):
/// across the direction of the strongest of the four gradients, the side whose mean is closer to the centre's.
///
/// The Earth Engine version of this filter (Lemoine's, used by gee_s1_ard) compares the signed differences
/// `a - c > c - b`, not their absolute values, so that for one of the two signs of the contrast it takes the window
/// across the edge.
fn direction(m: &[f64; 9]) -> usize {
    // (sub-window, window) of the two sides: top/bottom, lower left/upper right, left/right, upper left/lower right
    const SIDES: [[(usize, usize); 2]; 4] = [[(1, 4), (7, 0)], [(6, 1), (2, 5)], [(3, 2), (5, 6)], [(0, 3), (8, 7)]];
    let mut k = 0;
    let mut best = -1.0;
    for (i, &[a, b]) in SIDES.iter().enumerate() {
        let g = (m[a.0] - m[b.0]).abs();
        if g > best {
            best = g;
            k = i;
        }
    }
    let [a, b] = SIDES[k];
    if (m[a.0] - m[4]).abs() <= (m[b.0] - m[4]).abs() {
        a.1
    } else {
        b.1
    }
}

/// The mean and variance of the valid pixels at `offsets` around `(y, x)`.
#[allow(clippy::too_many_arguments)]
fn offset_stats<T: Sample64>(
    plane: &[T],
    ny: usize,
    nx: usize,
    y: usize,
    x: usize,
    offsets: &[(isize, isize)],
    missing: &[f64],
) -> (f64, f64) {
    let (mut s, mut q, mut n) = (0.0, 0.0, 0u32);
    for &(dy, dx) in offsets {
        let (yy, xx) = (y as isize + dy, x as isize + dx);
        if yy < 0 || yy >= ny as isize || xx < 0 || xx >= nx as isize {
            continue;
        }
        if let Some(v) = valid(plane[yy as usize * nx + xx as usize], missing) {
            s += v;
            q += v * v;
            n += 1;
        }
    }
    let m = s / n as f64;
    (m, q / n as f64 - m * m)
}

struct Refined {
    windows: [Vec<(isize, isize)>; 8],
    full: Vec<(isize, isize)>,
    rows: [Sums; 3],
}

impl Refined {
    fn new() -> Refined {
        let r = REFINED_RADIUS as isize;
        Refined {
            windows: directional_windows(),
            full: (-r..=r).flat_map(|dy| (-r..=r).map(move |dx| (dy, dx))).collect(),
            rows: Default::default(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn row<T: Sample64>(
        &mut self,
        plane: &[T],
        ny: usize,
        nx: usize,
        y: usize,
        cu2: Option<f64>,
        missing: &[f64],
        out: &mut [f32],
    ) {
        for (i, sums) in self.rows.iter_mut().enumerate() {
            sums.fill(plane, ny, nx, y as isize + 2 * i as isize - 2, 1, 2, missing);
        }
        for x in 0..nx {
            let Some(v) = valid(plane[y * nx + x], missing) else {
                out[x] = f32::NAN;
                continue;
            };
            let mut means = [0.0f64; 9];
            let mut ratios = [0.0f64; 9];
            let mut nr = 0;
            let mut all = true;
            for (i, mean) in means.iter_mut().enumerate() {
                let (sums, c) = (&self.rows[i / 3], x + 2 * (i % 3));
                let n = sums.n[c];
                if n == 0 {
                    all = false;
                    continue;
                }
                let m = sums.s[c] / n as f64;
                *mean = m;
                // the variance of a single value says nothing about the noise
                if n >= 2 {
                    ratios[nr] = (sums.q[c] / n as f64 - m * m).max(0.0) / (m * m);
                    nr += 1;
                }
            }
            let offsets: &[(isize, isize)] = if all {
                &self.windows[direction(&means)]
            } else {
                &self.full
            };
            let (m, var) = offset_stats(plane, ny, nx, y, x, offsets, missing);
            let noise = cu2.or_else(|| {
                let low = &mut ratios[..nr];
                low.sort_unstable_by(f64::total_cmp);
                let k = nr.min(5);
                (k > 0).then(|| low[..k].iter().sum::<f64>() / k as f64)
            });
            out[x] = match noise {
                Some(c) => mmse(v, m, var, c) as f32,
                None => m as f32,
            };
        }
    }
}

/// Filters the series `x` `(date, band, y, x)` of `nt` dates and `nb` bands into `out` (same shape), NaN where the
/// input is missing. `window` is the side of the window (odd; 7 for the refined filter, whatever it says). Quegan's
/// filter uses, at each pixel and band, the dates valid there.
#[allow(clippy::too_many_arguments)]
pub fn speckle_batch<T: Sample64>(
    x: &[T],
    nt: usize,
    nb: usize,
    ny: usize,
    nx: usize,
    method: Method,
    window: usize,
    missing: &[f64],
    out: &mut [f32],
    n_jobs: i32,
) {
    let npix = ny * nx;
    assert_eq!(x.len(), nt * nb * npix);
    assert_eq!(out.len(), x.len());
    assert!(window % 2 == 1, "window must be odd");
    if x.is_empty() {
        return;
    }
    let r = window / 2;
    let quegan = method == Method::Quegan;
    // Quegan's jobs take every date of a band together, the spatial filters' one plane each.
    let planes = if quegan { nb } else { nt * nb };
    let blocks = ny.div_ceil(ROWS);
    let shared = Shared::new(out);
    let job = |j: usize| {
        let (plane, block) = (j / blocks, j % blocks);
        let rows = block * ROWS..((block + 1) * ROWS).min(ny);
        let mut sums = Sums::default();
        // SAFETY: each job writes its own rows of its own planes.
        let row_of = |p: usize, y: usize| unsafe { shared.slice_mut(p * npix + y * nx..p * npix + (y + 1) * nx) };
        match method {
            Method::Quegan => {
                let mut mean = vec![0.0f64; nt * nx];
                let mut value = vec![f64::NAN; nt * nx];
                for y in rows {
                    for t in 0..nt {
                        let p = t * nb + plane;
                        let data = &x[p * npix..(p + 1) * npix];
                        sums.fill(data, ny, nx, y as isize, r, 0, missing);
                        for c in 0..nx {
                            value[t * nx + c] = valid(data[y * nx + c], missing).unwrap_or(f64::NAN);
                            mean[t * nx + c] = sums.s[c] / sums.n[c] as f64;
                        }
                    }
                    for c in 0..nx {
                        let (mut ratio, mut n) = (0.0, 0u32);
                        for t in 0..nt {
                            let v = value[t * nx + c];
                            if !v.is_nan() {
                                ratio += v / mean[t * nx + c];
                                n += 1;
                            }
                        }
                        for t in 0..nt {
                            row_of(t * nb + plane, y)[c] = if value[t * nx + c].is_nan() {
                                f32::NAN
                            } else {
                                (mean[t * nx + c] / n as f64 * ratio) as f32
                            };
                        }
                    }
                }
            }
            Method::Lee { cu2 } => {
                let data = &x[plane * npix..(plane + 1) * npix];
                for y in rows {
                    sums.fill(data, ny, nx, y as isize, r, 0, missing);
                    let o = row_of(plane, y);
                    for c in 0..nx {
                        o[c] = match valid(data[y * nx + c], missing) {
                            Some(v) => {
                                let m = sums.s[c] / sums.n[c] as f64;
                                mmse(v, m, sums.q[c] / sums.n[c] as f64 - m * m, cu2) as f32
                            }
                            None => f32::NAN,
                        };
                    }
                }
            }
            Method::RefinedLee { cu2 } => {
                let data = &x[plane * npix..(plane + 1) * npix];
                let mut refined = Refined::new();
                for y in rows {
                    refined.row(data, ny, nx, y, cu2, missing, row_of(plane, y));
                }
            }
        }
    };
    let jobs = planes * blocks;
    let t = threads(n_jobs).min(jobs);
    if t <= 1 {
        (0..jobs).for_each(job);
    } else {
        pool(t).install(|| (0..jobs).into_par_iter().for_each(job));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample64::rng::Rng;

    fn run(x: &[f64], nt: usize, ny: usize, nx: usize, method: Method, n_jobs: i32) -> Vec<f32> {
        let mut out = vec![0.0f32; x.len()];
        speckle_batch(x, nt, 1, ny, nx, method, 7, &[], &mut out, n_jobs);
        out
    }

    const METHODS: [Method; 3] = [
        Method::Quegan,
        Method::Lee { cu2: 0.2 },
        Method::RefinedLee { cu2: None },
    ];

    #[test]
    fn the_eight_windows() {
        let w = directional_windows();
        for (j, offsets) in w.iter().enumerate() {
            assert_eq!(offsets.len(), 28, "window {j}");
            assert!(offsets.contains(&(0, 0)));
        }
        assert!(w[0].iter().all(|&(dy, _)| dy >= 0) && w[4].iter().all(|&(dy, _)| dy <= 0));
        assert!(w[2].iter().all(|&(_, dx)| dx <= 0) && w[6].iter().all(|&(_, dx)| dx >= 0));
        assert!(w[1].iter().all(|&(dy, dx)| dx <= dy) && w[3].iter().all(|&(dy, dx)| dx + dy <= 0));
        assert!(w[5].iter().all(|&(dy, dx)| dx >= dy) && w[7].iter().all(|&(dy, dx)| dx + dy >= 0));
        // a step between two sides: whichever side the centre is on, its window is taken
        let sides: [([usize; 2], usize, [usize; 3], [usize; 3]); 4] = [
            ([1, 7], 4, [0, 1, 2], [6, 7, 8]), // top, bottom
            ([3, 5], 2, [0, 3, 6], [2, 5, 8]), // left, right
            ([0, 8], 3, [0, 1, 3], [5, 7, 8]), // upper left, lower right
            ([6, 2], 1, [3, 6, 7], [1, 2, 5]), // lower left, upper right
        ];
        for (strongest, window, a, b) in sides {
            for (near, window) in [(a, window), (b, (window + 4) % 8)] {
                let mut m = [2.0f64; 9];
                a.iter()
                    .chain(&b)
                    .for_each(|&i| m[i] = if a.contains(&i) { 1.0 } else { 5.0 });
                (m[strongest[0]], m[strongest[1]]) = (m[strongest[0]] * 0.9, m[strongest[1]] * 1.1);
                m[4] = if near == a { 1.1 } else { 4.9 };
                assert_eq!(direction(&m), window, "{m:?}");
            }
        }
    }

    #[test]
    fn constants_missing_values_and_threads() {
        let (nt, ny, nx) = (3, 40, 11);
        let mut x = vec![2.0f64; nt * ny * nx];
        x[0] = f64::NAN;
        x[1] = 0.0;
        x[2] = -1.0;
        for m in METHODS {
            let out = run(&x, nt, ny, nx, m, 1);
            assert!(out[..3].iter().all(|v| v.is_nan()));
            assert!(out[3..].iter().all(|&v| v == 2.0), "{m:?}");
        }
        let mut rng = Rng::new(3);
        let x: Vec<f64> = (0..nt * ny * nx).map(|_| rng.gamma(4.4)).collect();
        for m in METHODS {
            assert_eq!(run(&x, nt, ny, nx, m, 1), run(&x, nt, ny, nx, m, 4), "{m:?}");
        }
    }

    #[test]
    fn a_block_with_a_halo_has_the_bits_of_the_whole_image() {
        let (ny, nx, y0, y1) = (30, 9, 10, 20);
        let mut rng = Rng::new(5);
        let x: Vec<f64> = (0..ny * nx).map(|_| rng.gamma(2.0)).collect();
        for m in METHODS {
            let whole = run(&x, 1, ny, nx, m, 1);
            let block = run(&x[(y0 - 3) * nx..(y1 + 3) * nx], 1, y1 - y0 + 6, nx, m, 1);
            assert_eq!(block[3 * nx..(3 + y1 - y0) * nx], whole[y0 * nx..y1 * nx], "{m:?}");
        }
    }
}
