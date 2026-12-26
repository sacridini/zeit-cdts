//! Spatial normalization of each date on its own: every pixel is compared with the reference pixels (usually forest)
//! around it, so that what is common to the whole neighbourhood (a drought, a season) disappears from the series and
//! a local change stays (the idea of Hamunyela et al., 2016, Remote Sensing of Environment 172:126-138).
//!
//! The reference is taken either in a window centred on the pixel, truncated at the border of the image, or in square
//! blocks anchored at pixel (0, 0) of the image. With a window it is computed exactly at nodes spaced `step` pixels
//! (rows and columns 0, step, 2 step, ... and the last one) and interpolated bilinearly between them.
//!
//! The input can be a part of a larger image, given by its offset: the nodes and the blocks are those of the whole
//! image, and each window or block holds the same pixels in the same order, so any tiling gives the same bits.
//! A value is missing if it is NaN or infinite.

use crate::parallel::{pool, threads, Shared};
use crate::sample64::Sample64;
use rayon::prelude::*;

/// The fewest clear reference pixels of a window or block that give a reference.
pub const MIN_PIXELS: usize = 25;

/// Rows of output per job of the interpolation.
const ROWS: usize = 16;

/// A float type of input and output.
pub trait Real: Sample64 {
    fn cast(v: f64) -> Self;
}

impl Real for f32 {
    fn cast(v: f64) -> f32 {
        v as f32
    }
}

impl Real for f64 {
    fn cast(v: f64) -> f64 {
        v
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    Difference,
    Ratio,
    /// Only with blocks: (value - mean) / population standard deviation.
    ZScore,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Neighbourhood {
    /// Window of side `window` (odd), computed at nodes every `step` pixels.
    Window { window: usize, step: usize },
    /// Blocks of side `region`.
    Region { region: usize },
}

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub form: Neighbourhood,
    pub method: Method,
    /// 0 to 100, numpy's linear definition (not used by `ZScore`).
    pub percentile: f64,
    /// The share of the reference pixels of a window or block that must be clear.
    pub min_valid: f64,
}

/// Where the input lies in the image and which part of it to compute, in pixels of the image.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    /// Rows and columns of the whole image.
    pub full: (usize, usize),
    /// Row and column of the first pixel of the input.
    pub offset: (usize, usize),
    /// Rows `[0]..[1]` and columns `[2]..[3]` of the output.
    pub out: [usize; 4],
}

/// The input of one date and its labels, both `ny x nx`; a label is the class (1 to `classes`) of a reference pixel
/// and 0 of the others.
struct Plane<'a, T> {
    data: &'a [T],
    labels: &'a [u8],
    nx: usize,
    offset: (usize, usize),
}

/// The buffers of one job.
#[derive(Default)]
struct Buffers {
    values: Vec<Vec<f64>>,
    total: Vec<usize>,
}

impl<T: Real> Plane<'_, T> {
    /// Puts into `b` the clear reference values of each class in the rows `y0..y1` and columns `x0..x1` of the image,
    /// and counts the reference pixels of each.
    fn collect(&self, b: &mut Buffers, classes: usize, y0: usize, y1: usize, x0: usize, x1: usize) {
        b.values.resize_with(classes, Vec::new);
        b.total.clear();
        b.total.resize(classes, 0);
        let (oy, ox) = self.offset;
        let rows = (y0 - oy..y1 - oy).map(|y| y * self.nx + x0 - ox..y * self.nx + x1 - ox);
        if classes == 1 {
            // one class: no branch on the data
            let buf = &mut b.values[0];
            buf.clear();
            buf.resize((y1 - y0) * (x1 - x0), 0.0);
            let (mut n, mut total) = (0, 0);
            for row in rows {
                for (v, &l) in self.data[row.clone()].iter().zip(&self.labels[row]) {
                    let v = v.to_f64();
                    buf[n] = v;
                    total += (l != 0) as usize;
                    n += ((l != 0) & v.is_finite()) as usize;
                }
            }
            buf.truncate(n);
            b.total[0] = total;
        } else {
            b.values.iter_mut().for_each(Vec::clear);
            for row in rows {
                for (v, &l) in self.data[row.clone()].iter().zip(&self.labels[row]) {
                    if l != 0 {
                        let k = l as usize - 1;
                        b.total[k] += 1;
                        let v = v.to_f64();
                        if v.is_finite() {
                            b.values[k].push(v);
                        }
                    }
                }
            }
        }
    }
}

fn enough(clear: usize, total: usize, min_valid: f64) -> bool {
    clear >= MIN_PIXELS && clear as f64 / total as f64 >= min_valid
}

/// numpy's linear percentile of `v` (reordered), which is not empty.
fn percentile(v: &mut [f64], q: f64) -> f64 {
    let h = (v.len() - 1) as f64 * (q / 100.0);
    let k = (h.floor() as usize).min(v.len() - 1);
    let t = h - k as f64;
    let (_, &mut a, above) = v.select_nth_unstable_by(k, f64::total_cmp);
    if t <= 0.0 {
        return a;
    }
    let b = above.iter().copied().min_by(f64::total_cmp).unwrap_or(a);
    let d = b - a;
    if t >= 0.5 {
        b - d * (1.0 - t)
    } else {
        a + d * t
    }
}

/// The mean and population standard deviation (exactly 0 for equal values).
fn mean_std(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    if v.iter().all(|&x| x == v[0]) {
        return (mean, 0.0);
    }
    let var = v.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / n;
    (mean, var.sqrt())
}

/// The nodes of one axis needed by the pixels `lo..hi`: the first and one past the last.
fn node_range(lo: usize, hi: usize, step: usize) -> (usize, usize) {
    (lo / step, (hi - 1).div_ceil(step) + 1)
}

/// The nodes (indices and weights) around pixel `p` of an axis of `len` pixels.
#[inline]
fn around(p: usize, len: usize, step: usize) -> [(usize, f64); 2] {
    let i = p / step;
    let a = i * step;
    if p == a {
        return [(i, 1.0), (i, 0.0)];
    }
    let b = a.saturating_add(step).min(len - 1);
    let f = (p - a) as f64 / (b - a) as f64;
    [(i, 1.0 - f), (i + 1, f)]
}

/// The pixels of the image that the output of `frame` reads: rows `[0]..[1]`, columns `[2]..[3]`.
fn needed(frame: &Frame, form: Neighbourhood) -> [usize; 4] {
    let axis = |lo: usize, hi: usize, len: usize| match form {
        Neighbourhood::Window { window, step } => {
            let (first, end) = node_range(lo, hi, step);
            let last = ((end - 1) * step).min(len - 1);
            (
                (first * step).saturating_sub(window / 2),
                (last + window / 2 + 1).min(len),
            )
        }
        Neighbourhood::Region { region } => (lo / region * region, (hi.div_ceil(region) * region).min(len)),
    };
    let (y0, y1) = axis(frame.out[0], frame.out[1], frame.full.0);
    let (x0, x1) = axis(frame.out[2], frame.out[3], frame.full.1);
    [y0, y1, x0, x1]
}

fn run_jobs(n: usize, n_jobs: i32, job: impl Fn(usize) + Sync + Send) {
    let t = threads(n_jobs).min(n);
    if t <= 1 {
        (0..n).for_each(job);
    } else {
        pool(t).install(|| (0..n).into_par_iter().for_each(job));
    }
}

/// Normalizes the dates `x` `(date, ny, nx)` into `out` `(date, rows, columns)` of `frame.out`, NaN where the input is
/// missing, the pixel has no class or its reference is missing. `class` (ny x nx) is the class of each pixel, 1 to
/// `classes`, 0 for none; `mask` (ny x nx) says which pixels form the reference of their class.
#[allow(clippy::too_many_arguments)]
pub fn normalize<T: Real>(
    x: &[T],
    nt: usize,
    ny: usize,
    nx: usize,
    class: &[u8],
    mask: &[bool],
    classes: usize,
    params: Params,
    frame: Frame,
    out: &mut [T],
    n_jobs: i32,
) {
    let npix = ny * nx;
    let [oy0, oy1, ox0, ox1] = frame.out;
    let (h, w) = (oy1 - oy0, ox1 - ox0);
    assert_eq!(x.len(), nt * npix);
    assert_eq!(class.len(), npix);
    assert_eq!(mask.len(), npix);
    assert_eq!(out.len(), nt * h * w);
    assert!(oy1 <= frame.full.0 && ox1 <= frame.full.1);
    assert!(classes >= 1 && class.iter().all(|&c| c as usize <= classes));
    if out.is_empty() {
        return;
    }
    let [ny0, ny1, nx0, nx1] = needed(&frame, params.form);
    let (top, left) = frame.offset;
    assert!(
        top <= ny0 && ny1 <= top + ny && left <= nx0 && nx1 <= left + nx,
        "the input does not hold the margin of the output"
    );
    let labels: Vec<u8> = class.iter().zip(mask).map(|(&c, &m)| if m { c } else { 0 }).collect();
    let plane = |t: usize| Plane {
        data: &x[t * npix..(t + 1) * npix],
        labels: &labels,
        nx,
        offset: frame.offset,
    };
    let shared = Shared::new(out);
    let value_of = |t: usize, y: usize, x_: usize| x[t * npix + (y - top) * nx + x_ - left].to_f64();
    let class_of = |y: usize, x_: usize| class[(y - top) * nx + x_ - left] as usize;
    let normalized = |v: f64, r: f64| match params.method {
        Method::Ratio if r > 0.0 => v / r,
        Method::Ratio => f64::NAN,
        _ => v - r,
    };

    match params.form {
        Neighbourhood::Window { window, step } => {
            assert!(window % 2 == 1 && step >= 1 && params.method != Method::ZScore);
            let half = window / 2;
            let (full_y, full_x) = frame.full;
            let (i0, i1) = node_range(oy0, oy1, step);
            let (j0, j1) = node_range(ox0, ox1, step);
            let (rows, cols) = (i1 - i0, j1 - j0);
            let nodes = classes * rows * cols;
            // the dates of one batch share the threads, so that only their nodes are held
            let batch = threads(n_jobs).max(1);
            let mut grid = vec![0.0f64; batch.min(nt) * nodes];
            for first in (0..nt).step_by(batch) {
                let dates = batch.min(nt - first);
                {
                    let shared_grid = Shared::new(&mut grid);
                    run_jobs(dates * rows, n_jobs, |job| {
                        let (d, i) = (job / rows, job % rows);
                        let p = plane(first + d);
                        let mut b = Buffers::default();
                        let yc = ((i0 + i) * step).min(full_y - 1);
                        let (y0, y1) = (yc.saturating_sub(half), (yc + half + 1).min(full_y));
                        for j in 0..cols {
                            let xc = ((j0 + j) * step).min(full_x - 1);
                            let (x0, x1) = (xc.saturating_sub(half), (xc + half + 1).min(full_x));
                            p.collect(&mut b, classes, y0, y1, x0, x1);
                            for k in 0..classes {
                                let v = &mut b.values[k];
                                let r = if enough(v.len(), b.total[k], params.min_valid) {
                                    percentile(v, params.percentile)
                                } else {
                                    f64::NAN
                                };
                                let at = d * nodes + (k * rows + i) * cols + j;
                                // SAFETY: each job writes the nodes of its own date and row.
                                unsafe { shared_grid.slice_mut(at..at + 1)[0] = r };
                            }
                        }
                    });
                }
                let blocks = h.div_ceil(ROWS);
                run_jobs(dates * blocks, n_jobs, |job| {
                    let (d, block) = (job / blocks, job % blocks);
                    let t = first + d;
                    let grid = &grid[d * nodes..(d + 1) * nodes];
                    for row in block * ROWS..((block + 1) * ROWS).min(h) {
                        let y = oy0 + row;
                        let at = (t * h + row) * w;
                        // SAFETY: each job writes its own rows of its own date.
                        let o = unsafe { shared.slice_mut(at..at + w) };
                        let ys = around(y, full_y, step);
                        for (c, o) in o.iter_mut().enumerate() {
                            let xx = ox0 + c;
                            let v = value_of(t, y, xx);
                            let k = class_of(y, xx);
                            if !v.is_finite() || k == 0 {
                                *o = T::cast(f64::NAN);
                                continue;
                            }
                            let (mut sum, mut weights) = (0.0, 0.0);
                            for (i, wy) in ys {
                                for (j, wx) in around(xx, full_x, step) {
                                    let weight = wy * wx;
                                    if weight > 0.0 {
                                        let r = grid[((k - 1) * rows + i - i0) * cols + j - j0];
                                        if !r.is_nan() {
                                            sum += weight * r;
                                            weights += weight;
                                        }
                                    }
                                }
                            }
                            *o = T::cast(if weights > 0.0 {
                                normalized(v, sum / weights)
                            } else {
                                f64::NAN
                            });
                        }
                    }
                });
            }
        }
        Neighbourhood::Region { region } => {
            assert!(region >= 1);
            let first = oy0 / region;
            let block_rows = oy1.div_ceil(region) - first;
            run_jobs(nt * block_rows, n_jobs, |job| {
                let (t, i) = (job / block_rows, first + job % block_rows);
                let p = plane(t);
                let mut b = Buffers::default();
                let mut stats = vec![(f64::NAN, f64::NAN); classes];
                let (y0, y1) = (i * region, ((i + 1) * region).min(frame.full.0));
                for j in ox0 / region..ox1.div_ceil(region) {
                    let (x0, x1) = (j * region, ((j + 1) * region).min(frame.full.1));
                    p.collect(&mut b, classes, y0, y1, x0, x1);
                    for (k, s) in stats.iter_mut().enumerate() {
                        let v = &mut b.values[k];
                        *s = if !enough(v.len(), b.total[k], params.min_valid) {
                            (f64::NAN, f64::NAN)
                        } else if params.method == Method::ZScore {
                            mean_std(v)
                        } else {
                            (percentile(v, params.percentile), f64::NAN)
                        };
                    }
                    let (a, z) = (x0.max(ox0), x1.min(ox1));
                    for y in y0.max(oy0)..y1.min(oy1) {
                        let at = (t * h + y - oy0) * w;
                        // SAFETY: each job writes the rows of its own block row of its own date.
                        let o = unsafe { shared.slice_mut(at + a - ox0..at + z - ox0) };
                        for (xx, o) in (a..z).zip(o) {
                            let v = value_of(t, y, xx);
                            let k = class_of(y, xx);
                            *o = T::cast(if !v.is_finite() || k == 0 {
                                f64::NAN
                            } else if params.method == Method::ZScore {
                                let (mean, std) = stats[k - 1];
                                if std > 0.0 {
                                    (v - mean) / std
                                } else {
                                    f64::NAN
                                }
                            } else {
                                normalized(v, stats[k - 1].0)
                            });
                        }
                    }
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample64::rng::Rng;

    fn run(x: &[f64], ny: usize, nx: usize, form: Neighbourhood, frame: Frame, n_jobs: i32) -> Vec<f64> {
        let mut out = vec![0.0; (frame.out[1] - frame.out[0]) * (frame.out[3] - frame.out[2])];
        let params = Params {
            form,
            method: Method::Difference,
            percentile: 50.0,
            min_valid: 0.0,
        };
        let class = vec![1u8; ny * nx];
        let mask = vec![true; ny * nx];
        normalize(x, 1, ny, nx, &class, &mask, 1, params, frame, &mut out, n_jobs);
        out
    }

    #[test]
    fn percentiles() {
        let v = [3.0, 1.0, 4.0, 2.0];
        assert_eq!(percentile(&mut v.clone(), 0.0), 1.0);
        assert_eq!(percentile(&mut v.clone(), 50.0), 2.5);
        assert_eq!(percentile(&mut v.clone(), 100.0), 4.0);
    }

    #[test]
    fn a_part_with_its_margin_has_the_bits_of_the_whole_image() {
        let (ny, nx) = (40, 33);
        let mut rng = Rng::new(7);
        let x: Vec<f64> = (0..ny * nx).map(|_| rng.gamma(2.0)).collect();
        let whole_frame = Frame {
            full: (ny, nx),
            offset: (0, 0),
            out: [0, ny, 0, nx],
        };
        for form in [
            Neighbourhood::Window { window: 9, step: 4 },
            Neighbourhood::Region { region: 7 },
        ] {
            let whole = run(&x, ny, nx, form, whole_frame, 1);
            assert_eq!(whole, run(&x, ny, nx, form, whole_frame, 4));
            let frame = Frame {
                full: (ny, nx),
                offset: (0, 0),
                out: [17, 29, 0, nx],
            };
            let [y0, y1, ..] = needed(&frame, form);
            let part = run(
                &x[y0 * nx..y1 * nx],
                y1 - y0,
                nx,
                form,
                Frame {
                    offset: (y0, 0),
                    ..frame
                },
                1,
            );
            assert_eq!(part, whole[17 * nx..29 * nx], "{form:?}");
        }
    }
}
