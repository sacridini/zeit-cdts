//! S-CCD with each pixel's state kept, to go on as new images arrive: `new` makes the state of pixels
//! before any date, `update` takes the new dates alone, `segments` reads the open models. After any
//! split of the dates into updates the columns are the same bytes, and in `f64` the breaks, the open
//! model and the latest anomalies are those of `sccd` with `causal` over the whole series (and the
//! same `max_queue`). There is one loop, the batch's (`advance`): here it starts from the state.
//!
//! A state is one column per variable over a block of pixels: the Kalman filters (`Model`), the
//! counters, the alerts and the anomalies (`State`), and the observations each pixel still needs
//! (`Queue`): with a model, those after the last one in it (at most `conse`); without one, those
//! waiting for it, from the start of the series or from the last break. The arithmetic is in `f64`;
//! an `f32` state is rounded at each observation a model takes, and the values as they arrive.
//!
//! An alert is a break found while monitoring (not the one that ends the segment before the first
//! model, only counted in `n_breaks`). With a `rule`, a break whose median magnitude is red < 0,
//! nir > 0 and swir1 < 0 is a gain of vegetation, any other a loss; one of the two senses is watched,
//! and a later break of the other one is the recovery. Without a rule every break is watched.
//!
//! Dates in the columns are days since 1970-01-01, 0 for none; those given are Python ordinal days.

use super::{advance, latest, single, Carry, Kalman, Monitor, Params, Segment, Work, NUM_C, N_MIN};
use crate::ccdc::{date_order, Ctx, Fit, Series, DATENUM_OFFSET};
use crate::ewmacd::monitor::Real;
use crate::parallel;
use rayon::prelude::*;

/// Values per band of the filter: a (6), the upper triangle of P (21), h, q of the level, the annual
/// and the semiannual cycles, the sum of the squared innovations and the adjusted RMSE.
pub const VALUES_PER_BAND: usize = 33;
/// The modes of a pixel.
pub const WAITING: u8 = 0;
pub const MONITORING: u8 = 1;
pub const FAILED: u8 = 3;
/// The ordinal day of 1970-01-01.
const EPOCH: i32 = 719_163;
/// Pixels a thread takes at a time.
const CHUNK: usize = 256;

/// The Kalman filters of the open models, over `n` pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct Model<R> {
    /// (bands x `VALUES_PER_BAND`) x n, zeros without a model
    pub filter: Vec<R>,
}

/// The observations the pixels keep, one list after the other (their lengths are `State::n_queue`).
#[derive(Clone, Debug, PartialEq)]
pub struct Queue<R> {
    pub day: Vec<u16>,
    /// bands x total
    pub value: Vec<R>,
}

/// The columns of `State`: one value per pixel, and one per band and pixel.
macro_rules! state {
    ($($(#[$doc:meta])* $name:ident: $t:ty = $zero:expr,)*; $($(#[$bdoc:meta])* $band:ident,)*) => {
        /// What changes with the dates, over `n` pixels.
        #[derive(Clone, Debug, PartialEq)]
        pub struct State {
            $($(#[$doc])* pub $name: Vec<$t>,)*
            $($(#[$bdoc])* pub $band: Vec<f32>,)*
        }

        impl State {
            /// `n` pixels of `nb` bands before any date.
            pub fn new(n: usize, nb: usize) -> State {
                State {
                    $($name: vec![$zero; n],)*
                    $($band: vec![0.0; nb * n],)*
                }
            }

            fn pixels(&self) -> usize {
                self.mode.len()
            }

            /// Whether every column has the size of `n` pixels of `nb` bands.
            fn sizes(&self, n: usize, nb: usize) -> bool {
                true $(&& self.$name.len() == n)* $(&& self.$band.len() == nb * n)*
            }

            /// Pixel `px` of `from` as pixel `j`.
            fn copy(&mut self, j: usize, from: &State, px: usize, nb: usize) {
                let (m, n) = (self.pixels(), from.pixels());
                $(self.$name[j] = from.$name[px];)*
                $(for b in 0..nb {
                    self.$band[b * m + j] = from.$band[b * n + px];
                })*
            }

            /// The pixels of `block` from pixel `at` on.
            fn paste(&mut self, at: usize, block: &State, nb: usize) {
                let (n, m) = (self.pixels(), block.pixels());
                $(self.$name[at..at + m].copy_from_slice(&block.$name);)*
                $(for b in 0..nb {
                    self.$band[b * n + at..b * n + at + m].copy_from_slice(&block.$band[b * m..(b + 1) * m]);
                })*
            }
        }
    };
}

state! {
    /// `WAITING` for a model, `MONITORING`, or `FAILED` (a fit failed: no model again)
    mode: u8 = WAITING,
    /// clear observations and observations (Fmask below 2, below 255), saturating
    n_clear: u16 = 0,
    n_images: u16 = 0,
    /// the first and last observations in the open model, and how many are in it
    model_start: u16 = 0,
    model_last: u16 = 0,
    n_obs: u16 = 0,
    /// the loop's place in the queue (1-based): the next window starts after observation `next`,
    /// and the next model at observation `first` (0 with a model)
    next: u16 = N_MIN as u16,
    first: u16 = 1,
    /// observations in the queue
    n_queue: u16 = 0,
    last_break: u16 = 0,
    /// models started, and breaks
    n_models: u16 = 0,
    n_breaks: u16 = 0,
    /// the last clear observation
    last_date: u16 = 0,
    /// the latest observations that depart from the model, as `Monitor`
    n_anomalies: u8 = 0,
    anomaly_start: u16 = 0,
    anomaly_statistic: f32 = f32::NAN,
    last_statistic: f32 = f32::NAN,
    /// the latest break of the watched sense: its date and that of the observation that confirmed it
    loss_date: u16 = 0,
    loss_confirm: u16 = 0,
    /// the first break of the other sense after it
    recovered: u16 = 0,
    ;
    /// bands x n
    anomaly_magnitude,
    /// bands x n
    loss_magnitude,
}

/// Which breaks are alerts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Alerts {
    /// breaks before this ordinal day are no alert (0: none is left out)
    pub from: i32,
    /// the bands red, nir and swir1, which tell a gain from a loss; without them every break is watched
    pub rule: Option<[usize; 3]>,
    /// watch the gains instead of the losses
    pub gain: bool,
}

impl Alerts {
    /// The break of `seg` (datenum), confirmed at datenum `confirmed`, into pixel `j` of `state`.
    fn take(&self, state: &mut State, j: usize, seg: &Segment, confirmed: f64) {
        let t_break = seg.t_break - DATENUM_OFFSET;
        let watched = match self.rule {
            Some([red, nir, swir1]) => {
                let m = &seg.magnitude;
                (m[red] < 0.0 && m[nir] > 0.0 && m[swir1] < 0.0) == self.gain
            }
            None => true,
        };
        if !watched {
            if state.loss_date[j] > 0 && state.recovered[j] == 0 {
                state.recovered[j] = day_of(seg.t_break as f64);
            }
        } else if t_break >= self.from {
            let m = state.pixels();
            state.loss_date[j] = day_of(seg.t_break as f64);
            state.loss_confirm[j] = day_of(confirmed);
            state.recovered[j] = 0;
            for (b, &v) in seg.magnitude.iter().enumerate() {
                state.loss_magnitude[b * m + j] = v as f32;
            }
        }
    }
}

/// The column day of a datenum (0 stays 0).
fn day_of(datenum: f64) -> u16 {
    if datenum > 0.0 {
        (datenum as i32 - DATENUM_OFFSET - EPOCH) as u16
    } else {
        0
    }
}

/// The datenum of a column day (0 stays 0).
fn datenum_of(day: u16) -> f64 {
    if day > 0 {
        f64::from(i32::from(day) + EPOCH + DATENUM_OFFSET)
    } else {
        0.0
    }
}

/// The filter of pixel `px` of `n` into `kf` and `adj_rmse`, its models from `start` to `last`.
fn unpack<R: Real>(filter: &[R], n: usize, px: usize, start: f64, last: f64, obs: i32, at: &mut Carry) {
    at.kf.clear();
    for (b, adj_rmse) in at.adj_rmse.iter_mut().enumerate() {
        let mut row = b * VALUES_PER_BAND;
        let mut next = || {
            row += 1;
            filter[(row - 1) * n + px].to_f64()
        };
        let mut a = [0.0; NUM_C];
        a.iter_mut().for_each(|v| *v = next());
        let mut p = [[0.0; NUM_C]; NUM_C];
        for i in 0..NUM_C {
            for j in i..NUM_C {
                p[i][j] = next();
                p[j][i] = p[i][j];
            }
        }
        let h = next();
        let (q0, q1, q2) = (next(), next(), next());
        let ss = next();
        *adj_rmse = next();
        at.kf.push(Kalman {
            a,
            p,
            h,
            q: [q0, 0.0, q1, q1, q2, q2],
            t_ref: start,
            t_last: last,
            ss,
            n: obs,
        });
    }
}

/// `at`'s filters into pixel `j` of the `m` of `filter`.
fn pack<R: Real>(at: &Carry, filter: &mut [R], m: usize, j: usize) {
    for (b, (k, &adj_rmse)) in at.kf.iter().zip(&at.adj_rmse).enumerate() {
        let mut row = b * VALUES_PER_BAND;
        let mut put = |v: f64| {
            filter[row * m + j] = R::from_f64(v);
            row += 1;
        };
        k.a.iter().for_each(|&v| put(v));
        for i in 0..NUM_C {
            for l in i..NUM_C {
                put(k.p[i][l]);
            }
        }
        for v in [k.h, k.q[0], k.q[2], k.q[4], k.ss, adj_rmse] {
            put(v);
        }
    }
}

/// The model, state and queue of `n` pixels of `nb` bands before any date.
pub fn new<R: Real>(n: usize, nb: usize) -> (Model<R>, State, Queue<R>) {
    let model = Model {
        filter: vec![R::from_f64(0.0); nb * VALUES_PER_BAND * n],
    };
    let queue = Queue {
        day: Vec::new(),
        value: Vec::new(),
    };
    (model, State::new(n, nb), queue)
}

/// Whether the columns are of `n` pixels of `nb` bands and can be read without going out of bounds.
fn check<R: Real>(model: &Model<R>, state: &State, queue: &Queue<R>, n: usize, nb: usize) -> Result<(), String> {
    if model.filter.len() != nb * VALUES_PER_BAND * n || !state.sizes(n, nb) {
        return Err(format!("the model and the state must be of {n} pixels and {nb} bands"));
    }
    let total: usize = state.n_queue.iter().map(|&q| usize::from(q)).sum();
    if queue.day.len() != total || queue.value.len() != nb * total {
        return Err(format!(
            "the queue must hold the {total} observations of state['n_queue'], it has {}",
            queue.day.len()
        ));
    }
    for px in 0..n {
        let (next, first) = (state.next[px], state.first[px]);
        let ok = match state.mode[px] {
            WAITING => first >= 1 && next >= first,
            MONITORING => next <= 1 && state.n_obs[px] > 0,
            FAILED => true,
            _ => false,
        };
        if !ok {
            return Err(format!(
                "pixel {px}: mode {}, next {next} and first {first} disagree (a damaged state)",
                state.mode[px]
            ));
        }
    }
    Ok(())
}

/// The pixels of one thread's turn: their columns and queues (`value` by observation, then band).
struct Block<R> {
    filter: Vec<R>,
    state: State,
    day: Vec<u16>,
    value: Vec<R>,
}

/// What a thread reuses from pixel to pixel: the pixel's series (the observations of its queue and
/// the new clear ones) and the loop's buffers.
struct Scratch {
    sdate: Vec<f64>,
    terms: Vec<[f64; 8]>,
    line: Vec<f64>,
    seen: Vec<(i32, i32)>,
    d: Vec<usize>,
    value: Vec<f64>,
    at: Carry,
    work: Work,
    mon: Monitor,
}

/// The inputs of `update`, common to its pixels.
struct Input<'a, R> {
    model: &'a Model<R>,
    state: &'a State,
    queue: &'a Queue<R>,
    /// the start of each pixel's queue
    offset: Vec<usize>,
    values: &'a [f64],
    qa: &'a [i32],
    nb: usize,
    /// the column day of each new date
    days: Vec<u16>,
    /// the datenums and terms of the dates of the queues and of the new ones, and where a day is in them
    sdate: Vec<f64>,
    terms: Vec<[f64; 8]>,
    index: Vec<u32>,
    p: &'a Params,
    alerts: Alerts,
}

impl<R: Real> Input<'_, R> {
    /// Pixel `px` as pixel `j` of `out`.
    fn pixel(&self, c: &Ctx, w: &mut Scratch, px: usize, out: &mut Block<R>, j: usize) {
        let (nb, n, nt) = (self.nb, self.state.pixels(), self.days.len());
        let m = out.state.pixels();
        let state = self.state;
        let (from, len) = (self.offset[px], usize::from(state.n_queue[px]));
        let total = self.queue.day.len();
        let failed = state.mode[px] == FAILED;

        w.sdate.clear();
        w.terms.clear();
        w.line.clear();
        w.seen.clear();
        // the new observations: the counts, and the clear ones
        let (mut n_clr, mut n_all) = (i32::from(state.n_clear[px]), i32::from(state.n_images[px]));
        for k in from..from + len {
            let i = self.index[usize::from(self.queue.day[k])] as usize;
            w.sdate.push(self.sdate[i]);
            w.terms.push(self.terms[i]);
            w.line.extend((0..nb).map(|b| self.queue.value[b * total + k].to_f64()));
            w.seen.push((-1, -1)); // never read
        }
        let mut last_date = state.last_date[px];
        for t in 0..nt {
            let (mut nan, mut ok) = (false, true);
            w.value.clear();
            for b in 0..nb {
                let v = R::from_f64(self.values[(px * nb + b) * nt + t]).to_f64();
                nan |= v.is_nan();
                ok = ok && v > self.p.valid_min && v < self.p.valid_max;
                w.value.push(v);
            }
            let qa = if nan { 255 } else { self.qa[px * nt + t] };
            n_clr += (qa < 2) as i32;
            n_all += (qa < 255) as i32;
            if ok && qa < 2 {
                last_date = self.days[t];
                let i = self.index[usize::from(self.days[t])] as usize;
                w.sdate.push(self.sdate[i]);
                w.terms.push(self.terms[i]);
                w.line.extend_from_slice(&w.value);
                w.seen.push((n_clr, n_all));
            }
        }
        let rows = w.sdate.len();

        // without a new clear observation (or a model ever again) only the counts change
        if failed || rows == len {
            out.state.copy(j, state, px, nb);
            for row in 0..nb * VALUES_PER_BAND {
                out.filter[row * m + j] = self.model.filter[row * n + px];
            }
            for k in from..from + len {
                out.day.push(self.queue.day[k]);
                out.value.extend((0..nb).map(|b| self.queue.value[b * total + k]));
            }
        }
        out.state.n_clear[j] = n_clr.min(i32::from(u16::MAX)) as u16;
        out.state.n_images[j] = n_all.min(i32::from(u16::MAX)) as u16;
        out.state.last_date[j] = last_date;
        if failed || rows == len {
            return;
        }

        let at = &mut w.at;
        at.i = i32::from(state.next[px]);
        at.i_start = i32::from(state.first[px]);
        at.last_assim = 0;
        at.n_fc = i32::from(state.n_models[px]);
        at.last_break = datenum_of(state.last_break[px]);
        if state.mode[px] == MONITORING {
            let (start, last) = (datenum_of(state.model_start[px]), datenum_of(state.model_last[px]));
            unpack(&self.model.filter, n, px, start, last, i32::from(state.n_obs[px]), at);
        } else {
            at.kf.clear();
        }
        // the alerts so far, which the loop's breaks change
        let block = &mut out.state;
        block.n_breaks[j] = state.n_breaks[px];
        block.loss_date[j] = state.loss_date[px];
        block.loss_confirm[j] = state.loss_confirm[px];
        block.recovered[j] = state.recovered[px];
        for b in 0..nb {
            block.loss_magnitude[b * m + j] = state.loss_magnitude[b * n + px];
        }

        w.d.clear();
        w.d.extend(0..rows);
        let s = Series {
            sdate: &w.sdate,
            terms: &w.terms,
            line: &w.line,
            qa: &[],
        };
        let alerts = self.alerts;
        let done = advance(
            &s,
            c,
            self.p,
            &w.seen,
            &mut w.d,
            at,
            &mut w.work,
            None,
            &mut |seg, confirmed| {
                block.n_breaks[j] = block.n_breaks[j].saturating_add(1);
                if let Some(confirmed) = confirmed {
                    alerts.take(block, j, &seg, confirmed);
                }
            },
        );
        block.n_models[j] = at.n_fc as u16;
        block.last_break[j] = day_of(at.last_break);
        if done.is_err() {
            // the batch would fail at the same observation: no model, and none later
            block.mode[j] = FAILED;
            block.next[j] = 0;
            block.first[j] = 0;
            return;
        }

        let kept = if let Some(k) = at.kf.first() {
            block.mode[j] = MONITORING;
            block.model_start[j] = day_of(k.t_ref);
            block.model_last[j] = day_of(k.t_last);
            block.n_obs[j] = k.n as u16;
            debug_assert!((0..=1).contains(&(at.i - at.last_assim)));
            block.next[j] = (at.i - at.last_assim) as u16;
            block.first[j] = 0;
            pack(at, &mut out.filter, m, j);
            let base = at.last_assim as usize;
            let mon = &mut w.mon;
            mon.n_anomalies = 0;
            mon.anomaly_start = 0;
            mon.anomaly_statistic = f64::NAN;
            mon.last_statistic = f64::NAN;
            mon.anomaly_magnitude.clear();
            mon.anomaly_magnitude.resize(nb, 0.0);
            let (peek, scale) = (&mut w.work.peek, &mut w.work.scale);
            latest(&s, c, &at.kf, &at.adj_rmse, &w.d[base..], peek, scale, mon);
            block.n_anomalies[j] = mon.n_anomalies as u8;
            block.anomaly_start[j] = day_of(f64::from(mon.anomaly_start));
            block.anomaly_statistic[j] = mon.anomaly_statistic as f32;
            block.last_statistic[j] = mon.last_statistic as f32;
            for (b, &v) in mon.anomaly_magnitude.iter().enumerate() {
                block.anomaly_magnitude[b * m + j] = v as f32;
            }
            base
        } else {
            // the queue starts at the series' start, or at the last change
            let base = if at.n_fc == 0 {
                0
            } else {
                super::first_at_or_after(&s, &w.d, at.last_break) - 1
            };
            block.mode[j] = WAITING;
            block.next[j] = (at.i - base) as u16;
            block.first[j] = (at.i_start - base) as u16;
            base as usize
        };
        let queue = &w.d[kept..];
        block.n_queue[j] = queue.len() as u16;
        for &r in queue {
            out.day.push(day_of(s.sdate[r]));
            out.value
                .extend(s.line[r * nb..(r + 1) * nb].iter().map(|&v| R::from_f64(v)));
        }
    }
}

/// Takes the new `dates` (Python ordinal days, increasing and after those already used) of the pixels
/// of `state`: `values` [pixels][bands][dates] and `qa` [pixels][dates] as in `sccd_batch`. The
/// parameters are those of `sccd` with `causal` (whatever `p.causal` says). Returns the new model,
/// state and queue.
#[allow(clippy::too_many_arguments)]
pub fn update<R: Real>(
    model: &Model<R>,
    state: &State,
    queue: &Queue<R>,
    values: &[f64],
    qa: &[i32],
    dates: &[i32],
    nb: usize,
    p: &Params,
    alerts: &Alerts,
    n_jobs: i32,
) -> Result<(Model<R>, State, Queue<R>), String> {
    let p = Params {
        causal: true,
        ..p.clone()
    };
    if !(1..=i32::from(u8::MAX)).contains(&p.conse) {
        return Err(format!("conse must be from 1 to 255, got {}", p.conse));
    }
    p.check()?;
    if nb == 0 {
        return Err("no band".to_string());
    }
    if alerts.rule.is_some_and(|r| r.iter().any(|&b| b >= nb)) {
        return Err("rule band index out of range".to_string());
    }
    let (n, nt) = (state.pixels(), dates.len());
    check(model, state, queue, n, nb)?;
    if values.len() != n * nb * nt || qa.len() != n * nt {
        return Err("values must be [pixels, bands, dates] and qa [pixels, dates]".to_string());
    }
    let last = EPOCH + i32::from(u16::MAX);
    if let Some(&d) = dates.iter().find(|&&d| d <= EPOCH || d > last) {
        return Err(format!(
            "dates are ordinal days after 1970-01-01 ({EPOCH}) and up to {last}, got {d}"
        ));
    }
    if dates.windows(2).any(|w| w[1] <= w[0]) {
        return Err("the dates must be strictly increasing".to_string());
    }
    let cp = p.ccdc();
    let c = Ctx::new(&cp, nb)?;

    // the terms of each distinct date, once
    let days: Vec<u16> = dates.iter().map(|&d| (d - EPOCH) as u16).collect();
    let mut index = vec![u32::MAX; 1 << 16];
    for &day in queue.day.iter().chain(&days) {
        index[usize::from(day)] = 0;
    }
    let mut distinct = Vec::new();
    for (day, i) in index.iter_mut().enumerate() {
        if *i == 0 {
            *i = distinct.len() as u32;
            distinct.push(day as i32 + EPOCH);
        }
    }
    let (_, sdate, terms) = date_order(&distinct);

    let mut offset = Vec::with_capacity(n);
    let mut total = 0;
    for &q in &state.n_queue {
        offset.push(total);
        total += usize::from(q);
    }
    let input = Input {
        model,
        state,
        queue,
        offset,
        values,
        qa,
        nb,
        days,
        sdate,
        terms,
        index,
        p: &p,
        alerts: *alerts,
    };

    let scratch = || Scratch {
        sdate: Vec::new(),
        terms: Vec::new(),
        line: Vec::new(),
        seen: Vec::new(),
        d: Vec::new(),
        value: Vec::with_capacity(nb),
        at: Carry {
            compact: std::mem::size_of::<R>() == std::mem::size_of::<f32>(),
            ..Carry::new(nb)
        },
        work: Work::new(nb, p.conse),
        mon: Monitor::default(),
    };
    let block = |w: &mut Scratch, chunk: usize| {
        let lo = chunk * CHUNK;
        let m = CHUNK.min(n - lo);
        let (model, state, _) = new::<R>(m, nb);
        let mut out = Block {
            filter: model.filter,
            state,
            day: Vec::new(),
            value: Vec::new(),
        };
        for j in 0..m {
            input.pixel(&c, w, lo + j, &mut out, j);
        }
        out
    };
    let chunks = n.div_ceil(CHUNK);
    let threads = parallel::threads(n_jobs);
    let blocks: Vec<Block<R>> = if threads == 1 || chunks < 2 {
        let mut w = scratch();
        (0..chunks).map(|k| block(&mut w, k)).collect()
    } else {
        parallel::pool(threads).install(|| (0..chunks).into_par_iter().map_init(scratch, block).collect())
    };

    let (mut new_model, mut new_state, mut new_queue) = new::<R>(n, nb);
    let total: usize = blocks.iter().map(|b| b.day.len()).sum();
    new_queue.day.reserve_exact(total);
    new_queue.value = vec![R::from_f64(0.0); nb * total];
    for (k, out) in blocks.iter().enumerate() {
        let (lo, m) = (k * CHUNK, out.state.pixels());
        for row in 0..nb * VALUES_PER_BAND {
            new_model.filter[row * n + lo..row * n + lo + m].copy_from_slice(&out.filter[row * m..(row + 1) * m]);
        }
        new_state.paste(lo, &out.state, nb);
        let from = new_queue.day.len();
        for (i, v) in out.value.chunks_exact(nb).enumerate() {
            for b in 0..nb {
                new_queue.value[b * total + from + i] = v[b];
            }
        }
        new_queue.day.extend_from_slice(&out.day);
    }
    Ok((new_model, new_state, new_queue))
}

/// The open model of each pixel, as a `Segment` of `sccd`: NaN and 0 without one.
#[derive(Clone, Debug, Default)]
pub struct Segments {
    /// ordinal days of the first and last observations in the model
    pub t_start: Vec<i32>,
    pub t_end: Vec<i32>,
    pub num_obs: Vec<i32>,
    /// pixels x bands x 6, on CCDC's time axis
    pub coefs: Vec<f64>,
    /// pixels x bands
    pub rmse: Vec<f64>,
}

pub fn segments<R: Real>(model: &Model<R>, state: &State, nb: usize) -> Fit<Segments> {
    let n = state.pixels();
    if model.filter.len() != nb * VALUES_PER_BAND * n || !state.sizes(n, nb) {
        return Err("the model and the state must be of the same pixels and bands");
    }
    let mut out = Segments {
        t_start: vec![0; n],
        t_end: vec![0; n],
        num_obs: vec![0; n],
        coefs: vec![f64::NAN; n * nb * NUM_C],
        rmse: vec![f64::NAN; n * nb],
    };
    let mut at = Carry::new(nb);
    for px in 0..n {
        if state.mode[px] != MONITORING {
            continue;
        }
        let (start, last) = (datenum_of(state.model_start[px]), datenum_of(state.model_last[px]));
        unpack(&model.filter, n, px, start, last, i32::from(state.n_obs[px]), &mut at);
        out.t_start[px] = i32::from(state.model_start[px]) + EPOCH;
        out.t_end[px] = i32::from(state.model_last[px]) + EPOCH;
        out.num_obs[px] = i32::from(state.n_obs[px]);
        for (b, k) in at.kf.iter().enumerate() {
            out.coefs[(px * nb + b) * NUM_C..(px * nb + b + 1) * NUM_C].copy_from_slice(&k.coefs());
            out.rmse[px * nb + b] = k.rmse();
        }
    }
    Ok(out)
}

// keep the rounding of the loop and of the values the same
const _: fn(f64) -> f64 = single;

#[cfg(test)]
mod tests {
    use super::super::{sccd, status};
    use super::*;
    use crate::ccdc::W;

    struct Rng(u64);

    impl Rng {
        /// uniform in [0, 1)
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() * n as f64) as usize
        }
    }

    const BASE: [f64; 6] = [400.0, 700.0, 500.0, 3000.0, 1500.0, 700.0];
    /// what a loss of vegetation adds to each band
    const LOSS: [f64; 6] = [150.0, 200.0, 700.0, -1400.0, 1000.0, 900.0];

    /// Pixels over the same dates: values [pixel][band][date] and qa [pixel][date].
    struct Cube {
        dates: Vec<i32>,
        values: Vec<f64>,
        qa: Vec<i32>,
        n: usize,
    }

    impl Cube {
        fn bands(&self, px: usize) -> Vec<Vec<f64>> {
            let nt = self.dates.len();
            (0..6)
                .map(|b| self.values[(px * 6 + b) * nt..(px * 6 + b + 1) * nt].to_vec())
                .collect()
        }

        /// The values and qa of the dates a..b.
        fn part(&self, a: usize, b: usize) -> (Vec<f64>, Vec<i32>) {
            let nt = self.dates.len();
            let values = self.values.chunks_exact(nt).flat_map(|v| v[a..b].to_vec()).collect();
            let qa = self.qa.chunks_exact(nt).flat_map(|v| v[a..b].to_vec()).collect();
            (values, qa)
        }
    }

    /// A series with a season, noise, spikes, clouds, missing dates and steps of loss and of gain; some
    /// pixels too unstable for a model and some too cloudy, by `kind`.
    fn series(rng: &mut Rng, dates: &[i32], kind: usize) -> (Vec<Vec<f64>>, Vec<i32>) {
        let nt = dates.len();
        let noise = 20.0 + 15.0 * (kind % 4) as f64;
        // the unstable ones: a steep trend, which no stability test lets through
        let ramp = if kind % 7 == 5 { 5000.0 / nt as f64 } else { 0.0 };
        let cloud = if kind % 11 == 9 {
            0.9
        } else {
            0.05 + 0.1 * (kind % 3) as f64
        };
        let mut steps = Vec::new();
        let mut at = 30 + rng.below(50);
        while at < nt {
            steps.push(at);
            at += 45 + rng.below(70);
        }
        let mut bands = vec![vec![0.0; nt]; 6];
        let mut qa = vec![0; nt];
        for t in 0..nt {
            // a loss, its recovery, a loss, ...
            let lost = steps.iter().filter(|&&s| t >= s).count() % 2 == 1;
            let season = 250.0 * (W * (dates[t] + DATENUM_OFFSET) as f64).sin();
            let common = (rng.next() - 0.5) * noise;
            let spike = if rng.next() < 0.03 { 2500.0 } else { 0.0 };
            for b in 0..6 {
                let shift = if lost { LOSS[b] } else { 0.0 };
                bands[b][t] =
                    (ramp * t as f64 + BASE[b] + season + shift + common + (rng.next() - 0.5) * noise + spike).round()
                        + 0.3;
            }
            if rng.next() < cloud {
                qa[t] = 4;
            }
            if rng.next() < 0.02 {
                qa[t] = 255;
            }
            if rng.next() < 0.02 {
                bands[rng.below(6)][t] = f64::NAN;
            }
        }
        (bands, qa)
    }

    fn cube(rng: &mut Rng, group: usize, nt: usize, n: usize) -> Cube {
        let mut day = 730_120 + rng.below(300) as i32;
        let dates: Vec<i32> = (0..nt)
            .map(|_| {
                // dense (8-day) or sparse (16 to 40 days)
                day += if group.is_multiple_of(2) {
                    8
                } else {
                    16 + rng.below(25) as i32
                };
                day
            })
            .collect();
        let mut values = Vec::new();
        let mut qa = Vec::new();
        for px in 0..n {
            let (bands, q) = series(rng, &dates, group * n + px);
            bands.iter().for_each(|b| values.extend_from_slice(b));
            qa.extend(q);
        }
        Cube { dates, values, qa, n }
    }

    type Run<R> = (Model<R>, State, Queue<R>);

    /// The cube in updates that end at the dates `cuts`.
    fn run<R: Real>(cube: &Cube, cuts: &[usize], p: &Params, alerts: &Alerts, n_jobs: i32) -> Run<R> {
        let (mut model, mut state, mut queue) = new::<R>(cube.n, 6);
        let mut a = 0;
        for &b in cuts.iter().chain([&cube.dates.len()]) {
            let (values, qa) = cube.part(a, b);
            (model, state, queue) = update(
                &model,
                &state,
                &queue,
                &values,
                &qa,
                &cube.dates[a..b],
                6,
                p,
                alerts,
                n_jobs,
            )
            .unwrap();
            a = b;
        }
        (model, state, queue)
    }

    /// The columns as bits.
    fn bits<R: Real>(r: &Run<R>) -> (Vec<u64>, String, Vec<u64>) {
        let of = |v: &[R]| v.iter().map(|x| x.to_f64().to_bits()).collect::<Vec<u64>>();
        let s = &r.1;
        let f: Vec<u32> = [
            &s.anomaly_statistic,
            &s.last_statistic,
            &s.anomaly_magnitude,
            &s.loss_magnitude,
        ]
        .iter()
        .flat_map(|v| v.iter().map(|x| x.to_bits()))
        .collect();
        let mut whole = s.clone();
        whole.anomaly_statistic.clear();
        whole.last_statistic.clear();
        whole.anomaly_magnitude.clear();
        whole.loss_magnitude.clear();
        let text = format!("{whole:?} {:?} {f:?}", r.2.day);
        (of(&r.0.filter), text, of(&r.2.value))
    }

    /// What was seen across the series, to be sure the cases happen.
    #[derive(Default, Debug)]
    struct Cases {
        breaks: usize,
        outliers: usize,
        restarts: usize,
        longest_queue: usize,
        never: usize,
        models: usize,
        anomalies: usize,
        alerts: usize,
    }

    /// The state of the whole series against `sccd` with `causal`, pixel by pixel.
    fn against_batch(cube: &Cube, got: &Run<f64>, p: &Params, cases: &mut Cases, what: &str) {
        let (model, state, _) = got;
        let open = segments(model, state, 6).unwrap();
        let causal = Params {
            causal: true,
            ..p.clone()
        };
        let n = cube.n;
        for px in 0..n {
            let nt = cube.dates.len();
            let r = sccd(&cube.dates, &cube.bands(px), &cube.qa[px * nt..(px + 1) * nt], &causal).unwrap();
            let what = format!("{what}, pixel {px}");
            let broken: Vec<&Segment> = r.segments.iter().filter(|s| s.t_break > 0).collect();
            assert_eq!(usize::from(state.n_breaks[px]), broken.len(), "{what}");
            let mon = &r.monitor;
            assert_eq!(state.mode[px] == MONITORING, mon.mode == 1, "{what}");
            let column = |day: u16| if day > 0 { i32::from(day) + EPOCH } else { 0 };
            assert_eq!(column(state.last_date[px]), mon.last_date, "{what}");
            assert_eq!(i32::from(state.n_anomalies[px]), mon.n_anomalies, "{what}");
            assert_eq!(column(state.anomaly_start[px]), mon.anomaly_start, "{what}");
            assert_eq!(
                state.anomaly_statistic[px].to_bits(),
                (mon.anomaly_statistic as f32).to_bits(),
                "{what}"
            );
            assert_eq!(
                state.last_statistic[px].to_bits(),
                (mon.last_statistic as f32).to_bits(),
                "{what}"
            );
            for b in 0..6 {
                assert_eq!(
                    state.anomaly_magnitude[b * n + px],
                    mon.anomaly_magnitude[b] as f32,
                    "{what}"
                );
            }
            if mon.mode == 1 {
                let s = r.segments.last().unwrap();
                assert_eq!(open.t_start[px], s.t_start, "{what}");
                assert_eq!(open.num_obs[px], s.num_obs, "{what}");
                for b in 0..6 {
                    assert_eq!(open.rmse[px * 6 + b].to_bits(), s.rmse[b].to_bits(), "{what}");
                    for k in 0..NUM_C {
                        assert_eq!(
                            open.coefs[(px * 6 + b) * NUM_C + k].to_bits(),
                            s.coefs[b][k].to_bits(),
                            "{what}"
                        );
                    }
                }
            } else {
                assert!(open.num_obs[px] == 0 && open.rmse[px * 6].is_nan(), "{what}");
            }
            // the latest alert is the last break, unless it ended the segment before the first model
            if state.loss_date[px] > 0 {
                cases.alerts += 1;
                let last = broken.last().unwrap();
                assert_eq!(column(state.loss_date[px]), last.t_break, "{what}");
                for b in 0..6 {
                    assert_eq!(state.loss_magnitude[b * n + px], last.magnitude[b] as f32, "{what}");
                }
            }
            cases.breaks += broken.len();
            cases.outliers += r.trace.status.iter().filter(|&&s| s == status::OUTLIER).count();
            cases.restarts += (state.n_models[px] >= 2) as usize;
            cases.never += (state.n_models[px] == 0) as usize;
            cases.models += usize::from(state.n_models[px]);
            cases.anomalies += (state.n_anomalies[px] > 0) as usize;
        }
    }

    fn splits(rng: &mut Rng, nt: usize) -> Vec<Vec<usize>> {
        let mut out = vec![Vec::new(), (1..nt).collect()];
        for every in [3, 17, 60] {
            let mut cuts = Vec::new();
            let mut at = 1 + rng.below(every);
            while at < nt {
                cuts.push(at);
                at += 1 + rng.below(2 * every);
            }
            out.push(cuts);
        }
        out
    }

    #[test]
    fn any_split_of_the_dates_gives_the_batch() {
        let mut rng = Rng(7);
        let alerts = Alerts::default();
        let mut cases = Cases::default();
        let mut queue_matters = 0;
        for group in 0..8 {
            let nt = 100 + rng.below(201);
            let cube = cube(&mut rng, group, nt, 8);
            let mut unlimited = None;
            for max_queue in [0, 40] {
                let p = Params {
                    max_queue,
                    ..Params::default()
                };
                let splits = splits(&mut rng, nt);
                let what = format!("group {group}, max_queue {max_queue}");
                let whole: Run<f64> = run(&cube, &splits[0], &p, &alerts, 1);
                against_batch(&cube, &whole, &p, &mut cases, &what);
                let compact: Run<f32> = run(&cube, &splits[0], &p, &alerts, 1);
                for (k, cuts) in splits.iter().enumerate().skip(1) {
                    let part: Run<f64> = run(&cube, cuts, &p, &alerts, 2);
                    assert_eq!(bits(&part), bits(&whole), "{what}, split {k}");
                    let part: Run<f32> = run(&cube, cuts, &p, &alerts, 1);
                    assert_eq!(bits(&part), bits(&compact), "{what}, split {k}, f32");
                }
                for px in 0..cube.n {
                    if whole.1.mode[px] == WAITING {
                        cases.longest_queue = cases.longest_queue.max(usize::from(whole.1.n_queue[px]));
                    }
                }
                if max_queue == 0 {
                    unlimited = Some(bits(&whole));
                } else {
                    queue_matters += (unlimited.as_ref() != Some(&bits(&whole))) as usize;
                }
            }
        }
        println!("{cases:?}, groups changed by max_queue: {queue_matters}");
        assert!(
            cases.breaks > 100 && cases.outliers > 100 && cases.alerts > 40,
            "{cases:?}"
        );
        assert!(
            cases.restarts > 30 && cases.never > 10 && cases.models > 100,
            "{cases:?}"
        );
        assert!(
            cases.longest_queue > 100 && cases.anomalies > 3 && queue_matters > 0,
            "{cases:?} {queue_matters}"
        );
    }

    /// One pixel: 16-day dates, a loss at 60, the recovery at 130 and a loss again at 200.
    fn loss_recovery_loss() -> Cube {
        let dates: Vec<i32> = (0..270).map(|k| 730_120 + 16 * k).collect();
        let mut values = Vec::new();
        for b in 0..6 {
            values.extend(dates.iter().enumerate().map(|(k, &d)| {
                let season = 200.0 * (W * (d + DATENUM_OFFSET) as f64).sin();
                let lost = (60..130).contains(&k) || k >= 200;
                BASE[b] + season + if lost { LOSS[b] } else { 0.0 } + ((k * 7919 + b * 104_729) % 61) as f64
            }));
        }
        let qa = vec![0; dates.len()];
        Cube {
            dates,
            values,
            qa,
            n: 1,
        }
    }

    #[test]
    fn alerts_and_recoveries() {
        let cube = loss_recovery_loss();
        let nt = cube.dates.len();
        let p = Params::default();
        let date = |k: usize| (cube.dates[k] - EPOCH) as u16;
        let rule = Alerts {
            from: 0,
            rule: Some([2, 3, 4]),
            gain: false,
        };
        let at = |end: usize, alerts: &Alerts| -> State {
            let part = Cube {
                dates: cube.dates[..end].to_vec(),
                values: cube.part(0, end).0,
                qa: cube.part(0, end).1,
                n: 1,
            };
            let cuts: Vec<usize> = (1..end).collect();
            let one: Run<f64> = run(&part, &cuts, &p, alerts, 1);
            assert_eq!(bits(&one), bits(&run::<f64>(&part, &[], &p, alerts, 1)));
            one.1
        };

        let s = at(120, &rule);
        assert_eq!(
            (s.loss_date[0], s.loss_confirm[0], s.recovered[0]),
            (date(60), date(65), 0)
        );
        assert!(
            s.loss_magnitude[2] > 500.0 && s.loss_magnitude[3] < -1000.0,
            "{:?}",
            s.loss_magnitude
        );
        let s = at(190, &rule);
        assert_eq!(
            (s.loss_date[0], s.recovered[0], s.n_breaks[0]),
            (date(60), date(130), 2)
        );
        let s = at(nt, &rule);
        assert_eq!(
            (s.loss_date[0], s.loss_confirm[0], s.recovered[0]),
            (date(200), date(205), 0)
        );
        assert_eq!(s.n_breaks[0], 3);

        // the gains watched: the recovery is the alert, the second loss its end
        let gain = Alerts { gain: true, ..rule };
        assert_eq!(at(120, &gain).loss_date[0], 0);
        let s = at(nt, &gain);
        assert_eq!((s.loss_date[0], s.recovered[0]), (date(130), date(200)));

        // a break before `from` is no alert, nor is what recovers from it
        let late = Alerts {
            from: cube.dates[61],
            ..rule
        };
        assert_eq!(at(190, &late).loss_date[0], 0);
        assert_eq!(at(190, &late).recovered[0], 0);
        assert_eq!(at(nt, &late).loss_date[0], date(200));
        let from = Alerts {
            from: cube.dates[60],
            ..rule
        };
        assert_eq!(at(190, &from).loss_date[0], date(60));

        // without a rule every break is watched
        let any = Alerts::default();
        let s = at(190, &any);
        assert_eq!((s.loss_date[0], s.recovered[0]), (date(130), 0));
    }

    #[test]
    fn thirty_five_years_in_float32() {
        let dates: Vec<i32> = (0..35 * 365 / 8).map(|k| 724_000 + 8 * k).collect();
        let (nt, n) = (dates.len(), 6);
        let mut rng = Rng(11);
        let mut values = Vec::new();
        for px in 0..n {
            // one clear change, at a different date in each pixel
            let step = if px == 0 { nt } else { 200 + 230 * px };
            for b in 0..6 {
                for (k, &d) in dates.iter().enumerate() {
                    let season = 250.0 * (W * (d + DATENUM_OFFSET) as f64).sin();
                    let shift = if k >= step { LOSS[b] } else { 0.0 };
                    values.push(BASE[b] + season + shift + (rng.next() - 0.5) * 60.0);
                }
            }
        }
        let qa: Vec<i32> = (0..n * nt).map(|_| if rng.next() < 0.3 { 4 } else { 0 }).collect();
        let cube = Cube { dates, values, qa, n };
        let p = Params {
            prob_threshold: 0.999999,
            ..Params::default()
        };
        let alerts = Alerts::default();
        let cuts: Vec<usize> = (1..nt).step_by(5).collect();
        let double: Run<f64> = run(&cube, &cuts, &p, &alerts, 2);
        let single: Run<f32> = run(&cube, &cuts, &p, &alerts, 2);
        assert_eq!(double.1.n_breaks, single.1.n_breaks);
        assert_eq!(double.1.loss_date, single.1.loss_date);
        assert_eq!(double.1.n_breaks, vec![0, 1, 1, 1, 1, 1]);
        assert!(single.1.mode.iter().all(|&m| m == MONITORING));
        // the diagonal of P
        let diagonal = [0, 6, 11, 15, 18, 20];
        for px in 0..n {
            for b in 0..6 {
                for k in diagonal {
                    let v = single.0.filter[(b * VALUES_PER_BAND + NUM_C + k) * n + px];
                    assert!(v > 0.0 && v.is_finite(), "pixel {px}, band {b}: P {v}");
                }
            }
        }
    }

    #[test]
    fn wrong_inputs_are_errors() {
        let (model, state, queue) = new::<f64>(2, 6);
        let p = Params::default();
        let a = Alerts::default();
        let go = |dates: &[i32], values: &[f64], p: &Params, a: &Alerts, state: &State| {
            let qa = vec![0; 2 * dates.len()];
            update(&model, state, &queue, values, &qa, dates, 6, p, a, 1).map(|_| ())
        };
        assert!(go(&[730_000], &[1.0; 12], &p, &a, &state).is_ok());
        assert!(go(&[730_000], &[1.0; 11], &p, &a, &state).is_err());
        assert!(go(&[730_000, 730_000], &[1.0; 24], &p, &a, &state).is_err());
        assert!(go(&[100], &[1.0; 12], &p, &a, &state).is_err());
        let short = Params {
            max_queue: 20,
            ..p.clone()
        };
        assert!(go(&[730_000], &[1.0; 12], &short, &a, &state).is_err());
        let bad = Alerts {
            rule: Some([0, 1, 6]),
            ..a
        };
        assert!(go(&[730_000], &[1.0; 12], &p, &bad, &state).is_err());
        let mut damaged = state.clone();
        damaged.next[1] = 0;
        assert!(go(&[730_000], &[1.0; 12], &p, &a, &damaged).is_err());
        damaged = state.clone();
        damaged.n_queue[0] = 1;
        assert!(go(&[730_000], &[1.0; 12], &p, &a, &damaged).is_err());
    }
}
