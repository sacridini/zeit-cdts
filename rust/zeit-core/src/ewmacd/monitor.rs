//! EWMACD with each pixel's state kept, to go on as new images arrive: `start` trains the model
//! and runs the chart over the history, `update` takes the new dates alone, `events` reads the
//! maps. After any prefix of a series the events are those of `ewmacd` on that prefix, and any
//! split of the dates into updates gives the same bytes.
//!
//! The state is one column per variable over a block of pixels, stored as `f32` or `f64`. The
//! arithmetic is in `f64` and every value is rounded to the storage type at each date the chart
//! takes, so a run in one go rounds where a run in parts does.
//!
//! Persistence rewrites the recent past: a run of flags of one sign shorter than `persistence`
//! dates is provisional. Its dates wait in `pending` until the run lasts (they take their own
//! flags) or the sign changes (they take `last`, the last sustained flag). The batch only applies
//! persistence to charts of more than 3 dates, so until the 4th the flags wait there as they are.
//!
//! With `xbar_sustained`, the later observations beyond `xbar_monitor` wait in `held`, outside
//! the chart, until `persistence` of one side in a row make them all enter it, in order, or the
//! row ends and they are dropped. Held negative ones count as a provisional loss in the events.
//!
//! Beyond the batch, whose break is the first loss alone, the state keeps the most recent episode
//! of loss: from a negative flag until the flag is back at 0 or above, so that a pixel that
//! recovers and drops again is seen again.
//!
//! A date left out of the chart writes nothing. In the batch it carries the flag before it, which
//! only shows at the first monitoring date; `Pixel::enter` adds that one later, at the next date
//! charted or when the events are read.

use super::{chart_step, charted, fit_model, predict, quality, row, side, trainable, training_sigma};
use super::{Params, DISTURBED, GAIN, RECOVERED, STABLE};
use crate::parallel;
use rayon::prelude::*;
use std::slice::ChunksMut;

/// The storage type of the model and the state.
pub trait Real: Copy + Send + Sync + 'static {
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
}

impl Real for f32 {
    fn from_f64(v: f64) -> f32 {
        v as f32
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl Real for f64 {
    fn from_f64(v: f64) -> f64 {
        v
    }
    fn to_f64(self) -> f64 {
        self
    }
}

/// What the training fixes, over `n` pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct Model<R> {
    /// the coefficients, n_coefficients x n (NaN without a fit)
    pub beta: Vec<R>,
    /// the standard deviation of the training residuals: the screen of the chart
    pub s0: Vec<R>,
    /// the control limits' scale; NaN for a pixel without a chart, which is skipped
    pub sigma: Vec<R>,
}

/// What changes with the dates, over `n` pixels. Dates are days since 1970-01-01, 0 for none.
#[derive(Clone, Debug, PartialEq)]
pub struct State<R> {
    /// the EWMA of the residuals
    pub z: Vec<R>,
    /// dates in the chart (saturating)
    pub count: Vec<u16>,
    /// the last sustained flag
    pub last: Vec<R>,
    /// length of the current run of one sign (saturating at `persistence`)
    pub run_len: Vec<u16>,
    /// dates in `pending`
    pub n_pending: Vec<u16>,
    /// flags and dates not yet settled, `pending_capacity` x n (0 beyond `n_pending`)
    pub pending_flag: Vec<R>,
    pub pending_date: Vec<u16>,
    /// the settled events, as `Events`
    pub break_date: Vec<u16>,
    pub recovery_date: Vec<u16>,
    pub gain_date: Vec<u16>,
    /// the date at which the run that gave the break had lasted
    pub confirm_date: Vec<u16>,
    /// the last date in the chart
    pub last_date: Vec<u16>,
    pub severity: Vec<R>,
    /// the most recent episode of loss: its first date, the date at which its run had lasted, the
    /// date of the recovery (0 while open) and its most negative flag
    pub latest_date: Vec<u16>,
    pub latest_confirm: Vec<u16>,
    pub latest_end: Vec<u16>,
    pub latest_severity: Vec<R>,
    /// with `xbar_sustained` (else all empty): the residuals and dates of the anomalies waiting
    /// outside the chart, `held_capacity` x n (0 beyond those waiting), and the length of the
    /// current row of anomalies with its side as the sign (saturating at `persistence`)
    pub held_residual: Vec<R>,
    pub held_date: Vec<u16>,
    pub large_run: Vec<i16>,
}

/// The rows of `held`: an anomaly waits for at most `persistence - 1` observations. 0 without
/// `xbar_sustained`, and with `persistence` 1, where each enters at once.
pub fn held_capacity(p: &Params) -> usize {
    if p.xbar_sustained {
        p.persistence.saturating_sub(1)
    } else {
        0
    }
}

/// The observations waiting after a row of `run` anomalies.
fn held_count(run: i16, persistence: usize) -> usize {
    let run = usize::from(run.unsigned_abs());
    if run < persistence {
        run
    } else {
        0
    }
}

/// The rows of `pending`: a run waits for at most `persistence - 1` dates, a chart of up to 3 for 3.
pub fn pending_capacity(p: &Params) -> usize {
    p.persistence.saturating_sub(1).max(3)
}

impl<R: Real> Model<R> {
    /// `n` pixels without a model.
    pub fn new(n: usize, p: &Params) -> Model<R> {
        let nan = R::from_f64(f64::NAN);
        Model {
            beta: vec![nan; p.n_coefficients() * n],
            s0: vec![nan; n],
            sigma: vec![nan; n],
        }
    }
}

impl<R: Real> State<R> {
    /// `n` pixels before any date.
    pub fn new(n: usize, p: &Params) -> State<R> {
        let cap = pending_capacity(p);
        let zero = R::from_f64(0.0);
        State {
            z: vec![zero; n],
            count: vec![0; n],
            last: vec![zero; n],
            run_len: vec![0; n],
            n_pending: vec![0; n],
            pending_flag: vec![zero; cap * n],
            pending_date: vec![0; cap * n],
            break_date: vec![0; n],
            recovery_date: vec![0; n],
            gain_date: vec![0; n],
            confirm_date: vec![0; n],
            last_date: vec![0; n],
            severity: vec![zero; n],
            latest_date: vec![0; n],
            latest_confirm: vec![0; n],
            latest_end: vec![0; n],
            latest_severity: vec![zero; n],
            held_residual: vec![zero; held_capacity(p) * n],
            held_date: vec![0; held_capacity(p) * n],
            large_run: vec![0; if held_capacity(p) > 0 { n } else { 0 }],
        }
    }

    /// Whether the pending dates agree with the counts and the latest episode with the break, as
    /// this module writes them (a state from elsewhere would otherwise index out of its columns).
    /// Without `persistence`, only what `events` relies on.
    pub fn check(&self, persistence: Option<usize>) -> Result<(), String> {
        let n = self.z.len();
        let cap = self.pending_flag.len() / n.max(1);
        for i in 0..n {
            let (count, run) = (usize::from(self.count[i]), usize::from(self.run_len[i]));
            let have = usize::from(self.n_pending[i]);
            let want = match persistence {
                _ if count <= 3 => Some(count),
                Some(p) if run < p.max(1) => Some(run),
                Some(_) => Some(0),
                None => None,
            };
            if have > cap || want.is_some_and(|w| w != have) {
                return Err(format!(
                    "pixel {i}: n_pending {have} disagrees with count {count} and run_len {run} \
                     (a state of other parameters, or damaged)"
                ));
            }
            let (date, confirm, end) = (self.latest_date[i], self.latest_confirm[i], self.latest_end[i]);
            let ok = if date == 0 {
                confirm == 0 && end == 0
            } else {
                self.break_date[i] > 0
                    && date >= self.break_date[i]
                    && (confirm == 0 || confirm >= date)
                    && (end == 0 || end > date)
            };
            if !ok {
                return Err(format!(
                    "pixel {i}: latest_date {date}, latest_confirm {confirm} and latest_end {end} disagree \
                     with break_date {} (a damaged state)",
                    self.break_date[i]
                ));
            }
            if !self.large_run.is_empty() {
                let rows = self.held_date.len() / n;
                let run = self.large_run[i];
                let dates = (0..rows).map(|k| self.held_date[k * n + i]);
                let waiting = held_count(run, rows + 1);
                let mut before = 0;
                let ok = usize::from(run.unsigned_abs()) <= rows + 1
                    && dates.enumerate().all(|(k, d)| {
                        let ok = if k < waiting { d > before } else { d == 0 };
                        before = d;
                        ok
                    });
                if !ok {
                    return Err(format!(
                        "pixel {i}: large_run {run} disagrees with its held dates \
                         (a state of other parameters, or damaged)"
                    ));
                }
            }
        }
        Ok(())
    }
}

/// The settled events of a pixel.
#[derive(Clone, Copy, Default)]
struct Settled {
    brk: u16,
    recovery: u16,
    gain: u16,
    confirm: u16,
    severity: f64,
    latest_date: u16,
    latest_confirm: u16,
    latest_end: u16,
    latest_severity: f64,
}

impl Settled {
    /// The rules of `events` at one monitoring date, and those of the latest episode; `confirm`
    /// if the break or an episode starts here.
    fn add(&mut self, flag: f64, date: u16, confirm: u16) {
        if flag > 0.0 && self.gain == 0 {
            self.gain = date;
        }
        if self.brk == 0 {
            if flag < 0.0 {
                self.brk = date;
                self.severity = flag;
                self.confirm = confirm;
            }
        } else if self.recovery == 0 {
            if flag >= 0.0 {
                self.recovery = date;
            } else {
                self.severity = self.severity.min(flag);
            }
        }
        let open = self.latest_date > 0 && self.latest_end == 0;
        if flag < 0.0 {
            if open {
                self.latest_severity = self.latest_severity.min(flag);
            } else {
                self.latest_date = date;
                self.latest_confirm = confirm;
                self.latest_end = 0;
                self.latest_severity = flag;
            }
        } else if open {
            self.latest_end = date;
        }
    }
}

fn sign(v: f64) -> i32 {
    if v > 0.0 {
        1
    } else if v < 0.0 {
        -1
    } else {
        0
    }
}

/// One pixel's state, loaded from the columns; its buffers serve pixel after pixel.
struct Pixel {
    z: f64,
    count: u16,
    last: f64,
    run_len: u16,
    n_pending: usize,
    flags: Vec<f64>,
    dates: Vec<u16>,
    /// the raw flags replayed at the 4th date
    replay: [(f64, u16); 3],
    settled: Settled,
    last_date: u16,
    held_residual: Vec<f64>,
    held_date: Vec<u16>,
    large_run: i16,
}

impl Pixel {
    fn new(cap: usize, held: usize) -> Pixel {
        Pixel {
            z: 0.0,
            count: 0,
            last: 0.0,
            run_len: 0,
            n_pending: 0,
            flags: vec![0.0; cap],
            dates: vec![0; cap],
            replay: [(0.0, 0); 3],
            settled: Settled::default(),
            last_date: 0,
            held_residual: vec![0.0; held],
            held_date: vec![0; held],
            large_run: 0,
        }
    }

    /// Adds the flag to the events if `date` is a monitoring date (`start` 0: none yet).
    fn apply(&mut self, flag: f64, date: u16, confirm: u16, start: u16) {
        if start > 0 && date >= start {
            self.settled.add(flag, date, confirm);
        }
    }

    fn push(&mut self, flag: f64, date: u16) {
        self.flags[self.n_pending] = flag;
        self.dates[self.n_pending] = date;
        self.n_pending += 1;
    }

    /// The first monitoring date `start`, left out of the chart and now behind the date being
    /// processed: it carries the flag before it.
    fn enter(&mut self, start: u16) {
        if self.n_pending > 0 {
            // that flag is still pending: it settles at `start`
            self.dates[self.n_pending - 1] = start;
        } else {
            self.apply(self.last, start, start, start);
        }
    }

    /// Step 5 at one date: persistence as a state machine. `now` is the date of the observation
    /// that brought the flag, later than `date` for one that was held.
    fn persist(&mut self, flag: f64, date: u16, now: u16, persistence: usize, start: u16) {
        let s = sign(flag);
        let lasting = usize::from(self.run_len) >= persistence;
        let same = self.run_len > 0 && s == sign(if lasting { self.last } else { self.flags[0] });
        if same && lasting {
            self.apply(flag, date, now, start);
            self.last = flag;
            return;
        }
        if same {
            self.run_len += 1;
        } else {
            // a run too short takes the last sustained flag for good
            for k in 0..self.n_pending {
                self.apply(self.last, self.dates[k], now, start);
            }
            self.n_pending = 0;
            self.run_len = 1;
        }
        if usize::from(self.run_len) >= persistence {
            for k in 0..self.n_pending {
                self.apply(self.flags[k], self.dates[k], now, start);
            }
            self.n_pending = 0;
            self.apply(flag, date, now, start);
            self.last = flag;
        } else {
            self.push(flag, date);
        }
    }

    /// Takes the flag of a date in the chart.
    fn take(&mut self, flag: f64, date: u16, now: u16, persistence: usize, start: u16) {
        let before = self.count;
        self.count = before.saturating_add(1);
        if before < 3 {
            self.push(flag, date);
            return;
        }
        if before == 3 {
            for k in 0..3 {
                self.replay[k] = (self.flags[k], self.dates[k]);
            }
            self.n_pending = 0;
            for k in 0..3 {
                let (f, d) = self.replay[k];
                // a flag brought late was not known before `now`
                let known = if now > date { now } else { d };
                self.persist(f, d, known, persistence, start);
            }
        }
        self.persist(flag, date, now, persistence, start);
    }

    /// Steps 3 to 5 of an observation that enters the chart: its residual `r` at `date`.
    #[allow(clippy::too_many_arguments)]
    fn feed<R: Real>(&mut self, r: f64, date: u16, now: u16, p: &Params, sigma: f64, start: u16) {
        if start > 0 && self.last_date < start && date > start {
            self.enter(start);
        }
        let (z, _, flag) = chart_step(p, sigma, self.z, usize::from(self.count), r);
        self.z = R::from_f64(z).to_f64();
        let flag = R::from_f64(flag + 0.0).to_f64();
        self.take(flag, date, now, p.persistence.max(1), start);
        self.last_date = date;
    }

    /// An observation beyond `xbar_monitor` with `xbar_sustained`: it waits, or enters the chart
    /// with those that waited.
    fn anomaly<R: Real>(&mut self, r: f64, date: u16, p: &Params, sigma: f64, start: u16) {
        let persistence = p.persistence.max(1);
        if persistence == 1 {
            self.feed::<R>(r, date, date, p, sigma, start);
            return;
        }
        let side = side(r) as i16;
        if self.large_run.signum() != side {
            self.large_run = 0;
        }
        let run = usize::from(self.large_run.unsigned_abs());
        if run >= persistence {
            self.feed::<R>(r, date, date, p, sigma, start);
            return;
        }
        self.large_run += side;
        if run + 1 < persistence {
            // rounded here, so that one call and several read the same
            self.held_residual[run] = R::from_f64(r).to_f64();
            self.held_date[run] = date;
        } else {
            for k in 0..run {
                self.feed::<R>(self.held_residual[k], self.held_date[k], date, p, sigma, start);
            }
            self.feed::<R>(r, date, date, p, sigma, start);
        }
    }

    fn load<R: Real>(&mut self, c: &Chunk<R>, j: usize) {
        self.z = c.z[j].to_f64();
        self.count = c.count[j];
        self.last = c.last[j].to_f64();
        self.run_len = c.run_len[j];
        self.n_pending = usize::from(c.n_pending[j]);
        for k in 0..self.n_pending {
            self.flags[k] = c.pending_flag[k][j].to_f64();
            self.dates[k] = c.pending_date[k][j];
        }
        self.settled = Settled {
            brk: c.break_date[j],
            recovery: c.recovery_date[j],
            gain: c.gain_date[j],
            confirm: c.confirm_date[j],
            severity: c.severity[j].to_f64(),
            latest_date: c.latest_date[j],
            latest_confirm: c.latest_confirm[j],
            latest_end: c.latest_end[j],
            latest_severity: c.latest_severity[j].to_f64(),
        };
        self.last_date = c.last_date[j];
        if !c.large_run.is_empty() {
            self.large_run = c.large_run[j];
            for k in 0..held_count(self.large_run, c.held_date.len() + 1) {
                self.held_residual[k] = c.held_residual[k][j].to_f64();
                self.held_date[k] = c.held_date[k][j];
            }
        }
    }

    fn store<R: Real>(&self, c: &mut Chunk<R>, j: usize) {
        c.z[j] = R::from_f64(self.z);
        c.count[j] = self.count;
        c.last[j] = R::from_f64(self.last);
        c.run_len[j] = self.run_len;
        c.n_pending[j] = self.n_pending as u16;
        for k in 0..c.pending_flag.len() {
            let used = k < self.n_pending;
            c.pending_flag[k][j] = R::from_f64(if used { self.flags[k] } else { 0.0 });
            c.pending_date[k][j] = if used { self.dates[k] } else { 0 };
        }
        c.break_date[j] = self.settled.brk;
        c.recovery_date[j] = self.settled.recovery;
        c.gain_date[j] = self.settled.gain;
        c.confirm_date[j] = self.settled.confirm;
        c.severity[j] = R::from_f64(self.settled.severity);
        c.latest_date[j] = self.settled.latest_date;
        c.latest_confirm[j] = self.settled.latest_confirm;
        c.latest_end[j] = self.settled.latest_end;
        c.latest_severity[j] = R::from_f64(self.settled.latest_severity);
        c.last_date[j] = self.last_date;
        if !c.large_run.is_empty() {
            c.large_run[j] = self.large_run;
            let waiting = held_count(self.large_run, c.held_date.len() + 1);
            for k in 0..c.held_date.len() {
                let used = k < waiting;
                c.held_residual[k][j] = R::from_f64(if used { self.held_residual[k] } else { 0.0 });
                c.held_date[k][j] = if used { self.held_date[k] } else { 0 };
            }
        }
    }
}

/// Pixels of a task.
const CHUNK: usize = 256;

/// The columns of the pixels `first..first + CHUNK` of a state.
struct Chunk<'a, R> {
    first: usize,
    z: &'a mut [R],
    count: &'a mut [u16],
    last: &'a mut [R],
    run_len: &'a mut [u16],
    n_pending: &'a mut [u16],
    pending_flag: Vec<&'a mut [R]>,
    pending_date: Vec<&'a mut [u16]>,
    break_date: &'a mut [u16],
    recovery_date: &'a mut [u16],
    gain_date: &'a mut [u16],
    confirm_date: &'a mut [u16],
    last_date: &'a mut [u16],
    severity: &'a mut [R],
    latest_date: &'a mut [u16],
    latest_confirm: &'a mut [u16],
    latest_end: &'a mut [u16],
    latest_severity: &'a mut [R],
    held_residual: Vec<&'a mut [R]>,
    held_date: Vec<&'a mut [u16]>,
    large_run: &'a mut [i16],
}

/// The rows of a (rows x n) column, each in chunks of pixels.
fn rows_in_chunks<T>(v: &mut [T], n: usize) -> Vec<ChunksMut<'_, T>> {
    v.chunks_mut(n.max(1)).map(|r| r.chunks_mut(CHUNK)).collect()
}

/// The next chunk of every row.
fn next_rows<'a, T>(rows: &mut [ChunksMut<'a, T>]) -> Vec<&'a mut [T]> {
    rows.iter_mut().filter_map(Iterator::next).collect()
}

/// A state cut into the columns of each task, disjoint, for the threads to write.
fn chunks<R: Real>(s: &mut State<R>) -> Vec<Chunk<'_, R>> {
    let n = s.z.len();
    let mut flags = rows_in_chunks(&mut s.pending_flag, n);
    let mut dates = rows_in_chunks(&mut s.pending_date, n);
    let mut count = s.count.chunks_mut(CHUNK);
    let mut last = s.last.chunks_mut(CHUNK);
    let mut run_len = s.run_len.chunks_mut(CHUNK);
    let mut n_pending = s.n_pending.chunks_mut(CHUNK);
    let mut break_date = s.break_date.chunks_mut(CHUNK);
    let mut recovery_date = s.recovery_date.chunks_mut(CHUNK);
    let mut gain_date = s.gain_date.chunks_mut(CHUNK);
    let mut confirm_date = s.confirm_date.chunks_mut(CHUNK);
    let mut last_date = s.last_date.chunks_mut(CHUNK);
    let mut severity = s.severity.chunks_mut(CHUNK);
    let mut latest_date = s.latest_date.chunks_mut(CHUNK);
    let mut latest_confirm = s.latest_confirm.chunks_mut(CHUNK);
    let mut latest_end = s.latest_end.chunks_mut(CHUNK);
    let mut latest_severity = s.latest_severity.chunks_mut(CHUNK);
    let mut residuals = rows_in_chunks(&mut s.held_residual, n);
    let mut held = rows_in_chunks(&mut s.held_date, n);
    let mut large_run = s.large_run.chunks_mut(CHUNK);
    let message = "one value per pixel in every column";
    s.z.chunks_mut(CHUNK)
        .enumerate()
        .map(|(k, z)| Chunk {
            first: k * CHUNK,
            z,
            count: count.next().expect(message),
            last: last.next().expect(message),
            run_len: run_len.next().expect(message),
            n_pending: n_pending.next().expect(message),
            pending_flag: next_rows(&mut flags),
            pending_date: next_rows(&mut dates),
            break_date: break_date.next().expect(message),
            recovery_date: recovery_date.next().expect(message),
            gain_date: gain_date.next().expect(message),
            confirm_date: confirm_date.next().expect(message),
            last_date: last_date.next().expect(message),
            severity: severity.next().expect(message),
            latest_date: latest_date.next().expect(message),
            latest_confirm: latest_confirm.next().expect(message),
            latest_end: latest_end.next().expect(message),
            latest_severity: latest_severity.next().expect(message),
            held_residual: next_rows(&mut residuals),
            held_date: next_rows(&mut held),
            large_run: large_run.next().unwrap_or_default(),
        })
        .collect()
}

/// `f` of every task, on the threads of `n_jobs`.
fn for_each<T: Send>(tasks: Vec<T>, n_jobs: i32, f: impl Fn(T) + Sync + Send) {
    let threads = parallel::threads(n_jobs);
    if threads == 1 {
        tasks.into_iter().for_each(f);
    } else {
        parallel::pool(threads).install(|| tasks.into_par_iter().for_each(f));
    }
}

/// The dates of a call: what is common to every pixel.
pub struct Dates<'a> {
    pub years: &'a [i32],
    /// days of the year
    pub doys: &'a [f64],
    /// days since 1970-01-01, increasing
    pub dates: &'a [u16],
}

impl Dates<'_> {
    fn check(&self) {
        assert!(
            self.years.len() == self.dates.len() && self.doys.len() == self.dates.len(),
            "one year and day of the year per date"
        );
    }

    /// The rows of the harmonic model, one per date.
    fn rows(&self, p: &Params) -> Vec<f64> {
        let np = p.n_coefficients();
        let mut x = vec![0.0; self.doys.len() * np];
        for (r, &doy) in x.chunks_exact_mut(np).zip(self.doys) {
            row(doy, p.harmonics, r);
        }
        x
    }

    /// `monitor_start` once these dates have arrived: the first date, charted or not, of a year
    /// from `train_end` on (0: none yet).
    pub fn monitor_start(&self, before: u16, p: &Params) -> u16 {
        if before > 0 {
            return before;
        }
        (0..self.dates.len())
            .find(|&t| self.years[t] >= p.train_end.max(p.train_start))
            .map_or(0, |t| self.dates[t])
    }
}

/// A new model and state.
pub struct Start<R> {
    pub model: Model<R>,
    pub state: State<R>,
    /// 0 without a monitoring date
    pub monitor_start: u16,
    /// the model's RMSE and R² on the training dates it was fitted on (NaN without a fit)
    pub rmse: Vec<f64>,
    pub r2: Vec<f64>,
}

/// Steps 1 and 2 of every pixel of `values` (pixels x dates), into `model`, `rmse` and `r2`.
#[allow(clippy::too_many_arguments)]
fn train<R: Real>(
    values: &[f64],
    n_pixels: usize,
    d: &Dates,
    x: &[f64],
    p: &Params,
    model: &mut Model<R>,
    rmse: &mut [f64],
    r2: &mut [f64],
    n_jobs: i32,
) {
    let (t, np) = (d.dates.len(), p.n_coefficients());
    let mut beta = rows_in_chunks(&mut model.beta, n_pixels);
    let tasks: Vec<_> = model
        .s0
        .chunks_mut(CHUNK)
        .zip(model.sigma.chunks_mut(CHUNK))
        .zip(rmse.chunks_mut(CHUNK))
        .zip(r2.chunks_mut(CHUNK))
        .enumerate()
        .map(|(k, (((s0, sigma), rmse), r2))| (k * CHUNK, next_rows(&mut beta), s0, sigma, rmse, r2))
        .collect();
    for_each(tasks, n_jobs, |(first, mut beta, s0, sigma, rmse, r2)| {
        let mut r = vec![f64::NAN; t];
        let mut idx = Vec::with_capacity(t);
        for j in 0..s0.len() {
            let v = &values[(first + j) * t..(first + j + 1) * t];
            idx.clear();
            idx.extend((0..t).filter(|&i| {
                d.years[i] >= p.train_start && d.years[i] < p.train_end && v[i].is_finite() && v[i] > p.low
            }));
            if !trainable(idx.len(), np, p) {
                continue;
            }
            let Some((b, keep)) = fit_model(x, np, v, &idx, p.xbar_train) else {
                continue;
            };
            for &i in &idx {
                r[i] = v[i] - predict(&x[i * np..(i + 1) * np], &b);
            }
            (rmse[j], r2[j]) = quality(&r, v, &keep);
            for (column, &value) in beta.iter_mut().zip(&b) {
                column[j] = R::from_f64(value);
            }
            let (s, sig) = training_sigma(&r, &idx, p.xbar_train);
            if sig > 0.0 {
                s0[j] = R::from_f64(s);
                sigma[j] = R::from_f64(sig);
            }
        }
    });
}

/// Steps 3 to 5 of every pixel over the dates of `values` (pixels x dates), from its state.
#[allow(clippy::too_many_arguments)]
fn advance<R: Real>(
    model: &Model<R>,
    state: &mut State<R>,
    start: u16,
    values: &[f64],
    d: &Dates,
    x: &[f64],
    p: &Params,
    n_jobs: i32,
) {
    let (t, np, n) = (d.dates.len(), p.n_coefficients(), model.sigma.len());
    let cap = pending_capacity(p);
    let held = held_capacity(p);
    for_each(chunks(state), n_jobs, |mut c| {
        let mut px = Pixel::new(cap, held);
        let mut beta = vec![0.0; np];
        for j in 0..c.z.len() {
            let i = c.first + j;
            let sigma = model.sigma[i].to_f64();
            if sigma.is_nan() {
                continue;
            }
            let s0 = model.s0[i].to_f64();
            for (k, b) in beta.iter_mut().enumerate() {
                *b = model.beta[k * n + i].to_f64();
            }
            let mut loaded = false;
            for (k, &v) in values[i * t..(i + 1) * t].iter().enumerate() {
                if d.years[k] < p.train_start || !(v.is_finite() && v > p.low) {
                    continue;
                }
                let r = v - predict(&x[k * np..(k + 1) * np], &beta);
                let training = d.years[k] < p.train_end;
                let lim = if training { p.xbar_train } else { p.xbar_monitor };
                let normal = charted(r, s0, lim);
                if !normal && (training || !p.xbar_sustained) {
                    continue;
                }
                if !loaded {
                    px.load(&c, j);
                    loaded = true;
                }
                let date = d.dates[k];
                if !normal {
                    px.anomaly::<R>(r, date, p, sigma, start);
                } else {
                    // ends a row of anomalies: those still waiting are dropped
                    px.large_run = 0;
                    px.feed::<R>(r, date, date, p, sigma, start);
                }
            }
            if loaded {
                px.store(&mut c, j);
            }
        }
    });
}

/// Trains on `values` (pixels x dates) and runs the chart over all of its dates.
pub fn start<R: Real>(values: &[f64], n_pixels: usize, d: &Dates, p: &Params, n_jobs: i32) -> Start<R> {
    d.check();
    assert_eq!(
        values.len(),
        n_pixels * d.dates.len(),
        "values must be n_pixels x dates"
    );
    assert!(p.persistence <= usize::from(u16::MAX), "persistence beyond u16");
    let x = d.rows(p);
    let mut model = Model::new(n_pixels, p);
    let mut state = State::new(n_pixels, p);
    let mut rmse = vec![f64::NAN; n_pixels];
    let mut r2 = vec![f64::NAN; n_pixels];
    train(values, n_pixels, d, &x, p, &mut model, &mut rmse, &mut r2, n_jobs);
    let monitor_start = d.monitor_start(0, p);
    advance(&model, &mut state, monitor_start, values, d, &x, p, n_jobs);
    Start {
        model,
        state,
        monitor_start,
        rmse,
        r2,
    }
}

/// Takes the new dates of `values` (pixels x dates), all after those already used and of years
/// from `train_end` on; returns `monitor_start`.
pub fn update<R: Real>(
    model: &Model<R>,
    state: &mut State<R>,
    monitor_start: u16,
    values: &[f64],
    d: &Dates,
    p: &Params,
    n_jobs: i32,
) -> u16 {
    d.check();
    let n = model.sigma.len();
    assert_eq!(state.z.len(), n, "the state and the model are not of the same pixels");
    assert_eq!(values.len(), n * d.dates.len(), "values must be n_pixels x dates");
    let start = d.monitor_start(monitor_start, p);
    advance(model, state, start, values, d, &d.rows(p), p, n_jobs);
    start
}

/// The maps of `events`, per pixel; dates as in the state (0: it has not happened).
#[derive(Clone, Debug, Default)]
pub struct Maps {
    pub break_date: Vec<u16>,
    /// the most negative flag from the break until the recovery (NaN without a break)
    pub severity: Vec<f64>,
    pub recovery_date: Vec<u16>,
    pub gain_date: Vec<u16>,
    /// STABLE, DISTURBED, RECOVERED or GAIN (NaN without a chart or a monitoring date)
    pub state: Vec<f64>,
    /// the date at which the break was settled (0: no break, or one still provisional)
    pub confirm_date: Vec<u16>,
    /// the last date in the chart
    pub last_date: Vec<u16>,
    /// the most recent episode of loss, as in the state (`latest_severity` NaN without one)
    pub latest_date: Vec<u16>,
    pub latest_confirm: Vec<u16>,
    pub latest_end: Vec<u16>,
    pub latest_severity: Vec<f64>,
    /// a run of negative flags still too short to count, after no sustained loss, and the
    /// negative anomalies held outside the chart: the first monitoring date and how many (both 0
    /// without)
    pub pending_date: Vec<u16>,
    pub n_pending: Vec<u16>,
}

/// The events at the last date: the settled ones and the pending flags as they stand, without
/// changing the state.
pub fn events<R: Real>(model: &Model<R>, state: &State<R>, monitor_start: u16, n_jobs: i32) -> Maps {
    let n = model.sigma.len();
    assert_eq!(state.z.len(), n, "the state and the model are not of the same pixels");
    let cap = state.pending_flag.len() / n.max(1);
    let held = state.held_date.len() / n.max(1);
    // the negative anomalies waiting: the first date and how many
    let waiting = |i: usize| -> Option<(u16, usize)> {
        let run = *state.large_run.get(i)?;
        let count = held_count(run, held + 1);
        (run < 0 && count > 0).then(|| (state.held_date[i], count))
    };
    // the settled events, the state and the pending loss
    let one = |px: &mut Pixel, i: usize| -> (Settled, f64, (u16, u16)) {
        if monitor_start == 0 || model.sigma[i].to_f64().is_nan() {
            return (Settled::default(), f64::NAN, (0, 0));
        }
        let count = state.count[i];
        px.last = state.last[i].to_f64();
        px.n_pending = usize::from(state.n_pending[i]);
        for k in 0..px.n_pending {
            px.flags[k] = state.pending_flag[k * n + i].to_f64();
            px.dates[k] = state.pending_date[k * n + i];
        }
        px.settled = Settled {
            brk: state.break_date[i],
            recovery: state.recovery_date[i],
            gain: state.gain_date[i],
            confirm: state.confirm_date[i],
            severity: state.severity[i].to_f64(),
            latest_date: state.latest_date[i],
            latest_confirm: state.latest_confirm[i],
            latest_end: state.latest_end[i],
            latest_severity: state.latest_severity[i].to_f64(),
        };
        if state.last_date[i] < monitor_start {
            px.enter(monitor_start);
        }
        // read after `enter`, which may move the pending date
        let mut pending = if count > 3 && px.n_pending > 0 && px.flags[0] < 0.0 && px.last >= 0.0 {
            (px.dates[0].max(monitor_start), px.n_pending as u16)
        } else {
            (0, 0)
        };
        if let Some((first, many)) = waiting(i).filter(|_| count > 3 && px.last >= 0.0) {
            let many = u16::try_from(many).unwrap_or(u16::MAX);
            pending = if pending.1 > 0 {
                (pending.0, pending.1.saturating_add(many))
            } else {
                (first.max(monitor_start), many)
            };
        }
        for k in 0..px.n_pending {
            // a chart of up to 3 dates has no persistence
            let flag = if count <= 3 { px.flags[k] } else { px.last };
            px.apply(flag, px.dates[k], 0, monitor_start);
        }
        let current = match count {
            1..=3 => px.flags[px.n_pending - 1],
            _ => px.last,
        };
        let e = px.settled;
        let now = if current < 0.0 {
            DISTURBED
        } else if e.brk > 0 {
            RECOVERED
        } else if current > 0.0 {
            GAIN
        } else {
            STABLE
        };
        (e, now, pending)
    };
    let threads = parallel::threads(n_jobs);
    let rows: Vec<(Settled, f64, (u16, u16))> = if threads == 1 {
        let mut px = Pixel::new(cap, 0);
        (0..n).map(|i| one(&mut px, i)).collect()
    } else {
        parallel::pool(threads).install(|| {
            (0..n)
                .into_par_iter()
                .map_init(|| Pixel::new(cap, 0), |px, i| one(px, i))
                .collect()
        })
    };
    Maps {
        break_date: rows.iter().map(|(e, _, _)| e.brk).collect(),
        severity: rows
            .iter()
            .map(|(e, _, _)| if e.brk > 0 { e.severity } else { f64::NAN })
            .collect(),
        recovery_date: rows.iter().map(|(e, _, _)| e.recovery).collect(),
        gain_date: rows.iter().map(|(e, _, _)| e.gain).collect(),
        state: rows.iter().map(|&(_, s, _)| s).collect(),
        confirm_date: rows.iter().map(|(e, _, _)| e.confirm).collect(),
        // a held observation is a clear one that was seen
        last_date: (0..n)
            .map(|i| {
                let count = state.large_run.get(i).map_or(0, |&run| held_count(run, held + 1));
                if count > 0 {
                    state.held_date[(count - 1) * n + i]
                } else {
                    state.last_date[i]
                }
            })
            .collect(),
        latest_date: rows.iter().map(|(e, _, _)| e.latest_date).collect(),
        latest_confirm: rows.iter().map(|(e, _, _)| e.latest_confirm).collect(),
        latest_end: rows.iter().map(|(e, _, _)| e.latest_end).collect(),
        latest_severity: rows
            .iter()
            .map(|(e, _, _)| if e.latest_date > 0 { e.latest_severity } else { f64::NAN })
            .collect(),
        pending_date: rows.iter().map(|&(_, _, p)| p.0).collect(),
        n_pending: rows.iter().map(|&(_, _, p)| p.1).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::super::ewmacd;
    use super::*;
    use std::f64::consts::PI;

    type Series = (Vec<i32>, Vec<f64>, Vec<f64>, Vec<u16>, Vec<f64>);

    /// Years, days of the year, times, dates and values (pixels x dates) of noisy seasonal series
    /// from 2005 to 2011, with a step from mid 2009 that differs by pixel and a fifth missing.
    fn series(n_pixels: usize) -> Series {
        let (mut years, mut doys, mut times, mut dates) = (vec![], vec![], vec![], vec![]);
        for y in 2005..2012 {
            for k in 0..14 {
                let doy = 5 + k * 25;
                years.push(y);
                doys.push(f64::from(doy));
                times.push(f64::from(y) + f64::from(doy) / 365.0);
                dates.push(((y - 1970) * 365 + (y - 1969) / 4 + doy - 1) as u16);
            }
        }
        let mut seed = 11u64;
        let mut unit = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut values = vec![];
        for i in 0..n_pixels {
            let step = [-90.0, -30.0, 0.0, 30.0, 90.0][i % 5];
            for t in 0..times.len() {
                let th = 2.0 * PI * doys[t] / 365.0;
                let mut v = 500.0 + 100.0 * th.sin() + 60.0 * (unit() - 0.5);
                if times[t] > 2009.5 && times[t] < 2010.5 + (i % 3) as f64 {
                    v += step;
                }
                values.push(if unit() < 0.2 { f64::NAN } else { v });
            }
        }
        (years, doys, times, dates, values)
    }

    /// Columns `from..to` of the (pixels x dates) values.
    fn columns(values: &[f64], t: usize, from: usize, to: usize) -> Vec<f64> {
        values
            .chunks_exact(t)
            .flat_map(|r| r[from..to].iter().copied())
            .collect()
    }

    #[test]
    fn every_prefix_is_the_batch() {
        let n = 40;
        let (years, doys, times, dates, values) = series(n);
        let t = years.len();
        for (persistence, sustained) in [1, 2, 3, 6].into_iter().flat_map(|p| [(p, false), (p, true)]) {
            let mut p = Params::new(2005, 2008);
            p.persistence = persistence;
            p.sigmas = 1.5;
            if sustained {
                // most of the steps and part of the noise are anomalies
                p.xbar_sustained = true;
                p.xbar_monitor = 1.5;
            }
            let first = 3 * 14;
            let head = columns(&values, t, 0, first);
            let d = Dates {
                years: &years[..first],
                doys: &doys[..first],
                dates: &dates[..first],
            };
            let mut s: Start<f64> = start(&head, n, &d, &p, 1);
            assert_eq!(s.monitor_start, 0);
            for k in first..t {
                let d = Dates {
                    years: &years[k..k + 1],
                    doys: &doys[k..k + 1],
                    dates: &dates[k..k + 1],
                };
                let v = columns(&values, t, k, k + 1);
                s.monitor_start = update(&s.model, &mut s.state, s.monitor_start, &v, &d, &p, 1);
                s.state.check(Some(persistence)).unwrap();
                let m = events(&s.model, &s.state, s.monitor_start, 1);
                for i in 0..n {
                    let e = ewmacd(
                        &years[..=k],
                        &doys[..=k],
                        &times[..=k],
                        &values[i * t..i * t + k + 1],
                        &p,
                    )
                    .events;
                    let time = |date: u16| dates.iter().position(|&x| x == date).map_or(f64::NAN, |j| times[j]);
                    let same = |a: f64, b: f64| a == b || (a.is_nan() && b.is_nan());
                    let got = [
                        time(m.break_date[i]),
                        m.severity[i],
                        time(m.recovery_date[i]),
                        time(m.gain_date[i]),
                        m.state[i],
                    ];
                    let want = [e.break_time, e.severity, e.recovery_time, e.gain_time, e.state];
                    assert!(
                        got.iter().zip(want).all(|(&a, b)| same(a, b)),
                        "persistence {persistence}, sustained {sustained}, pixel {i}, date {k}: {got:?} against {want:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn parts_give_the_bytes_of_one_go() {
        let n = 700;
        let (years, doys, _, dates, values) = series(n);
        let t = years.len();
        let mut p = Params::new(2005, 2008);
        p.sigmas = 1.5;
        p.rounding = false;
        p.xbar_sustained = true;
        p.xbar_monitor = 1.5;
        let d = |a: usize, b: usize| Dates {
            years: &years[a..b],
            doys: &doys[a..b],
            dates: &dates[a..b],
        };
        let all: Start<f32> = start(&values, n, &d(0, t), &p, 3);
        let mut s: Start<f32> = start(&columns(&values, t, 0, 45), n, &d(0, 45), &p, 1);
        for (a, b) in [(45, 46), (46, 60), (60, 61), (61, t)] {
            s.monitor_start = update(
                &s.model,
                &mut s.state,
                s.monitor_start,
                &columns(&values, t, a, b),
                &d(a, b),
                &p,
                2,
            );
        }
        assert_eq!(s.monitor_start, all.monitor_start);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&s.model.beta), bits(&all.model.beta));
        assert_eq!(bits(&s.state.z), bits(&all.state.z));
        assert_eq!(bits(&s.state.pending_flag), bits(&all.state.pending_flag));
        assert_eq!(bits(&s.state.held_residual), bits(&all.state.held_residual));
        assert!(all.state.large_run.iter().any(|&r| r != 0));
        assert_eq!(s.state, all.state);
    }
}
