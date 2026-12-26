//! zeit._core.ewmacd: the Python module of zeit-core's EWMACD.

use numpy::{
    AllowTypeChange, Element, PyArray1, PyArray2, PyArrayDyn, PyArrayLike1, PyArrayLike2, PyArrayMethods,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use zeit_core::ewmacd::monitor::{self, Dates, Model, Real, State};
use zeit_core::ewmacd::{self, Params};

use crate::arrays::c_order;

#[allow(clippy::too_many_arguments)]
fn params(
    train_start: i32,
    train_end: i32,
    harmonics: usize,
    xbar_train: f64,
    xbar_monitor: f64,
    lmbda: f64,
    sigmas: f64,
    rounding: bool,
    persistence: usize,
    low: f64,
    xbar_sustained: bool,
) -> PyResult<Params> {
    if !(lmbda > 0.0 && lmbda <= 1.0) {
        return Err(PyValueError::new_err(format!("lmbda must be in (0, 1], got {lmbda}")));
    }
    if harmonics == 0 {
        return Err(PyValueError::new_err("harmonics must be at least 1"));
    }
    if train_end <= train_start {
        return Err(PyValueError::new_err(format!(
            "train_end ({train_end}) must come after train_start ({train_start})"
        )));
    }
    Ok(Params {
        train_start,
        train_end,
        harmonics,
        xbar_train,
        xbar_monitor,
        xbar_sustained,
        lambda: lmbda,
        sigmas,
        rounding,
        persistence: persistence.max(1),
        low,
    })
}

fn dates(years: &[i32], doys: &[f64], times: &[f64], n: usize) -> PyResult<()> {
    if years.len() != n || doys.len() != n || times.len() != n {
        return Err(PyValueError::new_err(format!(
            "{} years, {} days and {} times for {n} dates",
            years.len(),
            doys.len(),
            times.len()
        )));
    }
    if times.windows(2).any(|w| w[1] < w[0]) {
        return Err(PyValueError::new_err("the dates must be in order"));
    }
    Ok(())
}

/// EWMACD of every pixel of values_array (pixels, dates), the dates by their
/// calendar years, days of the year and times (decimal years) -> flags
/// (pixels, dates) and maps (NAMES then the coefficients, pixels).
#[pyfunction]
#[pyo3(signature = (values_array, years, doys, times, train_start, train_end, harmonics = 2, xbar_train = 1.5,
                    xbar_monitor = 20.0, lmbda = 0.3, sigmas = 3.0, rounding = true, persistence = 3,
                    low = f64::NEG_INFINITY, n_jobs = -1, xbar_sustained = false))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn ewmacd_batch<'py>(
    py: Python<'py>,
    values_array: PyArrayLike2<'py, f64, AllowTypeChange>,
    years: PyArrayLike1<'py, i32, AllowTypeChange>,
    doys: PyArrayLike1<'py, f64, AllowTypeChange>,
    times: PyArrayLike1<'py, f64, AllowTypeChange>,
    train_start: i32,
    train_end: i32,
    harmonics: usize,
    xbar_train: f64,
    xbar_monitor: f64,
    lmbda: f64,
    sigmas: f64,
    rounding: bool,
    persistence: usize,
    low: f64,
    n_jobs: i32,
    xbar_sustained: bool,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let p = params(
        train_start,
        train_end,
        harmonics,
        xbar_train,
        xbar_monitor,
        lmbda,
        sigmas,
        rounding,
        persistence,
        low,
        xbar_sustained,
    )?;
    let view = values_array.as_array();
    let (n_pixels, n_dates) = view.dim();
    let years: Vec<i32> = years.as_array().to_vec();
    let doys: Vec<f64> = doys.as_array().to_vec();
    let times: Vec<f64> = times.as_array().to_vec();
    dates(&years, &doys, &times, n_dates)?;
    let values = c_order(&view);
    let values: &[f64] = &values;
    let (flags, maps) = py.detach(|| ewmacd::batch(values, n_pixels, &years, &doys, &times, &p, n_jobs));
    let rows = ewmacd::NAMES.len() + p.n_coefficients();
    Ok((
        PyArray1::from_vec(py, flags).reshape([n_pixels, n_dates])?,
        PyArray1::from_vec(py, maps).reshape([rows, n_pixels])?,
    ))
}

/// EWMACD of one series, everything its chart shows: flags, ewma, limit,
/// fitted (per date), charted (per date), beta, sigma, rmse, r2 and the
/// events (break_time, severity, recovery_time, gain_time, state).
#[pyfunction]
#[pyo3(signature = (values, years, doys, times, train_start, train_end, harmonics = 2, xbar_train = 1.5,
                    xbar_monitor = 20.0, lmbda = 0.3, sigmas = 3.0, rounding = true, persistence = 3,
                    low = f64::NEG_INFINITY, xbar_sustained = false))]
#[allow(clippy::too_many_arguments)]
fn ewmacd_pixel<'py>(
    py: Python<'py>,
    values: PyArrayLike1<'py, f64, AllowTypeChange>,
    years: PyArrayLike1<'py, i32, AllowTypeChange>,
    doys: PyArrayLike1<'py, f64, AllowTypeChange>,
    times: PyArrayLike1<'py, f64, AllowTypeChange>,
    train_start: i32,
    train_end: i32,
    harmonics: usize,
    xbar_train: f64,
    xbar_monitor: f64,
    lmbda: f64,
    sigmas: f64,
    rounding: bool,
    persistence: usize,
    low: f64,
    xbar_sustained: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let p = params(
        train_start,
        train_end,
        harmonics,
        xbar_train,
        xbar_monitor,
        lmbda,
        sigmas,
        rounding,
        persistence,
        low,
        xbar_sustained,
    )?;
    let values: Vec<f64> = values.as_array().to_vec();
    let years: Vec<i32> = years.as_array().to_vec();
    let doys: Vec<f64> = doys.as_array().to_vec();
    let times: Vec<f64> = times.as_array().to_vec();
    dates(&years, &doys, &times, values.len())?;
    let e = ewmacd::ewmacd(&years, &doys, &times, &values, &p);
    let d = PyDict::new(py);
    d.set_item("flags", PyArray1::from_vec(py, e.flags))?;
    d.set_item("ewma", PyArray1::from_vec(py, e.ewma))?;
    d.set_item("limit", PyArray1::from_vec(py, e.limit))?;
    d.set_item("fitted", PyArray1::from_vec(py, e.fitted))?;
    d.set_item("charted", PyArray1::from_vec(py, e.charted))?;
    d.set_item("beta", PyArray1::from_vec(py, e.beta))?;
    d.set_item("sigma", e.sigma)?;
    d.set_item("rmse", e.rmse)?;
    d.set_item("r2", e.r2)?;
    let ev = e.events;
    d.set_item("break_time", ev.break_time)?;
    d.set_item("severity", ev.severity)?;
    d.set_item("recovery_time", ev.recovery_time)?;
    d.set_item("gain_time", ev.gain_time)?;
    d.set_item("state", ev.state)?;
    Ok(d)
}

/// The column `key` of the dict `of`, of the dtype of `T` and the shape `shape`, in C order.
fn column<T: Element + Copy>(dict: &Bound<'_, PyDict>, of: &str, key: &str, shape: &[usize]) -> PyResult<Vec<T>> {
    let value = dict
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("the {of} has no column '{key}'")))?;
    let want = numpy::dtype::<T>(dict.py());
    let Ok(a) = value.cast::<PyArrayDyn<T>>() else {
        let got = value.cast::<PyUntypedArray>().map(|a| a.dtype().to_string());
        return Err(PyValueError::new_err(format!(
            "{of}['{key}'] must be an array of {want}, got {}",
            got.unwrap_or_else(|_| "no array".to_string())
        )));
    };
    if a.shape() != shape {
        return Err(PyValueError::new_err(format!(
            "{of}['{key}'] must have the shape {shape:?}, got {:?}",
            a.shape()
        )));
    }
    let a = a.readonly();
    let view = a.as_array();
    Ok(c_order(&view).into_owned())
}

/// Whether the model is of float32 (else float64), and its pixels, by sigma.
fn model_pixels(model: &Bound<'_, PyDict>) -> PyResult<(bool, usize)> {
    let sigma = model
        .get_item("sigma")?
        .ok_or_else(|| PyValueError::new_err("the model has no column 'sigma'"))?;
    if let Ok(a) = sigma.cast::<PyArray1<f32>>() {
        Ok((true, a.len()))
    } else if let Ok(a) = sigma.cast::<PyArray1<f64>>() {
        Ok((false, a.len()))
    } else {
        Err(PyValueError::new_err(
            "model['sigma'] must be a 1-D array of float32 or float64",
        ))
    }
}

fn get_model<R: Real + Element>(d: &Bound<'_, PyDict>, n: usize, n_coef: Option<usize>) -> PyResult<Model<R>> {
    let beta = match n_coef {
        Some(k) => column(d, "model", "beta", &[k, n])?,
        None => Vec::new(),
    };
    Ok(Model {
        beta,
        s0: column(d, "model", "s0", &[n])?,
        sigma: column(d, "model", "sigma", &[n])?,
    })
}

/// The rows of the (rows, pixels) column `key` of the state, at least `min`.
fn rows_of(d: &Bound<'_, PyDict>, key: &str, min: usize) -> PyResult<usize> {
    let column = d
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("the state has no column '{key}'")))?;
    let shape = column.cast::<PyUntypedArray>().map(|a| a.shape().to_vec());
    match shape.as_deref() {
        Ok(&[rows, _]) if rows >= min => Ok(rows),
        _ => Err(PyValueError::new_err(format!(
            "state['{key}'] must be an array (rows, pixels) of at least {min} rows"
        ))),
    }
}

/// The columns of the held anomalies, which a state has only with xbar_sustained.
const HELD: [&str; 3] = ["held_residual", "held_date", "large_run"];

/// The state's columns; `rows` those of pending and of held, or what the state itself has.
fn get_state<R: Real + Element>(d: &Bound<'_, PyDict>, n: usize, rows: Option<(usize, usize)>) -> PyResult<State<R>> {
    let (cap, held) = match rows {
        Some(rows) => rows,
        None => {
            let mut held = 0;
            for key in HELD {
                if d.contains(key)? {
                    held = rows_of(d, "held_date", 1)?;
                }
            }
            (rows_of(d, "pending_flag", 3)?, held)
        }
    };
    if held == 0 {
        for key in HELD {
            if d.contains(key)? {
                return Err(PyValueError::new_err(format!(
                    "the state has the column '{key}', of a monitor with xbar_sustained and persistence above 1 \
                     (a state of other parameters)"
                )));
            }
        }
    }
    let one = [n];
    let two = [cap, n];
    let waiting = [held, n];
    Ok(State {
        held_residual: if held > 0 {
            column(d, "state", "held_residual", &waiting)?
        } else {
            Vec::new()
        },
        held_date: if held > 0 {
            column(d, "state", "held_date", &waiting)?
        } else {
            Vec::new()
        },
        large_run: if held > 0 {
            column(d, "state", "large_run", &one)?
        } else {
            Vec::new()
        },
        z: column(d, "state", "z", &one)?,
        count: column(d, "state", "count", &one)?,
        last: column(d, "state", "last", &one)?,
        run_len: column(d, "state", "run_len", &one)?,
        n_pending: column(d, "state", "n_pending", &one)?,
        pending_flag: column(d, "state", "pending_flag", &two)?,
        pending_date: column(d, "state", "pending_date", &two)?,
        break_date: column(d, "state", "break_date", &one)?,
        recovery_date: column(d, "state", "recovery_date", &one)?,
        gain_date: column(d, "state", "gain_date", &one)?,
        confirm_date: column(d, "state", "confirm_date", &one)?,
        last_date: column(d, "state", "last_date", &one)?,
        severity: column(d, "state", "severity", &one)?,
        latest_date: column(d, "state", "latest_date", &one)?,
        latest_confirm: column(d, "state", "latest_confirm", &one)?,
        latest_end: column(d, "state", "latest_end", &one)?,
        latest_severity: column(d, "state", "latest_severity", &one)?,
    })
}

/// A (rows, pixels) array of the flat column `v`.
fn two<T: Element>(py: Python<'_>, v: Vec<T>, rows: usize, n: usize) -> PyResult<Bound<'_, PyArray2<T>>> {
    PyArray1::from_vec(py, v).reshape([rows, n])
}

fn model_dict<R: Real + Element>(py: Python<'_>, m: Model<R>) -> PyResult<Bound<'_, PyDict>> {
    let n = m.sigma.len();
    let d = PyDict::new(py);
    d.set_item("beta", two(py, m.beta.clone(), m.beta.len() / n.max(1), n)?)?;
    d.set_item("s0", PyArray1::from_vec(py, m.s0))?;
    d.set_item("sigma", PyArray1::from_vec(py, m.sigma))?;
    Ok(d)
}

fn state_dict<R: Real + Element>(py: Python<'_>, s: State<R>) -> PyResult<Bound<'_, PyDict>> {
    let n = s.z.len();
    let cap = s.pending_flag.len() / n.max(1);
    let d = PyDict::new(py);
    d.set_item("z", PyArray1::from_vec(py, s.z))?;
    d.set_item("count", PyArray1::from_vec(py, s.count))?;
    d.set_item("last", PyArray1::from_vec(py, s.last))?;
    d.set_item("run_len", PyArray1::from_vec(py, s.run_len))?;
    d.set_item("n_pending", PyArray1::from_vec(py, s.n_pending))?;
    d.set_item("pending_flag", two(py, s.pending_flag, cap, n)?)?;
    d.set_item("pending_date", two(py, s.pending_date, cap, n)?)?;
    d.set_item("break_date", PyArray1::from_vec(py, s.break_date))?;
    d.set_item("recovery_date", PyArray1::from_vec(py, s.recovery_date))?;
    d.set_item("gain_date", PyArray1::from_vec(py, s.gain_date))?;
    d.set_item("confirm_date", PyArray1::from_vec(py, s.confirm_date))?;
    d.set_item("last_date", PyArray1::from_vec(py, s.last_date))?;
    d.set_item("severity", PyArray1::from_vec(py, s.severity))?;
    d.set_item("latest_date", PyArray1::from_vec(py, s.latest_date))?;
    d.set_item("latest_confirm", PyArray1::from_vec(py, s.latest_confirm))?;
    d.set_item("latest_end", PyArray1::from_vec(py, s.latest_end))?;
    d.set_item("latest_severity", PyArray1::from_vec(py, s.latest_severity))?;
    if !s.large_run.is_empty() {
        let held = s.held_date.len() / n;
        d.set_item("held_residual", two(py, s.held_residual, held, n)?)?;
        d.set_item("held_date", two(py, s.held_date, held, n)?)?;
        d.set_item("large_run", PyArray1::from_vec(py, s.large_run))?;
    }
    Ok(d)
}

/// The dates of a monitoring call, checked: one of each per column of values, increasing.
fn monitor_dates(years: &[i32], doys: &[f64], dates: &[i64], n: usize) -> PyResult<Vec<u16>> {
    if years.len() != n || doys.len() != n || dates.len() != n {
        return Err(PyValueError::new_err(format!(
            "{} years, {} days and {} dates for {n} dates",
            years.len(),
            doys.len(),
            dates.len()
        )));
    }
    if let Some(&d) = dates.iter().find(|&&d| d < 1 || d > i64::from(u16::MAX)) {
        return Err(PyValueError::new_err(format!(
            "dates are days since 1970-01-01, from 1 to {}, got {d}",
            u16::MAX
        )));
    }
    if dates.windows(2).any(|w| w[1] <= w[0]) {
        return Err(PyValueError::new_err("the dates must be strictly increasing"));
    }
    Ok(dates.iter().map(|&d| d as u16).collect())
}

fn monitor_persistence(p: &Params) -> PyResult<()> {
    if p.persistence > usize::from(u16::MAX) {
        return Err(PyValueError::new_err(format!(
            "persistence must be at most {}, got {}",
            u16::MAX,
            p.persistence
        )));
    }
    if monitor::held_capacity(p) > 0 && p.persistence > i16::MAX as usize {
        return Err(PyValueError::new_err(format!(
            "with xbar_sustained, persistence must be at most {}, got {}",
            i16::MAX,
            p.persistence
        )));
    }
    Ok(())
}

type MonitorStart<'py> = (Bound<'py, PyDict>, Bound<'py, PyDict>, u16, Bound<'py, PyDict>);

fn run_start<'py, R: Real + Element>(
    py: Python<'py>,
    values: &[f64],
    n_pixels: usize,
    d: &Dates,
    p: &Params,
    n_jobs: i32,
) -> PyResult<MonitorStart<'py>> {
    let s: monitor::Start<R> = py.detach(|| monitor::start(values, n_pixels, d, p, n_jobs));
    let fit = PyDict::new(py);
    fit.set_item("rmse", PyArray1::from_vec(py, s.rmse))?;
    fit.set_item("r2", PyArray1::from_vec(py, s.r2))?;
    Ok((model_dict(py, s.model)?, state_dict(py, s.state)?, s.monitor_start, fit))
}

/// EWMACD trained on values (pixels, dates) and run over all of them, keeping
/// each pixel's state; dates are days since 1970-01-01. -> model and state
/// (one array per column), monitor_start (the first date from train_end on, 0
/// without one) and the fit's rmse and r2 (pixels).
#[pyfunction]
#[pyo3(name = "monitor_start")]
#[pyo3(signature = (values, years, doys, dates, train_start, train_end, harmonics = 2, xbar_train = 1.5,
                    xbar_monitor = 20.0, lmbda = 0.3, sigmas = 3.0, rounding = true, persistence = 3,
                    low = f64::NEG_INFINITY, precision = "float32", n_jobs = -1, xbar_sustained = false))]
#[allow(clippy::too_many_arguments)]
fn ewmacd_monitor_start<'py>(
    py: Python<'py>,
    values: PyArrayLike2<'py, f64, AllowTypeChange>,
    years: PyArrayLike1<'py, i32, AllowTypeChange>,
    doys: PyArrayLike1<'py, f64, AllowTypeChange>,
    dates: PyArrayLike1<'py, i64, AllowTypeChange>,
    train_start: i32,
    train_end: i32,
    harmonics: usize,
    xbar_train: f64,
    xbar_monitor: f64,
    lmbda: f64,
    sigmas: f64,
    rounding: bool,
    persistence: usize,
    low: f64,
    precision: &str,
    n_jobs: i32,
    xbar_sustained: bool,
) -> PyResult<MonitorStart<'py>> {
    let p = params(
        train_start,
        train_end,
        harmonics,
        xbar_train,
        xbar_monitor,
        lmbda,
        sigmas,
        rounding,
        persistence,
        low,
        xbar_sustained,
    )?;
    monitor_persistence(&p)?;
    let view = values.as_array();
    let (n_pixels, n_dates) = view.dim();
    let years: Vec<i32> = years.as_array().to_vec();
    let doys: Vec<f64> = doys.as_array().to_vec();
    let dates = monitor_dates(&years, &doys, &dates.as_array().to_vec(), n_dates)?;
    let values = c_order(&view);
    let d = Dates {
        years: &years,
        doys: &doys,
        dates: &dates,
    };
    match precision {
        "float32" => run_start::<f32>(py, &values, n_pixels, &d, &p, n_jobs),
        "float64" => run_start::<f64>(py, &values, n_pixels, &d, &p, n_jobs),
        _ => Err(PyValueError::new_err(format!(
            "precision must be 'float32' or 'float64', got '{precision}'"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_update<'py, R: Real + Element>(
    py: Python<'py>,
    model: &Bound<'py, PyDict>,
    state: &Bound<'py, PyDict>,
    monitor_start: u16,
    values: &[f64],
    (n, n_values): (usize, usize),
    d: &Dates,
    p: &Params,
    n_jobs: i32,
) -> PyResult<(Bound<'py, PyDict>, u16)> {
    let model: Model<R> = get_model(model, n, Some(p.n_coefficients()))?;
    let rows = (monitor::pending_capacity(p), monitor::held_capacity(p));
    let mut state: State<R> = get_state(state, n, Some(rows))?;
    state.check(Some(p.persistence)).map_err(PyValueError::new_err)?;
    if n_values != n {
        return Err(PyValueError::new_err(format!(
            "values has {n_values} pixels and the model {n}"
        )));
    }
    let used = state.last_date.iter().chain(&state.held_date).copied().max();
    let used = used.unwrap_or(0).max(monitor_start);
    if let Some(&first) = d.dates.first() {
        if first <= used {
            return Err(PyValueError::new_err(format!(
                "the new dates must come after those already used: got {first}, after {used}"
            )));
        }
    }
    let start = py.detach(|| monitor::update(&model, &mut state, monitor_start, values, d, p, n_jobs));
    Ok((state_dict(py, state)?, start))
}

/// Takes new dates (values: pixels, dates), all after those already used and of
/// years from train_end on, with the parameters of monitor_start -> the new
/// state (the one given is not changed) and monitor_start.
#[pyfunction]
#[pyo3(name = "monitor_update")]
#[pyo3(signature = (model, state, monitor_start, values, years, doys, dates, train_start, train_end, harmonics = 2,
                    xbar_train = 1.5, xbar_monitor = 20.0, lmbda = 0.3, sigmas = 3.0, rounding = true,
                    persistence = 3, low = f64::NEG_INFINITY, n_jobs = -1, xbar_sustained = false))]
#[allow(clippy::too_many_arguments)]
fn ewmacd_monitor_update<'py>(
    py: Python<'py>,
    model: &Bound<'py, PyDict>,
    state: &Bound<'py, PyDict>,
    monitor_start: u16,
    values: PyArrayLike2<'py, f64, AllowTypeChange>,
    years: PyArrayLike1<'py, i32, AllowTypeChange>,
    doys: PyArrayLike1<'py, f64, AllowTypeChange>,
    dates: PyArrayLike1<'py, i64, AllowTypeChange>,
    train_start: i32,
    train_end: i32,
    harmonics: usize,
    xbar_train: f64,
    xbar_monitor: f64,
    lmbda: f64,
    sigmas: f64,
    rounding: bool,
    persistence: usize,
    low: f64,
    n_jobs: i32,
    xbar_sustained: bool,
) -> PyResult<(Bound<'py, PyDict>, u16)> {
    let p = params(
        train_start,
        train_end,
        harmonics,
        xbar_train,
        xbar_monitor,
        lmbda,
        sigmas,
        rounding,
        persistence,
        low,
        xbar_sustained,
    )?;
    monitor_persistence(&p)?;
    let (single, n) = model_pixels(model)?;
    let view = values.as_array();
    let (n_values, n_dates) = view.dim();
    let years: Vec<i32> = years.as_array().to_vec();
    let doys: Vec<f64> = doys.as_array().to_vec();
    let dates = monitor_dates(&years, &doys, &dates.as_array().to_vec(), n_dates)?;
    if let Some(y) = years.iter().find(|&&y| y < train_end) {
        return Err(PyValueError::new_err(format!(
            "the new dates must be of years from train_end ({train_end}) on, got {y}: the model is trained at the start"
        )));
    }
    let values = c_order(&view);
    let d = Dates {
        years: &years,
        doys: &doys,
        dates: &dates,
    };
    let shape = (n, n_values);
    if single {
        run_update::<f32>(py, model, state, monitor_start, &values, shape, &d, &p, n_jobs)
    } else {
        run_update::<f64>(py, model, state, monitor_start, &values, shape, &d, &p, n_jobs)
    }
}

fn run_events<'py, R: Real + Element>(
    py: Python<'py>,
    model: &Bound<'py, PyDict>,
    state: &Bound<'py, PyDict>,
    n: usize,
    monitor_start: u16,
    n_jobs: i32,
) -> PyResult<Bound<'py, PyDict>> {
    let model: Model<R> = get_model(model, n, None)?;
    let state: State<R> = get_state(state, n, None)?;
    state.check(None).map_err(PyValueError::new_err)?;
    let m = py.detach(|| monitor::events(&model, &state, monitor_start, n_jobs));
    let d = PyDict::new(py);
    d.set_item("break_date", PyArray1::from_vec(py, m.break_date))?;
    d.set_item("severity", PyArray1::from_vec(py, m.severity))?;
    d.set_item("recovery_date", PyArray1::from_vec(py, m.recovery_date))?;
    d.set_item("gain_date", PyArray1::from_vec(py, m.gain_date))?;
    d.set_item("state", PyArray1::from_vec(py, m.state))?;
    d.set_item("confirm_date", PyArray1::from_vec(py, m.confirm_date))?;
    d.set_item("last_date", PyArray1::from_vec(py, m.last_date))?;
    d.set_item("latest_date", PyArray1::from_vec(py, m.latest_date))?;
    d.set_item("latest_confirm", PyArray1::from_vec(py, m.latest_confirm))?;
    d.set_item("latest_end", PyArray1::from_vec(py, m.latest_end))?;
    d.set_item("latest_severity", PyArray1::from_vec(py, m.latest_severity))?;
    d.set_item("pending_date", PyArray1::from_vec(py, m.pending_date))?;
    d.set_item("n_pending", PyArray1::from_vec(py, m.n_pending))?;
    Ok(d)
}

/// The maps at the last date: break_date, severity, recovery_date, gain_date,
/// state, confirm_date (0: the break is still provisional) and last_date; the
/// most recent episode of loss (latest_date, latest_confirm, latest_end: 0
/// while open, latest_severity) and the loss still too short to count
/// (pending_date, n_pending).
#[pyfunction]
#[pyo3(name = "monitor_events")]
#[pyo3(signature = (model, state, monitor_start, n_jobs = -1))]
fn ewmacd_monitor_events<'py>(
    py: Python<'py>,
    model: &Bound<'py, PyDict>,
    state: &Bound<'py, PyDict>,
    monitor_start: u16,
    n_jobs: i32,
) -> PyResult<Bound<'py, PyDict>> {
    let (single, n) = model_pixels(model)?;
    if single {
        run_events::<f32>(py, model, state, n, monitor_start, n_jobs)
    } else {
        run_events::<f64>(py, model, state, n, monitor_start, n_jobs)
    }
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "ewmacd")?;
    m.add(
        "__doc__",
        "EWMACD: monitoring with EWMA control charts (Brooks et al. 2014)",
    )?;
    m.add("NAMES", ewmacd::NAMES.to_vec())?;
    m.add_function(wrap_pyfunction!(ewmacd_batch, &m)?)?;
    m.add_function(wrap_pyfunction!(ewmacd_pixel, &m)?)?;
    m.add_function(wrap_pyfunction!(ewmacd_monitor_start, &m)?)?;
    m.add_function(wrap_pyfunction!(ewmacd_monitor_update, &m)?)?;
    m.add_function(wrap_pyfunction!(ewmacd_monitor_events, &m)?)?;
    Ok(m)
}
