//! zeit._core.sccd: the Python module of zeit-core's S-CCD.

use numpy::{
    AllowTypeChange, Element, PyArray1, PyArray2, PyArray3, PyArrayDyn, PyArrayLike1, PyArrayLike2, PyArrayLikeDyn,
    PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use zeit_core::ewmacd::monitor::Real;
use zeit_core::sccd::monitor::{self, Alerts, Model, Queue, State, VALUES_PER_BAND};
use zeit_core::sccd::{self, Params};

use crate::arrays::c_order;

#[allow(clippy::too_many_arguments)]
fn params(
    conse: i32,
    prob_threshold: f64,
    outlier_prob: f64,
    max_angle: f64,
    detection_bands: Option<Vec<i32>>,
    tmask_bands: Option<Vec<i32>>,
    valid_min: f64,
    valid_max: f64,
    causal: bool,
    max_queue: i32,
) -> PyResult<Params> {
    if conse < 1 {
        return Err(PyValueError::new_err(format!("conse must be at least 1, got {conse}")));
    }
    for (name, p) in [("prob_threshold", prob_threshold), ("outlier_prob", outlier_prob)] {
        if !(p > 0.0 && p < 1.0) {
            return Err(PyValueError::new_err(format!("{name} must be in (0, 1), got {p}")));
        }
    }
    if max_queue < 0 {
        return Err(PyValueError::new_err(format!(
            "max_queue must not be negative, got {max_queue}"
        )));
    }
    Ok(Params {
        conse,
        prob_threshold,
        outlier_prob,
        max_angle,
        detection_bands: detection_bands.unwrap_or_default(),
        tmask_bands: tmask_bands.unwrap_or_default(),
        valid_min,
        valid_max,
        causal,
        max_queue,
    })
}

/// S-CCD of one pixel: values (bands, dates), dates (Python ordinal days), qa (Fmask codes) ->
/// a dict of the segments (t_start, t_end, t_break, change_prob, num_obs, coefs (segments,
/// bands, 6), rmse, magnitude), the near-real-time state (mode, n_anomalies, anomaly_start,
/// anomaly_statistic, anomaly_magnitude, last_statistic, last_date, n_queue), the trace per
/// date (status, statistic, predicted, trend, annual, semiannual (dates, bands)) and the
/// change threshold.
#[pyfunction]
#[pyo3(signature = (dates, values, qa, conse = 6, prob_threshold = 0.99, outlier_prob = 0.99999, max_angle = 30.0,
                    detection_bands = None, tmask_bands = None, valid_min = 0.0, valid_max = 10000.0,
                    causal = false, max_queue = 0))]
#[allow(clippy::too_many_arguments)]
fn sccd_pixel<'py>(
    py: Python<'py>,
    dates: PyArrayLike1<'py, i32, AllowTypeChange>,
    values: PyArrayLike2<'py, f64, AllowTypeChange>,
    qa: PyArrayLike1<'py, i32, AllowTypeChange>,
    conse: i32,
    prob_threshold: f64,
    outlier_prob: f64,
    max_angle: f64,
    detection_bands: Option<Vec<i32>>,
    tmask_bands: Option<Vec<i32>>,
    valid_min: f64,
    valid_max: f64,
    causal: bool,
    max_queue: i32,
) -> PyResult<Bound<'py, PyDict>> {
    let p = params(
        conse,
        prob_threshold,
        outlier_prob,
        max_angle,
        detection_bands,
        tmask_bands,
        valid_min,
        valid_max,
        causal,
        max_queue,
    )?;
    let dates: Vec<i32> = dates.as_array().to_vec();
    let qa: Vec<i32> = qa.as_array().to_vec();
    let view = values.as_array();
    let bands: Vec<Vec<f64>> = view.outer_iter().map(|r| r.to_vec()).collect();
    let r = py
        .detach(|| sccd::sccd(&dates, &bands, &qa, &p))
        .map_err(PyValueError::new_err)?;
    let nb = bands.len();
    let nt = dates.len();
    let ns = r.segments.len();
    let d = PyDict::new(py);
    let seg = |f: &dyn Fn(&sccd::Segment) -> f64| PyArray1::from_vec(py, r.segments.iter().map(f).collect());
    d.set_item("t_start", seg(&|s| s.t_start as f64))?;
    d.set_item("t_end", seg(&|s| s.t_end as f64))?;
    d.set_item("t_break", seg(&|s| s.t_break as f64))?;
    d.set_item("change_prob", seg(&|s| s.change_prob))?;
    d.set_item("num_obs", seg(&|s| s.num_obs as f64))?;
    let per_band = |f: &dyn Fn(&sccd::Segment) -> &Vec<f64>| -> PyResult<Bound<'py, PyArray2<f64>>> {
        let v: Vec<f64> = r.segments.iter().flat_map(|s| f(s).iter().copied()).collect();
        PyArray1::from_vec(py, v).reshape([ns, nb])
    };
    d.set_item("rmse", per_band(&|s| &s.rmse)?)?;
    d.set_item("magnitude", per_band(&|s| &s.magnitude)?)?;
    let coefs: Vec<f64> = r
        .segments
        .iter()
        .flat_map(|s| s.coefs.iter().flat_map(|c| c.iter().copied()))
        .collect();
    d.set_item("coefs", PyArray1::from_vec(py, coefs).reshape([ns, nb, sccd::NUM_C])?)?;
    let m = &r.monitor;
    d.set_item("mode", m.mode)?;
    d.set_item("n_anomalies", m.n_anomalies)?;
    d.set_item("anomaly_start", m.anomaly_start)?;
    d.set_item("anomaly_statistic", m.anomaly_statistic)?;
    d.set_item("anomaly_magnitude", PyArray1::from_vec(py, m.anomaly_magnitude.clone()))?;
    d.set_item("last_statistic", m.last_statistic)?;
    d.set_item("last_date", m.last_date)?;
    d.set_item("n_queue", m.n_queue)?;
    let t = r.trace;
    d.set_item("status", PyArray1::from_vec(py, t.status))?;
    d.set_item("statistic", PyArray1::from_vec(py, t.statistic))?;
    for (name, v) in [
        ("predicted", t.predicted),
        ("trend", t.trend),
        ("annual", t.annual),
        ("semiannual", t.semiannual),
    ] {
        d.set_item(name, PyArray1::from_vec(py, v).reshape([nt, nb])?)?;
    }
    d.set_item("threshold", r.threshold)?;
    Ok(d)
}

/// S-CCD of a batch of pixels: values [Y, X, Bands, Time], qa [Y, X, Time], dates [Time] ->
/// [Y*X, max_segments * segment_width + 1 + monitor_width] (see zeit_core::sccd::sccd_batch).
#[pyfunction]
#[pyo3(signature = (values_array, qa_array, dates_array, conse = 6, prob_threshold = 0.99, outlier_prob = 0.99999,
                    max_angle = 30.0, detection_bands = None, tmask_bands = None, valid_min = 0.0,
                    valid_max = 10000.0, max_segments = 6, n_jobs = -1, causal = false, max_queue = 0))]
#[allow(clippy::too_many_arguments)]
fn sccd_batch<'py>(
    py: Python<'py>,
    values_array: PyArrayLikeDyn<'py, f64, AllowTypeChange>,
    qa_array: PyArrayLikeDyn<'py, i32, AllowTypeChange>,
    dates_array: PyArrayLike1<'py, i32, AllowTypeChange>,
    conse: i32,
    prob_threshold: f64,
    outlier_prob: f64,
    max_angle: f64,
    detection_bands: Option<Vec<i32>>,
    tmask_bands: Option<Vec<i32>>,
    valid_min: f64,
    valid_max: f64,
    max_segments: i32,
    n_jobs: i32,
    causal: bool,
    max_queue: i32,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let p = params(
        conse,
        prob_threshold,
        outlier_prob,
        max_angle,
        detection_bands,
        tmask_bands,
        valid_min,
        valid_max,
        causal,
        max_queue,
    )?;
    let view = values_array.as_array();
    if view.ndim() != 4 {
        return Err(PyValueError::new_err("values_array must be 4D [Y, X, Bands, Time]"));
    }
    let sh = view.shape();
    let (pixels, nb, times) = (sh[0] * sh[1], sh[2], sh[3]);
    if max_segments < 0 {
        return Err(PyValueError::new_err("max_segments must not be negative"));
    }
    let qa: Vec<i32> = qa_array.as_array().iter().copied().collect();
    if qa.len() != pixels * times {
        return Err(PyValueError::new_err("qa_array must be [Y, X, Time]"));
    }
    let dates: Vec<i32> = dates_array.as_array().to_vec();
    if dates.len() != times {
        return Err(PyValueError::new_err("dates_array must have one date per time step"));
    }
    let values = c_order(&view);
    let values: &[f64] = &values;
    let ms = max_segments as usize;
    let out = py
        .detach(|| sccd::sccd_batch(values, &qa, &dates, pixels, nb, &p, ms, n_jobs))
        .map_err(PyValueError::new_err)?;
    let width = ms * sccd::segment_width(nb) + 1 + sccd::monitor_width(nb);
    PyArray1::from_vec(py, out).reshape([pixels, width])
}

/// The change threshold, chi2inv(prob_threshold, detection bands), with `n_bands` bands.
#[pyfunction]
#[pyo3(signature = (n_bands, prob_threshold = 0.99, detection_bands = None))]
fn threshold(n_bands: usize, prob_threshold: f64, detection_bands: Option<Vec<i32>>) -> PyResult<f64> {
    let p = params(
        6,
        prob_threshold,
        0.99999,
        30.0,
        detection_bands,
        None,
        0.0,
        10000.0,
        false,
        0,
    )?;
    sccd::threshold(&p, n_bands).map_err(PyValueError::new_err)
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

/// Whether the model is of float32 (else float64), its bands and its pixels, by filter.
fn model_shape(model: &Bound<'_, PyDict>) -> PyResult<(bool, usize, usize)> {
    let filter = model
        .get_item("filter")?
        .ok_or_else(|| PyValueError::new_err("the model has no column 'filter'"))?;
    let (single, shape) = if let Ok(a) = filter.cast::<PyArray2<f32>>() {
        (true, a.shape().to_vec())
    } else if let Ok(a) = filter.cast::<PyArray2<f64>>() {
        (false, a.shape().to_vec())
    } else {
        return Err(PyValueError::new_err(
            "model['filter'] must be a 2-D array of float32 or float64",
        ));
    };
    let (rows, n) = (shape[0], shape[1]);
    if rows == 0 || rows % VALUES_PER_BAND != 0 {
        return Err(PyValueError::new_err(format!(
            "model['filter'] must have {VALUES_PER_BAND} rows per band, got {rows}"
        )));
    }
    Ok((single, rows / VALUES_PER_BAND, n))
}

fn get_model<R: Real + Element>(d: &Bound<'_, PyDict>, nb: usize, n: usize) -> PyResult<Model<R>> {
    Ok(Model {
        filter: column(d, "model", "filter", &[nb * VALUES_PER_BAND, n])?,
    })
}

/// The state's columns: (pixels) but those of the magnitudes, (bands, pixels).
macro_rules! columns {
    ($do:ident) => {
        $do!(
            mode, n_clear, n_images, model_start, model_last, n_obs, next, first, n_queue, last_break, n_models,
            n_breaks, last_date, n_anomalies, anomaly_start, anomaly_statistic, last_statistic, loss_date,
            loss_confirm, recovered;
            anomaly_magnitude, loss_magnitude
        )
    };
}

fn get_state(d: &Bound<'_, PyDict>, nb: usize, n: usize) -> PyResult<State> {
    macro_rules! get {
        ($($one:ident),*; $($band:ident),*) => {
            State {
                $($one: column(d, "state", stringify!($one), &[n])?,)*
                $($band: column(d, "state", stringify!($band), &[nb, n])?,)*
            }
        };
    }
    Ok(columns!(get))
}

fn get_queue<R: Real + Element>(d: &Bound<'_, PyDict>, nb: usize, state: &State) -> PyResult<Queue<R>> {
    let total: usize = state.n_queue.iter().map(|&q| usize::from(q)).sum();
    Ok(Queue {
        day: column(d, "queue", "day", &[total])?,
        value: column(d, "queue", "value", &[nb, total])?,
    })
}

type Columns<'py> = (Bound<'py, PyDict>, Bound<'py, PyDict>, Bound<'py, PyDict>);

/// A (rows, cols) array of the flat column `v`.
fn two<T: Element>(py: Python<'_>, v: Vec<T>, rows: usize, cols: usize) -> PyResult<Bound<'_, PyArray2<T>>> {
    PyArray1::from_vec(py, v).reshape([rows, cols])
}

fn dicts<'py, R: Real + Element>(
    py: Python<'py>,
    (model, state, queue): (Model<R>, State, Queue<R>),
    nb: usize,
) -> PyResult<Columns<'py>> {
    let n = state.mode.len();
    let m = PyDict::new(py);
    m.set_item("filter", two(py, model.filter, nb * VALUES_PER_BAND, n)?)?;
    let s = PyDict::new(py);
    macro_rules! set {
        ($($one:ident),*; $($band:ident),*) => {
            $(s.set_item(stringify!($one), PyArray1::from_vec(py, state.$one))?;)*
            $(s.set_item(stringify!($band), two(py, state.$band, nb, n)?)?;)*
        };
    }
    columns!(set);
    let q = PyDict::new(py);
    let total = queue.day.len();
    q.set_item("day", PyArray1::from_vec(py, queue.day))?;
    q.set_item("value", two(py, queue.value, nb, total)?)?;
    Ok((m, s, q))
}

/// The model, state and queue of `n` pixels of `n_bands` bands before any date.
#[pyfunction]
#[pyo3(signature = (n, n_bands, precision = "float64"))]
fn monitor_new<'py>(py: Python<'py>, n: usize, n_bands: usize, precision: &str) -> PyResult<Columns<'py>> {
    if n_bands == 0 {
        return Err(PyValueError::new_err("n_bands must be at least 1"));
    }
    match precision {
        "float32" => dicts(py, monitor::new::<f32>(n, n_bands), n_bands),
        "float64" => dicts(py, monitor::new::<f64>(n, n_bands), n_bands),
        _ => Err(PyValueError::new_err(format!(
            "precision must be 'float32' or 'float64', got '{precision}'"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_update<'py, R: Real + Element>(
    py: Python<'py>,
    (model, state, queue): (&Bound<'py, PyDict>, &Bound<'py, PyDict>, &Bound<'py, PyDict>),
    values: &[f64],
    qa: &[i32],
    dates: &[i32],
    (nb, n): (usize, usize),
    p: &Params,
    alerts: &Alerts,
    n_jobs: i32,
) -> PyResult<Columns<'py>> {
    let model: Model<R> = get_model(model, nb, n)?;
    let state = get_state(state, nb, n)?;
    let queue: Queue<R> = get_queue(queue, nb, &state)?;
    let out = py
        .detach(|| monitor::update(&model, &state, &queue, values, qa, dates, nb, p, alerts, n_jobs))
        .map_err(PyValueError::new_err)?;
    dicts(py, out, nb)
}

/// Takes new dates of the pixels of a state: values [pixels, bands, dates], qa [pixels, dates] (Fmask
/// codes), dates (Python ordinal days, increasing and after those already used) -> the new model,
/// state and queue (those given are not changed). alert_from: an ordinal day (0: every break); rule:
/// the positions of red, nir and swir1 (see zeit_core::sccd::monitor).
#[pyfunction]
#[pyo3(name = "monitor_update")]
#[pyo3(signature = (model, state, queue, values, qa, dates, conse = 6, prob_threshold = 0.99, outlier_prob = 0.99999,
                    max_angle = 30.0, detection_bands = None, tmask_bands = None, valid_min = 0.0,
                    valid_max = 10000.0, max_queue = 0, alert_from = 0, rule = None, gain = false, n_jobs = -1))]
#[allow(clippy::too_many_arguments)]
fn sccd_monitor_update<'py>(
    py: Python<'py>,
    model: &Bound<'py, PyDict>,
    state: &Bound<'py, PyDict>,
    queue: &Bound<'py, PyDict>,
    values: PyArrayLikeDyn<'py, f64, AllowTypeChange>,
    qa: PyArrayLike2<'py, i32, AllowTypeChange>,
    dates: PyArrayLike1<'py, i32, AllowTypeChange>,
    conse: i32,
    prob_threshold: f64,
    outlier_prob: f64,
    max_angle: f64,
    detection_bands: Option<Vec<i32>>,
    tmask_bands: Option<Vec<i32>>,
    valid_min: f64,
    valid_max: f64,
    max_queue: i32,
    alert_from: i32,
    rule: Option<Vec<i64>>,
    gain: bool,
    n_jobs: i32,
) -> PyResult<Columns<'py>> {
    let p = params(
        conse,
        prob_threshold,
        outlier_prob,
        max_angle,
        detection_bands,
        tmask_bands,
        valid_min,
        valid_max,
        true,
        max_queue,
    )?;
    let (single, nb, n) = model_shape(model)?;
    let rule = match rule {
        None => None,
        Some(r) => match r[..] {
            [a, b, c] if r.iter().all(|&v| v >= 0 && (v as u64) < nb as u64) => {
                Some([a as usize, b as usize, c as usize])
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "rule must be the positions of red, nir and swir1 among the {nb} bands, got {r:?}"
                )))
            }
        },
    };
    let alerts = Alerts {
        from: alert_from,
        rule,
        gain,
    };
    let dates: Vec<i32> = dates.as_array().to_vec();
    let view = values.as_array();
    if view.shape() != [n, nb, dates.len()] {
        return Err(PyValueError::new_err(format!(
            "values must have the shape [{n}, {nb}, {}] (pixels, bands, dates), got {:?}",
            dates.len(),
            view.shape()
        )));
    }
    let qa = qa.as_array();
    if qa.shape() != [n, dates.len()] {
        return Err(PyValueError::new_err(format!(
            "qa must have the shape [{n}, {}] (pixels, dates), got {:?}",
            dates.len(),
            qa.shape()
        )));
    }
    let values = c_order(&view);
    let qa = c_order(&qa);
    let columns = (model, state, queue);
    if single {
        run_update::<f32>(py, columns, &values, &qa, &dates, (nb, n), &p, &alerts, n_jobs)
    } else {
        run_update::<f64>(py, columns, &values, &qa, &dates, (nb, n), &p, &alerts, n_jobs)
    }
}

fn run_segments<'py, R: Real + Element>(
    py: Python<'py>,
    model: &Bound<'py, PyDict>,
    state: &Bound<'py, PyDict>,
    (nb, n): (usize, usize),
) -> PyResult<Bound<'py, PyDict>> {
    let model: Model<R> = get_model(model, nb, n)?;
    let state = get_state(state, nb, n)?;
    let s = py
        .detach(|| monitor::segments(&model, &state, nb))
        .map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("t_start", PyArray1::from_vec(py, s.t_start))?;
    d.set_item("t_end", PyArray1::from_vec(py, s.t_end))?;
    d.set_item("num_obs", PyArray1::from_vec(py, s.num_obs))?;
    let coefs: Bound<'py, PyArray3<f64>> = PyArray1::from_vec(py, s.coefs).reshape([n, nb, sccd::NUM_C])?;
    d.set_item("coefs", coefs)?;
    d.set_item("rmse", two(py, s.rmse, n, nb)?)?;
    Ok(d)
}

/// The open model of each pixel: t_start and t_end (ordinal days of its first and last observations),
/// num_obs, coefs (pixels, bands, 6) and rmse (pixels, bands); 0 and NaN without one.
#[pyfunction]
#[pyo3(name = "monitor_segments")]
fn sccd_monitor_segments<'py>(
    py: Python<'py>,
    model: &Bound<'py, PyDict>,
    state: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let (single, nb, n) = model_shape(model)?;
    if single {
        run_segments::<f32>(py, model, state, (nb, n))
    } else {
        run_segments::<f64>(py, model, state, (nb, n))
    }
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "sccd")?;
    m.add(
        "__doc__",
        "S-CCD: stochastic continuous change detection (Ye et al. 2021)",
    )?;
    m.add("NUM_C", sccd::NUM_C)?;
    m.add_function(wrap_pyfunction!(sccd_pixel, &m)?)?;
    m.add_function(wrap_pyfunction!(sccd_batch, &m)?)?;
    m.add_function(wrap_pyfunction!(threshold, &m)?)?;
    m.add_function(wrap_pyfunction!(monitor_new, &m)?)?;
    m.add_function(wrap_pyfunction!(sccd_monitor_update, &m)?)?;
    m.add_function(wrap_pyfunction!(sccd_monitor_segments, &m)?)?;
    Ok(m)
}
