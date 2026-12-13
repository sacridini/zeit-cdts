//! zeit._core.active_sample: Python bindings for 2D spatial active sampling.

use numpy::{AllowTypeChange, PyArray1, PyArrayLike2, PyArrayLike3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use zeit_core::active_sample::{self, SampleMode, SampleOptions};

use crate::arrays::c_order;

fn parse_mode(mode: &str) -> PyResult<SampleMode> {
    match mode.to_ascii_lowercase().as_str() {
        "maximum" => Ok(SampleMode::Maximum),
        "minimum" => Ok(SampleMode::Minimum),
        "confidence" => Ok(SampleMode::Confidence),
        _ => Err(PyValueError::new_err(format!(
            "mode must be 'maximum', 'minimum', or 'confidence', got {mode:?}"
        ))),
    }
}

/// Samples up to `n` spaced pixels from a 2D score array `(nrows, ncols)` -> `(rows, cols, values)`.
#[pyfunction]
#[pyo3(signature = (score, n = 100, window = 10, min_value = f64::NEG_INFINITY, max_value = f64::INFINITY, mode = "maximum", mask = None, n_jobs = -1))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn sample_grid<'py>(
    py: Python<'py>,
    score: PyArrayLike2<'py, f64, AllowTypeChange>,
    n: usize,
    window: usize,
    min_value: f64,
    max_value: f64,
    mode: &str,
    mask: Option<PyArrayLike2<'py, u8, AllowTypeChange>>,
    n_jobs: i32,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let mode = parse_mode(mode)?;
    let view = score.as_array();
    let (nrows, ncols) = view.dim();
    let mask_view = mask.as_ref().map(|m| m.as_array());
    if let Some(ref mv) = mask_view {
        if mv.dim() != (nrows, ncols) {
            return Err(PyValueError::new_err(format!(
                "mask shape {:?} does not match score shape ({nrows}, {ncols})",
                mv.dim()
            )));
        }
    }
    let score_vals = c_order(&view);
    let score_slice: &[f64] = &score_vals;
    let mask_vals = mask_view.as_ref().map(c_order);
    let mask_slice: Option<&[u8]> = mask_vals.as_deref();
    let opts = SampleOptions {
        n,
        window,
        min_value,
        max_value,
        mode,
        n_jobs,
    };
    let points = py
        .detach(|| active_sample::sample_grid(score_slice, mask_slice, nrows, ncols, &opts))
        .map_err(PyValueError::new_err)?;
    let mut rows = Vec::with_capacity(points.len());
    let mut cols = Vec::with_capacity(points.len());
    let mut values = Vec::with_capacity(points.len());
    for p in points {
        rows.push(p.row as i64);
        cols.push(p.col as i64);
        values.push(p.value);
    }
    Ok((
        PyArray1::from_vec(py, rows),
        PyArray1::from_vec(py, cols),
        PyArray1::from_vec(py, values),
    ))
}

/// Samples up to `n` spaced pixels per class from a 3D `(n_classes, nrows, ncols)` array
/// -> `(classes, rows, cols, values)`.
#[pyfunction]
#[pyo3(signature = (probs, n = 20, window = 10, min_value = 0.5, max_value = f64::INFINITY, mode = "confidence", mask = None, n_jobs = -1))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn sample_per_class<'py>(
    py: Python<'py>,
    probs: PyArrayLike3<'py, f64, AllowTypeChange>,
    n: usize,
    window: usize,
    min_value: f64,
    max_value: f64,
    mode: &str,
    mask: Option<PyArrayLike2<'py, u8, AllowTypeChange>>,
    n_jobs: i32,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let mode = parse_mode(mode)?;
    let view = probs.as_array();
    let (n_classes, nrows, ncols) = view.dim();
    let mask_view = mask.as_ref().map(|m| m.as_array());
    if let Some(ref mv) = mask_view {
        if mv.dim() != (nrows, ncols) {
            return Err(PyValueError::new_err(format!(
                "mask shape {:?} does not match probs spatial shape ({nrows}, {ncols})",
                mv.dim()
            )));
        }
    }
    let probs_vals = c_order(&view);
    let probs_slice: &[f64] = &probs_vals;
    let mask_vals = mask_view.as_ref().map(c_order);
    let mask_slice: Option<&[u8]> = mask_vals.as_deref();
    let opts = SampleOptions {
        n,
        window,
        min_value,
        max_value,
        mode,
        n_jobs,
    };
    let per_class = py
        .detach(|| active_sample::sample_per_class(probs_slice, mask_slice, n_classes, nrows, ncols, &opts))
        .map_err(PyValueError::new_err)?;
    let total: usize = per_class.iter().map(Vec::len).sum();
    let mut classes = Vec::with_capacity(total);
    let mut rows = Vec::with_capacity(total);
    let mut cols = Vec::with_capacity(total);
    let mut values = Vec::with_capacity(total);
    for (k, pts) in per_class.into_iter().enumerate() {
        let cls = k as i64;
        for p in pts {
            classes.push(cls);
            rows.push(p.row as i64);
            cols.push(p.col as i64);
            values.push(p.value);
        }
    }
    Ok((
        PyArray1::from_vec(py, classes),
        PyArray1::from_vec(py, rows),
        PyArray1::from_vec(py, cols),
        PyArray1::from_vec(py, values),
    ))
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "active_sample")?;
    m.add(
        "__doc__",
        "2D spatial active sampling (uncertainty / AOA / high-confidence) with spatial non-maximum suppression",
    )?;
    m.add_function(wrap_pyfunction!(sample_grid, &m)?)?;
    m.add_function(wrap_pyfunction!(sample_per_class, &m)?)?;
    Ok(m)
}
