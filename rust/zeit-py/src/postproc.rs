//! zeit._core.postproc: the Python module of zeit-core's post-processing of classifications.

use std::borrow::Cow;

use numpy::ndarray::{ArrayView2, ArrayView3};
use numpy::{AllowTypeChange, PyArray1, PyArray2, PyArray3, PyArrayLike1, PyArrayLike2, PyArrayLike3, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use zeit_core::postproc;

use crate::arrays::c_order;

fn check_neigh_fraction(neigh_fraction: f64) -> PyResult<()> {
    if !(neigh_fraction > 0.0 && neigh_fraction <= 1.0) {
        return Err(PyValueError::new_err(format!(
            "neigh_fraction must be in (0, 1], got {neigh_fraction}"
        )));
    }
    Ok(())
}

fn prepare_probs_segments<'a>(
    probs: &'a ArrayView3<'a, f64>,
    segments: &'a ArrayView2<'a, i32>,
) -> PyResult<((usize, usize, usize), Cow<'a, [f64]>, Cow<'a, [i32]>)> {
    let (nc, ny, nx) = probs.dim();
    if nc == 0 {
        return Err(PyValueError::new_err("probs must have at least 1 class"));
    }
    let (sny, snx) = segments.dim();
    if (sny, snx) != (ny, nx) {
        return Err(PyValueError::new_err(format!(
            "segments shape ({sny}, {snx}) does not match probs spatial shape ({ny}, {nx})"
        )));
    }
    Ok(((nc, ny, nx), c_order(probs), c_order(segments)))
}

/// sits' Bayesian smoothing of probabilities (class, y, x), with one
/// smoothness per class -> the smoothed probabilities (class, y, x).
#[pyfunction]
#[pyo3(signature = (probs, window_size, smoothness, neigh_fraction, n_jobs = -1))]
fn smooth_probs<'py>(
    py: Python<'py>,
    probs: PyArrayLike3<'py, f64, AllowTypeChange>,
    window_size: usize,
    smoothness: PyArrayLike1<'py, f64, AllowTypeChange>,
    neigh_fraction: f64,
    n_jobs: i32,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let view = probs.as_array();
    let (nc, ny, nx) = view.dim();
    let smoothness: Vec<f64> = smoothness.as_array().to_vec();
    if smoothness.len() != nc {
        return Err(PyValueError::new_err(format!(
            "{} smoothness values for {nc} classes",
            smoothness.len()
        )));
    }
    if window_size < 3 || window_size.is_multiple_of(2) {
        return Err(PyValueError::new_err(format!(
            "window_size must be odd and at least 3, got {window_size}"
        )));
    }
    check_neigh_fraction(neigh_fraction)?;
    let values = c_order(&view);
    let values: &[f64] = &values;
    let out =
        py.detach(|| postproc::smooth_probs(values, nc, ny, nx, window_size, &smoothness, neigh_fraction, n_jobs));
    PyArray1::from_vec(py, out).reshape([nc, ny, nx])
}

/// Segment-based Bayesian smoothing of probabilities (class, y, x) given segment IDs (y, x).
#[pyfunction]
#[pyo3(signature = (probs, segments, smoothness, neigh_fraction = 0.5, n_jobs = -1))]
fn smooth_segments<'py>(
    py: Python<'py>,
    probs: PyArrayLike3<'py, f64, AllowTypeChange>,
    segments: PyArrayLike2<'py, i32, AllowTypeChange>,
    smoothness: PyArrayLike1<'py, f64, AllowTypeChange>,
    neigh_fraction: f64,
    n_jobs: i32,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let view = probs.as_array();
    let seg_view = segments.as_array();
    let ((nc, ny, nx), values, segs) = prepare_probs_segments(&view, &seg_view)?;
    let smoothness: Vec<f64> = smoothness.as_array().to_vec();
    if smoothness.len() != nc {
        return Err(PyValueError::new_err(format!(
            "{} smoothness values for {nc} classes",
            smoothness.len()
        )));
    }
    if !smoothness.iter().all(|&s| s.is_finite() && s > 0.0) {
        return Err(PyValueError::new_err("smoothness values must be positive and finite"));
    }
    check_neigh_fraction(neigh_fraction)?;
    let values: &[f64] = &values;
    let segs: &[i32] = &segs;
    let out = py.detach(|| postproc::smooth_segments(values, segs, nc, &smoothness, neigh_fraction, n_jobs));
    PyArray1::from_vec(py, out).reshape([nc, ny, nx])
}

/// Per-segment logit variance of probabilities (class, y, x) given segment IDs (y, x).
#[pyfunction]
#[pyo3(signature = (probs, segments, neigh_fraction = 0.5, n_jobs = -1))]
fn segment_variance<'py>(
    py: Python<'py>,
    probs: PyArrayLike3<'py, f64, AllowTypeChange>,
    segments: PyArrayLike2<'py, i32, AllowTypeChange>,
    neigh_fraction: f64,
    n_jobs: i32,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let view = probs.as_array();
    let seg_view = segments.as_array();
    let ((nc, ny, nx), values, segs) = prepare_probs_segments(&view, &seg_view)?;
    check_neigh_fraction(neigh_fraction)?;
    let values: &[f64] = &values;
    let segs: &[i32] = &segs;
    let out = py.detach(|| postproc::segment_variance(values, segs, nc, neigh_fraction, n_jobs));
    PyArray1::from_vec(py, out).reshape([nc, ny, nx])
}

/// Segment-based labeling from probabilities (class, y, x) and segment IDs (y, x)
/// -> (classes (y, x), probability (y, x), entropy (y, x)).
#[pyfunction]
#[pyo3(signature = (probs, segments, method = "mean", n_jobs = -1))]
fn label_segments<'py>(
    py: Python<'py>,
    probs: PyArrayLike3<'py, f64, AllowTypeChange>,
    segments: PyArrayLike2<'py, i32, AllowTypeChange>,
    method: &str,
    n_jobs: i32,
) -> PyResult<(
    Bound<'py, PyArray2<i32>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
)> {
    let view = probs.as_array();
    let seg_view = segments.as_array();
    let ((nc, ny, nx), values, segs) = prepare_probs_segments(&view, &seg_view)?;
    let method = match method.to_ascii_lowercase().as_str() {
        "mean" => postproc::SegmentLabelMethod::Mean,
        "median" => postproc::SegmentLabelMethod::Median,
        "majority" => postproc::SegmentLabelMethod::Majority,
        _ => {
            return Err(PyValueError::new_err(format!(
                "method must be 'mean', 'median', or 'majority', got {method:?}"
            )));
        }
    };
    let values: &[f64] = &values;
    let segs: &[i32] = &segs;
    let out = py.detach(|| postproc::label_segments(values, segs, nc, method, n_jobs));
    Ok((
        PyArray1::from_vec(py, out.classes).reshape([ny, nx])?,
        PyArray1::from_vec(py, out.probability).reshape([ny, nx])?,
        PyArray1::from_vec(py, out.entropy).reshape([ny, nx])?,
    ))
}

/// Majority filter of a class map (y, x), NaN missing.
#[pyfunction]
#[pyo3(signature = (classes, window_size = 3, iterations = 1, n_jobs = -1))]
fn majority<'py>(
    py: Python<'py>,
    classes: PyArrayLike2<'py, f64, AllowTypeChange>,
    window_size: usize,
    iterations: usize,
    n_jobs: i32,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let view = classes.as_array();
    let (ny, nx) = view.dim();
    if window_size < 1 || window_size.is_multiple_of(2) {
        return Err(PyValueError::new_err(format!(
            "window_size must be odd, got {window_size}"
        )));
    }
    let values = c_order(&view);
    let values: &[f64] = &values;
    let out = py.detach(|| postproc::majority(values, ny, nx, window_size, iterations, n_jobs));
    PyArray1::from_vec(py, out).reshape([ny, nx])
}

/// Minimum mapping unit: the patches of a class map (y, x) smaller than
/// min_size merged into the neighbouring patch of the longest border.
#[pyfunction]
#[pyo3(signature = (classes, min_size, eight = true))]
fn sieve<'py>(
    py: Python<'py>,
    classes: PyArrayLike2<'py, f64, AllowTypeChange>,
    min_size: usize,
    eight: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let view = classes.as_array();
    let (ny, nx) = view.dim();
    let values = c_order(&view);
    let values: &[f64] = &values;
    let out = py.detach(|| postproc::sieve(values, ny, nx, min_size, eight));
    PyArray1::from_vec(py, out).reshape([ny, nx])
}

/// The short excursions of class series (pixels, dates) removed: A B A -> A A A.
#[pyfunction]
#[pyo3(signature = (classes, max_length = 1, n_jobs = -1))]
fn desawtooth<'py>(
    py: Python<'py>,
    classes: PyArrayLike2<'py, f64, AllowTypeChange>,
    max_length: usize,
    n_jobs: i32,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let view = classes.as_array();
    let (n, t) = view.dim();
    let values = c_order(&view);
    let values: &[f64] = &values;
    let out = py.detach(|| postproc::desawtooth(values, n, t, max_length, n_jobs));
    PyArray1::from_vec(py, out).reshape([n, t])
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "postproc")?;
    m.add(
        "__doc__",
        "Post-processing of classifications: sits' Bayesian smoothing, majority, sieve, desawtooth",
    )?;
    m.add_function(wrap_pyfunction!(smooth_probs, &m)?)?;
    m.add_function(wrap_pyfunction!(smooth_segments, &m)?)?;
    m.add_function(wrap_pyfunction!(segment_variance, &m)?)?;
    m.add_function(wrap_pyfunction!(label_segments, &m)?)?;
    m.add_function(wrap_pyfunction!(majority, &m)?)?;
    m.add_function(wrap_pyfunction!(sieve, &m)?)?;
    m.add_function(wrap_pyfunction!(desawtooth, &m)?)?;
    Ok(m)
}
