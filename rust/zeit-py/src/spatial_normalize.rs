//! zeit._core.spatial_normalize: the Python module of zeit-core's spatial normalization.

use numpy::{Element, PyArray3, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use zeit_core::spatial_normalize::{self as core, Frame, Method, Neighbourhood, Params, Real};

/// The dates `(time, y, x)`, C-contiguous: float32 or float64.
#[derive(FromPyObject)]
enum Cube<'py> {
    F32(PyReadonlyArray3<'py, f32>),
    F64(PyReadonlyArray3<'py, f64>),
}

#[allow(clippy::too_many_arguments)]
fn run<'py, T: Real + Element>(
    py: Python<'py>,
    x: &PyReadonlyArray3<'py, T>,
    class: &[u8],
    mask: &[bool],
    classes: usize,
    params: Params,
    frame: Frame,
    n_jobs: i32,
) -> PyResult<Bound<'py, PyAny>> {
    let [nt, ny, nx] = *x.shape() else { unreachable!() };
    let xa = x.as_array();
    let xs = xa
        .to_slice()
        .ok_or_else(|| PyValueError::new_err("the series must be C-contiguous"))?;
    if class.len() != ny * nx || mask.len() != ny * nx {
        return Err(PyValueError::new_err("class and mask must have the (y, x) of the series"));
    }
    let [y0, y1, x0, x1] = frame.out;
    // SAFETY: the core writes every value before anything reads it.
    let out = unsafe { PyArray3::<T>::new(py, [nt, y1 - y0, x1 - x0], false) };
    {
        let mut w = out.readwrite();
        let o = w
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("output not contiguous"))?;
        py.detach(|| core::normalize(xs, nt, ny, nx, class, mask, classes, params, frame, o, n_jobs));
    }
    Ok(out.into_any())
}

/// The dates `(time, y, x)` compared with their surroundings, in the dtype of the input: the rows and columns
/// `out = (y0, y1, x0, x1)` of an image of `full` pixels of which the input starts at `offset`. `class` (0 none,
/// 1..classes) and `mask` (the reference pixels) are `(y, x)` of the input. Exactly one of `window` (with `step`)
/// and `region`.
#[pyfunction]
#[pyo3(signature = (x, class, mask, classes, window, region, step, method, percentile, min_valid, full, offset, out,
                    n_jobs = -1))]
#[allow(clippy::too_many_arguments)]
fn apply<'py>(
    py: Python<'py>,
    x: Cube<'py>,
    class: PyReadonlyArray2<'py, u8>,
    mask: PyReadonlyArray2<'py, bool>,
    classes: usize,
    window: Option<usize>,
    region: Option<usize>,
    step: usize,
    method: &str,
    percentile: f64,
    min_valid: f64,
    full: (usize, usize),
    offset: (usize, usize),
    out: [usize; 4],
    n_jobs: i32,
) -> PyResult<Bound<'py, PyAny>> {
    let method = match method {
        "difference" => Method::Difference,
        "ratio" => Method::Ratio,
        "zscore" => Method::ZScore,
        _ => return Err(PyValueError::new_err("method must be 'difference', 'ratio' or 'zscore'")),
    };
    let form = match (window, region) {
        (Some(window), None) if window % 2 == 1 && step >= 1 && method != Method::ZScore => {
            Neighbourhood::Window { window, step }
        }
        (None, Some(region)) if region >= 1 => Neighbourhood::Region { region },
        _ => {
            return Err(PyValueError::new_err(
                "give window (odd, not with zscore, step >= 1) or region",
            ))
        }
    };
    let class = class
        .as_slice()
        .map_err(|_| PyValueError::new_err("class must be C-contiguous"))?;
    let mask = mask
        .as_slice()
        .map_err(|_| PyValueError::new_err("mask must be C-contiguous"))?;
    if classes == 0 || class.iter().any(|&c| c as usize > classes) {
        return Err(PyValueError::new_err("class values must be 0 to classes"));
    }
    if out[0] > out[1] || out[1] > full.0 || out[2] > out[3] || out[3] > full.1 {
        return Err(PyValueError::new_err("out is outside the image"));
    }
    let params = Params {
        form,
        method,
        percentile,
        min_valid,
    };
    let frame = Frame { full, offset, out };
    match &x {
        Cube::F32(a) => run(py, a, class, mask, classes, params, frame, n_jobs),
        Cube::F64(a) => run(py, a, class, mask, classes, params, frame, n_jobs),
    }
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "spatial_normalize")?;
    m.add("__doc__", "Each date compared with its spatial surroundings")?;
    m.add("MIN_PIXELS", core::MIN_PIXELS)?;
    m.add_function(wrap_pyfunction!(apply, &m)?)?;
    Ok(m)
}
