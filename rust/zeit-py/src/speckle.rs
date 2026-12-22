//! zeit._core.speckle: the Python module of zeit-core's speckle filters.

use numpy::{Element, PyArray4, PyArrayMethods, PyReadonlyArray4, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use zeit_core::sample64::Sample64;
use zeit_core::speckle::{self, Method};

/// The series `(time, band, y, x)`, C-contiguous: int16, uint16, int32, float32 or float64.
#[derive(FromPyObject)]
enum Cube<'py> {
    I16(PyReadonlyArray4<'py, i16>),
    U16(PyReadonlyArray4<'py, u16>),
    I32(PyReadonlyArray4<'py, i32>),
    F32(PyReadonlyArray4<'py, f32>),
    F64(PyReadonlyArray4<'py, f64>),
}

fn run<'py, T: Sample64 + Element>(
    py: Python<'py>,
    x: &PyReadonlyArray4<'py, T>,
    method: Method,
    window: usize,
    missing: &[f64],
    n_jobs: i32,
) -> PyResult<Bound<'py, PyArray4<f32>>> {
    let [nt, nb, ny, nx] = *x.shape() else { unreachable!() };
    let xa = x.as_array();
    let xs = xa
        .to_slice()
        .ok_or_else(|| PyValueError::new_err("the series must be C-contiguous"))?;
    // SAFETY: the core writes every value before anything reads it.
    let out = unsafe { PyArray4::<f32>::new(py, [nt, nb, ny, nx], false) };
    {
        let mut w = out.readwrite();
        let o = w
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("output not contiguous"))?;
        py.detach(|| speckle::speckle_batch(xs, nt, nb, ny, nx, method, window, missing, o, n_jobs));
    }
    Ok(out)
}

/// The series `(time, band, y, x)` of linear power without speckle, float32. `method` is `"quegan"`, `"lee"` (which
/// needs `enl`) or `"refined_lee"` (`window` 7; `enl = None` estimates the noise at each pixel).
#[pyfunction]
#[pyo3(signature = (x, method, window = 7, enl = None, missing = Vec::new(), n_jobs = -1))]
fn apply<'py>(
    py: Python<'py>,
    x: Cube<'py>,
    method: &str,
    window: usize,
    enl: Option<f64>,
    missing: Vec<f64>,
    n_jobs: i32,
) -> PyResult<Bound<'py, PyArray4<f32>>> {
    if window < 3 || window % 2 == 0 {
        return Err(PyValueError::new_err("window must be an odd number of at least 3"));
    }
    if enl.is_some_and(|e| !(e > 0.0)) {
        return Err(PyValueError::new_err("enl must be positive"));
    }
    let method = match (method, enl) {
        ("quegan", _) => Method::Quegan,
        ("lee", Some(e)) => Method::Lee { cu2: 1.0 / e },
        ("refined_lee", e) if window == 7 => Method::RefinedLee {
            cu2: e.map(|e| 1.0 / e),
        },
        _ => {
            return Err(PyValueError::new_err(
                "method must be 'quegan', 'lee' (with enl) or 'refined_lee' (window 7)",
            ))
        }
    };
    match &x {
        Cube::I16(a) => run(py, a, method, window, &missing, n_jobs),
        Cube::U16(a) => run(py, a, method, window, &missing, n_jobs),
        Cube::I32(a) => run(py, a, method, window, &missing, n_jobs),
        Cube::F32(a) => run(py, a, method, window, &missing, n_jobs),
        Cube::F64(a) => run(py, a, method, window, &missing, n_jobs),
    }
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "speckle")?;
    m.add("__doc__", "Speckle filters of radar backscatter")?;
    m.add_function(wrap_pyfunction!(apply, &m)?)?;
    Ok(m)
}
