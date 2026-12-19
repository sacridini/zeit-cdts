//! zeit._core.fmask_landsat: a minimal binding of the Landsat branch of the Fmask 4.7 port (`zeit_core::fmask`: the
//! parameters of the sensors, the brightness temperature (BT) tests, `NormalizeBT`), for the comparison with GNU Octave
//! (`benchmarks/vs_originals/fmask4_landsat.py`). No public API. Images are 1-D arrays of `rows * cols`, row-major.

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use zeit_core::fmask::commission;
use zeit_core::fmask::detect::{self, CloudThermal, FmaskParameters, Sensor, Toa20};
use zeit_core::fmask::mlab;
use zeit_core::fmask::thermal::{self, BtNorm};

type A1<'py, T> = PyReadonlyArray1<'py, T>;

fn sl<'a, T: numpy::Element>(a: &'a A1<'_, T>) -> PyResult<&'a [T]> {
    a.as_slice().map_err(|_| PyValueError::new_err("arrays must be contiguous"))
}

fn opt<'a, T: numpy::Element>(a: &'a Option<A1<'_, T>>) -> PyResult<Option<&'a [T]>> {
    match a {
        Some(a) => Ok(Some(sl(a)?)),
        None => Ok(None),
    }
}

fn sensor_of(name: &str) -> PyResult<Sensor> {
    Sensor::from_name(name).ok_or_else(|| PyValueError::new_err("sensor must be 'S_MSI', 'L_TM', 'L_ETM_PLUS' or 'L_OLI_TIRS'"))
}

/// `FmaskParameters(sensor)` as `[CloudBuffer, CloudShadowBuffer, SnowBuffer, ThinWeight, CloudProbabilityThershold,
/// PFPCLayerExtensinRadius, PFPCErosionRadius, OutputResolution, ShadowWater]`.
#[pyfunction]
fn parameters(sensor: &str) -> PyResult<Vec<f64>> {
    let p = FmaskParameters::for_sensor(sensor_of(sensor)?);
    Ok(vec![
        p.cloud_buffer,
        p.cloud_shadow_buffer,
        p.snow_buffer,
        p.thin_weight,
        p.cloud_probability_threshold,
        p.pfpc_layer_extension_radius,
        p.pfpc_erosion_radius,
        p.output_resolution,
        p.shadow_water,
    ])
}

/// `DetectSnow` with a BT band.
#[pyfunction]
fn detect_snow<'py>(py: Python<'py>, green: A1<'py, f32>, nir: A1<'py, f32>, bt: A1<'py, f32>, ndsi: A1<'py, f32>) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let (g, n, b, d) = (sl(&green)?, sl(&nir)?, sl(&bt)?, sl(&ndsi)?);
    Ok(PyArray1::from_vec(py, py.detach(|| detect::detect_snow_bt(g, n, Some(b), d))))
}

/// `DetectPotentialPixels` with a BT band; an empty `cirrus` is Landsat 4-7's `BandCirrus = []`. Returns `(idplcd,
/// BandCirrusNormal, whiteness, HOT)` (the normalized cirrus is empty without the band).
#[pyfunction]
#[pyo3(signature = (mask, blue, green, red, nir, swir1, swir2, cirrus, bt, ndvi, ndsi, satu_bv, dem = None))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn detect_potential_pixels<'py>(
    py: Python<'py>,
    mask: A1<'py, u8>,
    blue: A1<'py, f32>,
    green: A1<'py, f32>,
    red: A1<'py, f32>,
    nir: A1<'py, f32>,
    swir1: A1<'py, f32>,
    swir2: A1<'py, f32>,
    cirrus: A1<'py, f32>,
    bt: A1<'py, f32>,
    ndvi: A1<'py, f32>,
    ndsi: A1<'py, f32>,
    satu_bv: A1<'py, u8>,
    dem: Option<A1<'py, f32>>,
) -> PyResult<(Bound<'py, PyArray1<u8>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<f32>>)> {
    let toa = Toa20 { blue: sl(&blue)?, green: sl(&green)?, red: sl(&red)?, nir: sl(&nir)?, swir1: sl(&swir1)?, swir2: sl(&swir2)?, cirrus: sl(&cirrus)? };
    let (m, b, v, s, sb) = (sl(&mask)?, sl(&bt)?, sl(&ndvi)?, sl(&ndsi)?, sl(&satu_bv)?);
    let d = opt(&dem)?;
    let r = py.detach(|| detect::detect_potential_pixels_bt(m, &toa, Some(b), d, v, s, sb));
    Ok((PyArray1::from_vec(py, r.idplcd), PyArray1::from_vec(py, r.cirrus_normal), PyArray1::from_vec(py, r.whiteness), PyArray1::from_vec(py, r.hot)))
}

/// `probwTemperature(BT, idwt, h_pt)`.
#[pyfunction]
fn probw_temperature<'py>(py: Python<'py>, bt: A1<'py, f32>, idwt: A1<'py, u8>, h_pt: f64) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let (b, i) = (sl(&bt)?, sl(&idwt)?);
    Ok(PyArray1::from_vec(py, py.detach(|| thermal::probw_temperature(b, i, h_pt))))
}

/// `problTemperature` of a single BT (a scene without a DEM): `(prob single, t_templ, t_temph)`.
#[pyfunction]
fn probl_temperature_single<'py>(py: Python<'py>, bt: A1<'py, f32>, idclr: A1<'py, u8>, l_pt: f64, h_pt: f64) -> PyResult<(Bound<'py, PyArray1<f32>>, f64, f64)> {
    let (b, i) = (sl(&bt)?.to_vec(), sl(&idclr)?);
    let r = py.detach(|| thermal::probl_temperature(&BtNorm::Single(b), i, l_pt, h_pt));
    match r.prob {
        BtNorm::Single(p) => Ok((PyArray1::from_vec(py, p), r.t_templ, r.t_temph)),
        BtNorm::Double(_) => Err(PyValueError::new_err("unreachable: the class changed")),
    }
}

/// `problTemperature` of a double BT (a scene with a DEM): `(prob double, t_templ, t_temph)`.
#[pyfunction]
fn probl_temperature_double<'py>(py: Python<'py>, bt: A1<'py, f64>, idclr: A1<'py, u8>, l_pt: f64, h_pt: f64) -> PyResult<(Bound<'py, PyArray1<f64>>, f64, f64)> {
    let (b, i) = (sl(&bt)?.to_vec(), sl(&idclr)?);
    let r = py.detach(|| thermal::probl_temperature(&BtNorm::Double(b), i, l_pt, h_pt));
    match r.prob {
        BtNorm::Double(p) => Ok((PyArray1::from_vec(py, p), r.t_templ, r.t_temph)),
        BtNorm::Single(_) => Err(PyValueError::new_err("unreachable: the class changed")),
    }
}

/// `NormalizeBT`: `(bt double, is_double, [rate_lapse, n_samples, p_value, slope])`; without a DEM the single BT comes
/// back as it is (as doubles, `is_double` false).
#[pyfunction]
#[pyo3(signature = (mask, bt, idused, l_pt, h_pt, resolution, rows, cols, dem = None))]
#[allow(clippy::too_many_arguments)]
fn normalize_bt<'py>(
    py: Python<'py>,
    mask: A1<'py, u8>,
    bt: A1<'py, f32>,
    idused: A1<'py, u8>,
    l_pt: f64,
    h_pt: f64,
    resolution: f64,
    rows: usize,
    cols: usize,
    dem: Option<A1<'py, f32>>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, bool, Vec<f64>)> {
    let (m, b, i) = (sl(&mask)?, sl(&bt)?, sl(&idused)?);
    let n = rows * cols;
    let d = opt(&dem)?;
    if [m.len(), b.len(), i.len()].iter().any(|&l| l != n) || d.map_or(false, |d| d.len() != n) {
        return Err(PyValueError::new_err("an array does not have rows * cols values"));
    }
    let (r, info) = py.detach(|| thermal::normalize_bt(d, m, b, i, l_pt, h_pt, resolution, rows, cols));
    let is_double = matches!(r, BtNorm::Double(_));
    Ok((PyArray1::from_vec(py, r.to_f64()), is_double, vec![info.rate_lapse, info.n_samples as f64, info.p_value, info.slope]))
}

/// `stratiedSampleHanlder` of doubles with the distance rule: the 0-based positions of the samples.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn stratied_sample_dist<'py>(
    py: Python<'py>,
    data: A1<'py, f64>,
    dem_b: f64,
    dem_t: f64,
    rows: usize,
    cols: usize,
    total_sample: f64,
    ele_strata: f64,
    distance: f64,
    resolution: f64,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let d = sl(&data)?;
    let r = py.detach(|| thermal::stratied_sample_handler_dist(d, dem_b, dem_t, rows, cols, total_sample, ele_strata, distance, resolution));
    Ok(PyArray1::from_vec(py, r.into_iter().map(|v| v as u64).collect()))
}

/// `(intercept, slope, p-value of the F test)` of `regress`.
#[pyfunction]
fn regress_line(x: A1<'_, f64>, y: A1<'_, f64>) -> PyResult<(f64, f64, f64)> {
    let (x, y) = (sl(&x)?, sl(&y)?);
    if x.len() != y.len() {
        return Err(PyValueError::new_err("x and y must have the same length"));
    }
    Ok(thermal::regress_line(x, y))
}

/// `graythresh` of a vector of singles.
#[pyfunction]
fn graythresh(values: A1<'_, f32>) -> PyResult<f64> {
    Ok(mlab::graythresh_otsu(sl(&values)?))
}

/// `quantile(values, p)` of singles, `p` a probability.
#[pyfunction]
fn quantile(values: A1<'_, f32>, p: f64) -> PyResult<f32> {
    Ok(mlab::quantile(sl(&values)?, p))
}

/// `DetectPotentialCloud` with the BT of Landsat: `(sum_clr, cloud, idused or None, t_templ, t_temph, probs or None)`, probs =
/// `(lprob_final, wprob_final, clr_max, wclr_max)` (single). An empty `cirrus` is `[]` (no thin cloud term).
#[pyfunction]
#[pyo3(signature = (mask, water, swir1, cirrus, satu_green, satu_red, ndvi, ndsi, ndbi, idplcd, whiteness, hot, wpt, cldprob, bt, rows, cols, resolution, dem = None))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn detect_potential_cloud<'py>(
    py: Python<'py>,
    mask: A1<'py, u8>,
    water: A1<'py, u8>,
    swir1: A1<'py, f32>,
    cirrus: A1<'py, f64>,
    satu_green: A1<'py, u8>,
    satu_red: A1<'py, u8>,
    ndvi: A1<'py, f32>,
    ndsi: A1<'py, f32>,
    ndbi: A1<'py, f32>,
    idplcd: A1<'py, u8>,
    whiteness: A1<'py, f32>,
    hot: A1<'py, f32>,
    wpt: f64,
    cldprob: f64,
    bt: A1<'py, f32>,
    rows: usize,
    cols: usize,
    resolution: f64,
    dem: Option<A1<'py, f32>>,
) -> PyResult<(usize, Bound<'py, PyArray1<u8>>, Option<Bound<'py, PyArray1<u8>>>, f64, f64, Option<(Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<f32>>, f32, f32)>)> {
    let (m, w, s1, c, sg, sr) = (sl(&mask)?, sl(&water)?, sl(&swir1)?, sl(&cirrus)?, sl(&satu_green)?, sl(&satu_red)?);
    let (nv, ns, nb, ip, wh, ho) = (sl(&ndvi)?, sl(&ndsi)?, sl(&ndbi)?, sl(&idplcd)?, sl(&whiteness)?, sl(&hot)?);
    let th = CloudThermal { bt: sl(&bt)?, dem: opt(&dem)?, rows, cols, resolution };
    if m.len() != rows * cols || th.bt.len() != rows * cols {
        return Err(PyValueError::new_err("an array does not have rows * cols values"));
    }
    let (r, p) = py.detach(|| detect::detect_potential_cloud_bt(m, w, s1, c, sg, sr, nv, ns, nb, ip, wh, ho, wpt, cldprob, Some(&th)));
    let probs = p.map(|p| (PyArray1::from_vec(py, p.lprob_final), PyArray1::from_vec(py, p.wprob_final), p.clr_max, p.wclr_max));
    Ok((r.sum_clr, PyArray1::from_vec(py, r.cloud), r.idused.map(|v| PyArray1::from_vec(py, v)), r.t_templ, r.t_temph, probs))
}

/// `DetectPotentialFalsePositivePixels` with the BT of Landsat; with `enhanced` the `ndbi` is already the output of EnhanceLine.
#[pyfunction]
#[pyo3(signature = (mask, psnow, ndbi, ndvi, water, rows, cols, resolution, bt, slope = None, cdi = None, enhanced = false))]
#[allow(clippy::too_many_arguments)]
fn detect_potential_false_positive_pixels<'py>(
    py: Python<'py>,
    mask: A1<'py, u8>,
    psnow: A1<'py, u8>,
    ndbi: A1<'py, f32>,
    ndvi: A1<'py, f32>,
    water: A1<'py, u8>,
    rows: usize,
    cols: usize,
    resolution: f64,
    bt: A1<'py, f32>,
    slope: Option<A1<'py, f32>>,
    cdi: Option<A1<'py, f64>>,
    enhanced: bool,
) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let (m, p, nb, nv, w, b) = (sl(&mask)?, sl(&psnow)?, sl(&ndbi)?, sl(&ndvi)?, sl(&water)?, sl(&bt)?);
    if m.len() != rows * cols || b.len() != rows * cols {
        return Err(PyValueError::new_err("an array does not have rows * cols values"));
    }
    let (s, c) = (opt(&slope)?, opt(&cdi)?);
    let r = py.detach(|| {
        if enhanced {
            commission::pfpl_from_enhanced_bt(m, p, s, nb, nv, Some(b), c, w, rows, cols, resolution)
        } else {
            commission::detect_potential_false_positive_pixels_bt(m, p, s, nb, nv, Some(b), c, w, rows, cols, resolution)
        }
    });
    Ok(PyArray1::from_vec(py, r))
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "fmask_landsat")?;
    m.add("__doc__", "The Landsat branch of the Fmask 4.7 port (for the comparison with GNU Octave)")?;
    m.add_function(wrap_pyfunction!(parameters, &m)?)?;
    m.add_function(wrap_pyfunction!(detect_snow, &m)?)?;
    m.add_function(wrap_pyfunction!(detect_potential_pixels, &m)?)?;
    m.add_function(wrap_pyfunction!(probw_temperature, &m)?)?;
    m.add_function(wrap_pyfunction!(probl_temperature_single, &m)?)?;
    m.add_function(wrap_pyfunction!(probl_temperature_double, &m)?)?;
    m.add_function(wrap_pyfunction!(normalize_bt, &m)?)?;
    m.add_function(wrap_pyfunction!(stratied_sample_dist, &m)?)?;
    m.add_function(wrap_pyfunction!(regress_line, &m)?)?;
    m.add_function(wrap_pyfunction!(graythresh, &m)?)?;
    m.add_function(wrap_pyfunction!(quantile, &m)?)?;
    m.add_function(wrap_pyfunction!(detect_potential_cloud, &m)?)?;
    m.add_function(wrap_pyfunction!(detect_potential_false_positive_pixels, &m)?)?;
    Ok(m)
}
