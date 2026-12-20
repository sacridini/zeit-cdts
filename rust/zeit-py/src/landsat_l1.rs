//! zeit._core.landsat_l1: a minimal binding of the Landsat Level 1 functions of zeit-core (a port of FORCE's
//! `parse_metadata_landsat` of `meta-ll.c` and of `bounds_level1`, `impulse_noise_level1` and `convert_level1` of
//! `read-ll.c`), for the comparison with FORCE (`benchmarks/vs_originals/force_l1.py`). The public function comes later.

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use zeit_core::atc::{Atc, C_ZEN};
use zeit_core::landsat_l1;

fn err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// `parse_metadata_landsat` of the bytes of an `MTL.txt` (`d_level1` is the directory the file names are put after,
/// `max_tier` the tier the parameters accept) and, if `dn` is given (`nb * nx * ny` values of `uint16`, band by band),
/// `bounds_level1` (with `buffer_nodata` and `impulse`) and, if `cos_zen` is given too (the cosine of the sun zenith of
/// the coarse grid of the correction, `nx * ny` cells of 5000 m, which is the `cZEN` band of `atc->xy_sun`),
/// `convert_level1`. Returns a dict: the metadata (per band: `rsr_band`, `lmax`, `lmin`, `qmax`, `qmin`, `rmul`, `radd`,
/// `k1`, `k2`, `wavelength`, `fname`, `domain`, `orig_band`; scalars: `lid`, `sensor`, `dtype`, `sat`, `tier`, `nb`,
/// `b_temp`, `b_cirrus` (or None), `nx`, `ny`, `res`, `ulx`, `uly`, `year`, `month`, `day`, `doy`, `hh`, `mm`, `ss`, `tz`,
/// `refsys_id`), the coarse grid (`atc_nx`, `atc_ny`, `atc_res`) and `qai` (`nx * ny`, int16) and `toa` (`nb * nx * ny`,
/// int16, band by band) when asked.
#[pyfunction]
#[pyo3(signature = (mtl, d_level1, max_tier, buffer_nodata, impulse, dn=None, cos_zen=None, n_jobs=1))]
#[allow(clippy::too_many_arguments)]
fn run<'py>(
    py: Python<'py>,
    mtl: &Bound<'py, PyBytes>,
    d_level1: &str,
    max_tier: i32,
    buffer_nodata: bool,
    impulse: bool,
    dn: Option<PyReadonlyArray1<'py, u16>>,
    cos_zen: Option<PyReadonlyArray1<'py, f32>>,
    n_jobs: i32,
) -> PyResult<Bound<'py, PyDict>> {
    let dn = dn
        .as_ref()
        .map(|a| a.as_slice().map_err(|_| PyValueError::new_err("dn must be contiguous")))
        .transpose()?;
    let cos_zen = cos_zen
        .as_ref()
        .map(|a| {
            a.as_slice()
                .map_err(|_| PyValueError::new_err("cos_zen must be contiguous"))
        })
        .transpose()?;
    let mtl = mtl.as_bytes();

    type Out = (landsat_l1::LandsatL1, Atc, Option<(Vec<i16>, Option<Vec<Vec<i16>>>)>);
    let (l1, atc, bq): Out = py
        .detach(|| -> Result<Out, String> {
            let l1 = landsat_l1::parse_metadata(mtl, d_level1, max_tier).map_err(|e| e.to_string())?;
            let mut atc = Atc::allocate(&l1.dn(), &l1.meta).map_err(|e| e.to_string())?;
            let mut bq = None;
            if let Some(dn) = dn {
                let nc = l1.ncols as usize * l1.nrows as usize;
                if dn.len() != l1.nb * nc {
                    return Err(format!(
                        "dn has {} values, not {} x {} x {}",
                        dn.len(),
                        l1.nb,
                        l1.ncols,
                        l1.nrows
                    ));
                }
                let bands: Vec<&[u16]> = dn.chunks(nc.max(1)).collect();
                let mut qai =
                    landsat_l1::bounds_level1(&l1, &bands, buffer_nodata, impulse).map_err(|e| e.to_string())?;
                let mut toa = None;
                if let Some(cz) = cos_zen {
                    if cz.len() != atc.xy_sun.ncell() {
                        return Err(format!(
                            "cos_zen has {} values, the coarse grid has {} x {} cells",
                            cz.len(),
                            atc.xy_sun.nx,
                            atc.xy_sun.ny
                        ));
                    }
                    atc.xy_sun.bands[C_ZEN].copy_from_slice(cz);
                    toa = Some(
                        landsat_l1::convert_level1(&l1, &bands, &mut qai, &atc, n_jobs).map_err(|e| e.to_string())?,
                    );
                }
                bq = Some((qai, toa));
            }
            Ok((l1, atc, bq))
        })
        .map_err(err)?;

    let d = PyDict::new(py);
    let cal = &l1.meta.cal;
    d.set_item("lid", l1.lid)?;
    d.set_item("sensor", &l1.sensor)?;
    d.set_item("dtype", l1.dtype)?;
    d.set_item("sat", l1.sat)?;
    d.set_item("tier", l1.tier)?;
    d.set_item("nb", l1.nb)?;
    d.set_item("b_temp", l1.b_temp)?;
    d.set_item("b_cirrus", l1.b_cirrus)?;
    d.set_item("nx", l1.ncols)?;
    d.set_item("ny", l1.nrows)?;
    d.set_item("res", l1.res)?;
    d.set_item("ulx", l1.ulx)?;
    d.set_item("uly", l1.uly)?;
    let t = &l1.date;
    for (k, v) in [
        ("year", t.year),
        ("month", t.month),
        ("day", t.day),
        ("doy", t.doy),
        ("hh", t.hh),
        ("mm", t.mm),
        ("ss", t.ss),
        ("tz", t.tz),
    ] {
        d.set_item(k, v)?;
    }
    d.set_item("refsys_id", &l1.refsys_id)?;
    d.set_item(
        "rsr_band",
        PyArray1::from_vec(py, cal.iter().map(|c| c.rsr_band as i32).collect()),
    )?;
    let f32s: [(&str, fn(&zeit_core::meta::Cal) -> f32); 8] = [
        ("lmax", |c| c.lmax),
        ("lmin", |c| c.lmin),
        ("qmax", |c| c.qmax),
        ("qmin", |c| c.qmin),
        ("rmul", |c| c.rmul),
        ("radd", |c| c.radd),
        ("k1", |c| c.k1),
        ("k2", |c| c.k2),
    ];
    for (k, f) in f32s {
        d.set_item(k, PyArray1::from_vec(py, cal.iter().map(f).collect()))?;
    }
    d.set_item("wavelength", PyArray1::from_vec(py, l1.dn().wavelength))?;
    d.set_item("fname", &l1.fname)?;
    d.set_item("domain", l1.domains.to_vec())?;
    d.set_item("orig_band", l1.orig_band.to_vec())?;
    d.set_item("atc_nx", atc.xy_sun.nx)?;
    d.set_item("atc_ny", atc.xy_sun.ny)?;
    d.set_item("atc_res", atc.xy_sun.res)?;
    if let Some((qai, toa)) = bq {
        d.set_item("qai", PyArray1::from_vec(py, qai))?;
        if let Some(toa) = toa {
            d.set_item("toa", PyArray1::from_vec(py, toa.concat()))?;
        }
    }
    Ok(d)
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "landsat_l1")?;
    m.add(
        "__doc__",
        "Landsat Level 1 for FORCE's atmospheric correction (metadata, initial QAI, TOA; for the comparison with FORCE)",
    )?;
    m.add_function(wrap_pyfunction!(run, &m)?)?;
    Ok(m)
}
