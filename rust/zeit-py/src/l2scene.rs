//! zeit._core.l2scene: a minimal binding of the atmospheric correction of one Sentinel-2 L1C or Landsat Level 1 scene of
//! zeit-core (`zeit_core::l2scene`: `force-l2ps` from the digital numbers to the Level 2 products), for `zeit/_level2.py` and
//! the comparison with FORCE (`benchmarks/vs_originals/force_l2ps_real.py`). The public function comes later.

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use zeit_core::atc::{AZI, ZEN};
use zeit_core::atmo::L2Params;
use zeit_core::gas::{Toa, WvpSource};
use zeit_core::l2::L2Error;
use zeit_core::l2scene::{self, GeoGrid, LandsatScene, SceneL1, SceneOut, SceneParams, SunTable};
use zeit_core::landsat_l1::{self, LandsatL1};
use zeit_core::s2l1c::{self, NB};
use zeit_core::sunview::GeoTable;

fn err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn slice<'a, T: numpy::Element>(a: &'a PyReadonlyArray1<'_, T>, what: &str) -> PyResult<&'a [T]> {
    a.as_slice().map_err(|_| PyValueError::new_err(format!("{what} must be contiguous")))
}

/// What the scene's metadata says: the grid of the scene, the corners the correction needs the geography of, the date and
/// the window to read from a band of a given resolution. `subset` is false: the image is the whole tile.
#[pyfunction]
fn describe<'py>(
    py: Python<'py>,
    product_xml: &Bound<'py, PyBytes>,
    tile_xml: &Bound<'py, PyBytes>,
    granule_name: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let l1 = s2l1c::parse_metadata(product_xml.as_bytes(), tile_xml.as_bytes(), granule_name, false).map_err(err)?;
    let g = l2scene::geo_grid(&l1).map_err(err)?;
    let (t, p) = (&l1.tile, &l1.product);
    let d = PyDict::new(py);
    d.set_item("res", t.res)?;
    d.set_item("ncols", t.ncols)?;
    d.set_item("nrows", t.nrows)?;
    d.set_item("ulx", t.ulx)?;
    d.set_item("uly", t.uly)?;
    d.set_item("left", t.left)?;
    d.set_item("top", t.top)?;
    d.set_item("epsg", t.epsg)?;
    d.set_item("sensor", &p.sensor)?;
    d.set_item("baseline", &p.baseline)?;
    d.set_item("dn_scale", p.dn_scale)?;
    d.set_item("radd", p.radd.to_vec())?;
    let dt = &p.date;
    d.set_item("date", (dt.year, dt.month, dt.day, dt.hh, dt.mm, dt.ss))?;
    d.set_item("refsys_id", &l1.refsys_id)?;
    d.set_item("geo_grid", (g.ulx, g.uly, g.res, g.nx, g.ny))?;
    d.set_item("domains", s2l1c::DOMAINS.to_vec())?;
    d.set_item("wavelength", l1.dn().wavelength)?;
    // the read windows (xoff, yoff, nx, ny) for the three resolutions of Sentinel-2
    let w: Vec<(f64, (i32, i32, i32, i32))> = [10.0, 20.0, 60.0].iter().map(|&r| (r, l1.read_window(r))).collect();
    d.set_item("windows", w)?;
    d.set_item("rsr_band", l1.meta.cal.iter().map(|c| c.rsr_band).collect::<Vec<_>>())?;
    d.set_item("s2", (t.s2.nx, t.s2.ny, t.s2.nodata))?;
    d.set_item("vzen", PyArray1::from_vec(py, t.s2.vzen.clone()))?;
    d.set_item("vazi", PyArray1::from_vec(py, t.s2.vazi.clone()))?;
    Ok(d)
}

/// `bounds_level1` and `convert_level1` on the digital numbers (`13 * ncols * nrows` values, band by band): the initial QAI
/// and the TOA reflectance (`13 * ncols * nrows`), as the correction starts from them.
#[pyfunction]
fn prepare<'py>(
    py: Python<'py>,
    product_xml: &Bound<'py, PyBytes>,
    tile_xml: &Bound<'py, PyBytes>,
    granule_name: &str,
    dn: PyReadonlyArray1<'py, u16>,
    n_jobs: i32,
) -> PyResult<Bound<'py, PyDict>> {
    let l1 = s2l1c::parse_metadata(product_xml.as_bytes(), tile_xml.as_bytes(), granule_name, false).map_err(err)?;
    let nc = l1.tile.ncols as usize * l1.tile.nrows as usize;
    let dn = slice(&dn, "dn")?;
    if dn.len() != NB * nc {
        return Err(PyValueError::new_err(format!("dn has {} values, not 13 x {nc}", dn.len())));
    }
    let bands: Vec<&[u16]> = dn.chunks(nc.max(1)).collect();
    let (qai, toa) = py.detach(|| l1.bounds_and_convert(&bands, false, n_jobs)).map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("qai", PyArray1::from_vec(py, qai))?;
    d.set_item("toa", PyArray1::from_vec(py, toa.concat()))?;
    Ok(d)
}

/// `force-l2ps` for the scene: the digital numbers (`13 * ncols * nrows` values band by band), the flags (the cloud, shadow,
/// snow and water bits per pixel, or empty), the DEM in metres on the grid of the scene (or empty: flat), the longitude and
/// latitude of the `geo_grid` corners (row by row) and, optionally, the sun angles of the coarse cells in degrees.
/// `toa_hook(toa, qai) -> (toa, qai)` is called once between the cloud flags and the correction (FORCE's coregistration and
/// resolution merge) with the TOA (`13 * cells` int16, band by band, -9999 where off) and the QAI (`cells` int16). `params`
/// holds the switches of `L2Params`, `dem_nodata`, `buffer_nodata`, `n_jobs` and, optionally, `cirrus_buffer` (metres: flag
/// the cirrus with that buffer; absent or None: no cirrus detection).
#[pyfunction]
#[pyo3(signature = (product_xml, tile_xml, granule_name, dn, flags, dem, lon, lat, params, sun_zen=None, sun_azi=None, brdf=None, toa_hook=None))]
#[allow(clippy::too_many_arguments)]
fn run<'py>(
    py: Python<'py>,
    product_xml: &Bound<'py, PyBytes>,
    tile_xml: &Bound<'py, PyBytes>,
    granule_name: &str,
    dn: PyReadonlyArray1<'py, u16>,
    flags: PyReadonlyArray1<'py, i16>,
    dem: PyReadonlyArray1<'py, f32>,
    lon: PyReadonlyArray1<'py, f64>,
    lat: PyReadonlyArray1<'py, f64>,
    params: &Bound<'py, PyDict>,
    sun_zen: Option<PyReadonlyArray1<'py, f32>>,
    sun_azi: Option<PyReadonlyArray1<'py, f32>>,
    brdf: Option<PyReadonlyArray1<'py, f32>>,
    toa_hook: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let l1 = s2l1c::parse_metadata(product_xml.as_bytes(), tile_xml.as_bytes(), granule_name, false).map_err(err)?;
    let nc = l1.tile.ncols as usize * l1.tile.nrows as usize;
    let (dn, flags, dem) = (slice(&dn, "dn")?, slice(&flags, "flags")?, slice(&dem, "dem")?);
    let bands = bands_of(dn, NB, nc)?;
    let table = geo_table(l2scene::geo_grid(&l1).map_err(err)?, &lon, &lat)?;
    let sun = sun_table(&sun_zen, &sun_azi)?;
    let brdf_t = brdf_table(&brdf, NB)?;
    let sp = scene_params(params)?;
    correct(py, (&l1).into(), &bands, nc, flags, dem, &table, sun.as_ref(), brdf_t.as_deref(), &sp, toa_hook)
}

/// The geography of the `geo_grid` corners, row by row.
fn geo_table(g: GeoGrid, lon: &PyReadonlyArray1<f64>, lat: &PyReadonlyArray1<f64>) -> PyResult<GeoTable> {
    let (lon, lat) = (slice(lon, "lon")?, slice(lat, "lat")?);
    if lon.len() != g.nx * g.ny || lat.len() != g.nx * g.ny {
        return Err(PyValueError::new_err(format!("the geography needs {} x {} corners", g.nx, g.ny)));
    }
    Ok(GeoTable { ulx: g.ulx, uly: g.uly, res: g.res, nx: g.nx, ny: g.ny, lon: lon.to_vec(), lat: lat.to_vec() })
}

/// A switch of `params`, false if it is not there.
fn switch(params: &Bound<'_, PyDict>, k: &str) -> PyResult<bool> {
    Ok(params.get_item(k)?.map(|v| v.extract::<bool>()).transpose()?.unwrap_or(false))
}

fn scene_params(params: &Bound<'_, PyDict>) -> PyResult<SceneParams> {
    let b = |k: &str| switch(params, k);
    Ok(SceneParams {
        l2: L2Params {
            domulti: b("domulti")?,
            doenv: b("doenv")?,
            doatmo: b("doatmo")?,
            dotopo: b("dotopo")?,
            dobrdf: b("dobrdf")?,
            erase_cloud: b("erase_cloud")?,
            doaod: b("doaod")?,
            odst: b("odst")?,
            ovzn: b("ovzn")?,
            ohot: b("ohot")?,
            oaod: b("oaod")?,
            owvp: b("owvp")?,
            wrap_short: false,
        },
        dem_nodata: params.get_item("dem_nodata")?.map(|v| v.extract()).transpose()?.unwrap_or(-32767),
        buffer_nodata: b("buffer_nodata")?,
        cirrus: params.get_item("cirrus_buffer")?.map(|v| v.extract::<Option<f64>>()).transpose()?.flatten(),
        n_jobs: params.get_item("n_jobs")?.map(|v| v.extract()).transpose()?.unwrap_or(1),
    })
}

/// `wvp` (cm, 0 by default), `wvp_dir` (a directory of LUT files or None) and `wvp_strict` of `params`.
fn wvp_source(params: &Bound<'_, PyDict>) -> PyResult<WvpSource> {
    Ok(WvpSource {
        dir: params.get_item("wvp_dir")?.map(|v| v.extract::<Option<String>>()).transpose()?.flatten(),
        wvp: params.get_item("wvp")?.map(|v| v.extract()).transpose()?.unwrap_or(0.0),
        strict: switch(params, "wvp_strict")?,
    })
}

fn sun_table(zen: &Option<PyReadonlyArray1<f32>>, azi: &Option<PyReadonlyArray1<f32>>) -> PyResult<Option<SunTable>> {
    match (zen, azi) {
        (Some(z), Some(a)) => Ok(Some(SunTable { zen: slice(z, "sun_zen")?.to_vec(), azi: slice(a, "sun_azi")?.to_vec() })),
        (None, None) => Ok(None),
        _ => Err(PyValueError::new_err("sun_zen and sun_azi go together")),
    }
}

/// FORCE's BRDF factors, `nb * cells` values band by band.
fn brdf_table(brdf: &Option<PyReadonlyArray1<f32>>, nb: usize) -> PyResult<Option<Vec<Vec<f32>>>> {
    let Some(t) = brdf else { return Ok(None) };
    let t = slice(t, "brdf")?;
    let cells = t.len() / nb;
    if cells == 0 || t.len() != nb * cells {
        return Err(PyValueError::new_err(format!("brdf needs {nb} bands of one value per coarse cell")));
    }
    Ok(Some(t.chunks(cells).map(|c| c.to_vec()).collect()))
}

/// The digital numbers, band by band.
fn bands_of(dn: &[u16], nb: usize, nc: usize) -> PyResult<Vec<&[u16]>> {
    if dn.len() != nb * nc {
        return Err(PyValueError::new_err(format!("dn has {} values, not {nb} x {nc}", dn.len())));
    }
    Ok(dn.chunks(nc.max(1)).collect())
}

/// `level2_scene` on the checked arguments, with the GIL released, and its result as the dict of `run`.
#[allow(clippy::too_many_arguments)]
fn correct<'py>(
    py: Python<'py>,
    scene: SceneL1,
    bands: &[&[u16]],
    nc: usize,
    flags: &[i16],
    dem: &[f32],
    table: &GeoTable,
    sun: Option<&SunTable>,
    brdf: Option<&[Vec<f32>]>,
    sp: &SceneParams,
    toa_hook: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let nb = bands.len();
    let t0 = std::time::Instant::now();
    // the hook: the callable gets the TOA (`nb * cells` int16, band by band) and the QAI (`cells` int16) as numpy arrays and
    // returns both; an exception it raises is kept and raised once the scene returns
    let hook_obj: Option<Py<PyAny>> = toa_hook.filter(|h| !h.is_none()).map(|h| h.unbind());
    let hook_err: std::sync::Mutex<Option<PyErr>> = std::sync::Mutex::new(None);
    let result = py.detach(|| {
        let mut hook = |toa: &mut Toa, q: &mut [i16]| -> Result<(), L2Error> {
            let h = hook_obj.as_ref().unwrap();
            let fail = |e: PyErr| {
                *hook_err.lock().unwrap() = Some(e);
                L2Error::Other("toa_hook raised an exception".into())
            };
            Python::attach(|py| -> PyResult<()> {
                let a = PyArray1::from_vec(py, toa.bands.concat());
                let b = PyArray1::from_vec(py, q.to_vec());
                let r = h.call1(py, (a, b))?;
                let (ra, rb): (PyReadonlyArray1<i16>, PyReadonlyArray1<i16>) = r.extract(py)?;
                let (ra, rb) = (slice(&ra, "toa_hook's toa")?, slice(&rb, "toa_hook's qai")?);
                if ra.len() != nb * nc || rb.len() != nc {
                    return Err(PyValueError::new_err(format!(
                        "toa_hook must return the TOA ({} values) and the QAI ({nc} values), got {} and {}",
                        nb * nc,
                        ra.len(),
                        rb.len()
                    )));
                }
                for (band, src) in toa.bands.iter_mut().zip(ra.chunks(nc.max(1))) {
                    band.copy_from_slice(src);
                }
                q.copy_from_slice(rb);
                Ok(())
            })
            .map_err(fail)
        };
        l2scene::level2_scene(
            scene,
            bands,
            if flags.is_empty() { None } else { Some(flags) },
            if dem.is_empty() { None } else { Some(dem) },
            table,
            sun,
            brdf,
            sp,
            if hook_obj.is_some() { Some(&mut hook) } else { None },
        )
    });
    if let Some(e) = hook_err.into_inner().unwrap() {
        return Err(e);
    }
    let out = result.map_err(err)?;
    output(py, out, t0.elapsed().as_secs_f64() * 1e3)
}

/// The dict `run` and `run_landsat` return.
fn output<'py>(py: Python<'py>, out: SceneOut, ms: f64) -> PyResult<Bound<'py, PyDict>> {
    let (l2, atc, top, qai_in) = (out.level2, out.atc, out.top, out.qai_in);

    let d = PyDict::new(py);
    d.set_item("qai", PyArray1::from_vec(py, l2.qai))?;
    d.set_item("boa", PyArray1::from_vec(py, l2.boa.bands.concat()))?;
    d.set_item("boa_domain", l2.boa.domain)?;
    d.set_item("boa_wavelength", l2.boa.wavelength)?;
    for (k, v) in [("dst", l2.dst), ("vzn", l2.vzn), ("hot", l2.hot), ("aod", l2.aod), ("wvp", l2.wvp)] {
        if let Some(v) = v {
            d.set_item(k, PyArray1::from_vec(py, v))?;
        }
    }
    // the scene's values (what FORCE's log gives) and the coarse geometry
    d.set_item("aodmap", atc.aodmap)?;
    d.set_item("n_targets", l2.n_targets.to_vec())?;
    d.set_item("qai_in", PyArray1::from_vec(py, qai_in))?;
    d.set_item("top_dem", PyArray1::from_vec(py, top.dem))?;
    d.set_item("top_slope", PyArray1::from_vec(py, top.slope))?;
    d.set_item("top_aspect", PyArray1::from_vec(py, top.aspect))?;
    d.set_item("top_ill", PyArray1::from_vec(py, top.ill))?;
    d.set_item("top_sky", PyArray1::from_vec(py, top.sky))?;
    d.set_item("dem_stats", (atc.dem.avg, atc.dem.min, atc.dem.max, atc.dem.step))?;
    d.set_item("view_zen", PyArray1::from_vec(py, atc.xy_view.bands[ZEN].clone()))?;
    d.set_item("view_azi", PyArray1::from_vec(py, atc.xy_view.bands[AZI].clone()))?;
    d.set_item("xy_aod", PyArray1::from_vec(py, atc.xy_aod.bands.concat()))?;
    d.set_item("xy_brdf", PyArray1::from_vec(py, atc.xy_brdf.bands.concat()))?;
    d.set_item("xy_interp", PyArray1::from_vec(py, atc.xy_interp.bands[0].clone()))?;
    d.set_item("xy_dem", PyArray1::from_vec(py, atc.xy_dem.bands[0].clone()))?;
    d.set_item("coarse_shape", (atc.xy_sun.ny, atc.xy_sun.nx))?;
    d.set_item("aod_scene", atc.aod.clone())?;
    d.set_item("sun_zen", PyArray1::from_vec(py, atc.xy_sun.bands[ZEN].iter().map(|&r| (r as f64).to_degrees() as f32).collect()))?;
    d.set_item("sun_azi", PyArray1::from_vec(py, atc.xy_sun.bands[AZI].iter().map(|&r| (r as f64).to_degrees() as f32).collect()))?;
    d.set_item("ms", ms)?;
    Ok(d)
}

/// The metadata of a Landsat scene (the bytes of its `MTL.txt`, the directory the file names are put after and the tier
/// accepted): the grid of the scene, the corners the correction needs the geography of, the date and the bands.
#[pyfunction]
fn describe_landsat<'py>(py: Python<'py>, mtl: &Bound<'py, PyBytes>, d_level1: &str, max_tier: i32) -> PyResult<Bound<'py, PyDict>> {
    let l1 = landsat_l1::parse_metadata(mtl.as_bytes(), d_level1, max_tier).map_err(err)?;
    let g = l2scene::geo_grid_landsat(&l1).map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("res", l1.res)?;
    d.set_item("ncols", l1.ncols)?;
    d.set_item("nrows", l1.nrows)?;
    d.set_item("ulx", l1.ulx)?;
    d.set_item("uly", l1.uly)?;
    d.set_item("sensor", &l1.sensor)?;
    d.set_item("lid", l1.lid)?;
    d.set_item("tier", l1.tier)?;
    d.set_item("dtype", l1.dtype)?;
    d.set_item("sat", l1.sat)?;
    d.set_item("nb", l1.nb)?;
    d.set_item("b_temp", l1.b_temp)?;
    d.set_item("b_cirrus", l1.b_cirrus)?;
    let dt = &l1.date;
    d.set_item("date", (dt.year, dt.month, dt.day, dt.hh, dt.mm, dt.ss))?;
    d.set_item("refsys_id", &l1.refsys_id)?;
    d.set_item("geo_grid", (g.ulx, g.uly, g.res, g.nx, g.ny))?;
    d.set_item("domains", l1.domains.to_vec())?;
    d.set_item("wavelength", l1.dn().wavelength)?;
    d.set_item("rsr_band", l1.meta.cal.iter().map(|c| c.rsr_band).collect::<Vec<_>>())?;
    d.set_item("fname", &l1.fname)?;
    d.set_item("orig_band", l1.orig_band.to_vec())?;
    Ok(d)
}

/// The Python callable `(x, y) -> (lon, lat)` of a Landsat scene, called without the GIL held: the first exception is
/// kept in `failed` and the answer is NaN from then on.
fn call_to_geo(f: &Py<PyAny>, failed: &std::sync::Mutex<Option<PyErr>>, x: f64, y: f64) -> (f64, f64) {
    let mut failed = failed.lock().unwrap();
    if failed.is_none() {
        match Python::attach(|py| f.call1(py, (x, y))?.extract::<(f64, f64)>(py)) {
            Ok(p) => return p,
            Err(e) => *failed = Some(e),
        }
    }
    (f64::NAN, f64::NAN)
}

/// The QAI and the TOA of a Landsat scene (`nb * ncols * nrows` digital numbers, band by band) as the correction has them
/// before the topography and the clouds: `bounds_level1`, `sun_target_view` and `convert_level1`. `lon` and `lat` are those
/// of the `geo_grid` corners, `to_geo(x, y) -> (lon, lat)` answers the other map points; `params` gives `buffer_nodata`,
/// `impulse` and `n_jobs`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn prepare_landsat<'py>(
    py: Python<'py>,
    mtl: &Bound<'py, PyBytes>,
    d_level1: &str,
    max_tier: i32,
    dn: PyReadonlyArray1<'py, u16>,
    lon: PyReadonlyArray1<'py, f64>,
    lat: PyReadonlyArray1<'py, f64>,
    to_geo: Py<PyAny>,
    params: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let l1: LandsatL1 = landsat_l1::parse_metadata(mtl.as_bytes(), d_level1, max_tier).map_err(err)?;
    let nc = l1.ncols as usize * l1.nrows as usize;
    let bands = bands_of(slice(&dn, "dn")?, l1.nb, nc)?;
    let table = geo_table(l2scene::geo_grid_landsat(&l1).map_err(err)?, &lon, &lat)?;
    let sp = scene_params(params)?;
    let impulse = switch(params, "impulse")?;
    let wvp = WvpSource { dir: None, wvp: 0.0, strict: false };
    let failed = std::sync::Mutex::new(None);
    let result = py.detach(|| {
        let f = |x: f64, y: f64| call_to_geo(&to_geo, &failed, x, y);
        let scene = LandsatScene { l1: &l1, impulse, wvp: &wvp, to_geo: &f };
        l2scene::landsat_toa(scene, &bands, &table, None, sp.buffer_nodata, sp.n_jobs)
    });
    if let Some(e) = failed.into_inner().unwrap() {
        return Err(e);
    }
    let (qai, toa) = result.map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("qai", PyArray1::from_vec(py, qai))?;
    d.set_item("toa", PyArray1::from_vec(py, toa.bands.concat()))?;
    Ok(d)
}

/// `run` for a Landsat scene: the metadata as in `describe_landsat`, `to_geo` as in `prepare_landsat`; `params` also holds
/// `impulse`, `wvp`, `wvp_dir` and `wvp_strict`. The other arguments, the hook and the result are those of `run`, with the
/// `nb` bands of the sensor.
#[pyfunction]
#[pyo3(signature = (mtl, d_level1, max_tier, dn, flags, dem, lon, lat, to_geo, params, sun_zen=None, sun_azi=None, brdf=None, toa_hook=None))]
#[allow(clippy::too_many_arguments)]
fn run_landsat<'py>(
    py: Python<'py>,
    mtl: &Bound<'py, PyBytes>,
    d_level1: &str,
    max_tier: i32,
    dn: PyReadonlyArray1<'py, u16>,
    flags: PyReadonlyArray1<'py, i16>,
    dem: PyReadonlyArray1<'py, f32>,
    lon: PyReadonlyArray1<'py, f64>,
    lat: PyReadonlyArray1<'py, f64>,
    to_geo: Py<PyAny>,
    params: &Bound<'py, PyDict>,
    sun_zen: Option<PyReadonlyArray1<'py, f32>>,
    sun_azi: Option<PyReadonlyArray1<'py, f32>>,
    brdf: Option<PyReadonlyArray1<'py, f32>>,
    toa_hook: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let l1 = landsat_l1::parse_metadata(mtl.as_bytes(), d_level1, max_tier).map_err(err)?;
    let nc = l1.ncols as usize * l1.nrows as usize;
    let (dn, flags, dem) = (slice(&dn, "dn")?, slice(&flags, "flags")?, slice(&dem, "dem")?);
    let bands = bands_of(dn, l1.nb, nc)?;
    let table = geo_table(l2scene::geo_grid_landsat(&l1).map_err(err)?, &lon, &lat)?;
    let sun = sun_table(&sun_zen, &sun_azi)?;
    let brdf_t = brdf_table(&brdf, l1.nb)?;
    let sp = scene_params(params)?;
    let impulse = switch(params, "impulse")?;
    let wvp = wvp_source(params)?;
    let failed = std::sync::Mutex::new(None);
    let f = |x: f64, y: f64| call_to_geo(&to_geo, &failed, x, y);
    let scene = LandsatScene { l1: &l1, impulse, wvp: &wvp, to_geo: &f };
    let result = correct(py, scene.into(), &bands, nc, flags, dem, &table, sun.as_ref(), brdf_t.as_deref(), &sp, toa_hook);
    // the exception of `to_geo` comes before what it made the scene fail with
    if let Some(e) = failed.lock().unwrap().take() {
        return Err(e);
    }
    result
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "l2scene")?;
    m.add("__doc__", "The atmospheric correction of one Sentinel-2 L1C or Landsat scene (FORCE's force-l2ps), from the digital numbers")?;
    m.add_function(wrap_pyfunction!(describe, &m)?)?;
    m.add_function(wrap_pyfunction!(prepare, &m)?)?;
    m.add_function(wrap_pyfunction!(run, &m)?)?;
    m.add_function(wrap_pyfunction!(describe_landsat, &m)?)?;
    m.add_function(wrap_pyfunction!(prepare_landsat, &m)?)?;
    m.add_function(wrap_pyfunction!(run_landsat, &m)?)?;
    Ok(m)
}
