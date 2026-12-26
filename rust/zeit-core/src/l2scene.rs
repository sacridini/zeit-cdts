//! The atmospheric correction of one Sentinel-2 Level 1C or Landsat Level 1 scene ([`SceneL1`]), from the digital numbers to
//! the Level 2 products: what FORCE 3.11.00's `force-l2ps` (`src/main/lower-level/force-l2ps.c`, Copyright (C) 2013-2022
//! David Frantz, GPL-3.0-or-later, https://github.com/davidfrantz/force) does for one image, in its order, on the pieces of
//! the core:
//!
//! 1. `allocate_atc` ([`Atc::allocate`]) from the metadata of [`crate::s2l1c`] or [`crate::landsat_l1`];
//! 2. `bounds_level1` ([`s2l1c::bounds_level1`], [`landsat_l1::bounds_level1`]): the initial QAI (no-data, saturation; for
//!    the 8 bit Landsat also the impulse noise);
//! 3. `sun_target_view` ([`sunview::sun_target_view_with`]): the sun and view angles of the coarse grid, the low sun
//!    flag and, for Sentinel-2, the cells without view angles (Landsat's view geometry is approximated from the swath);
//! 4. `convert_level1` ([`s2l1c::convert_level1`], [`landsat_l1::convert_level1`]): the TOA reflectance and, for Landsat,
//!    the brightness temperature (after the QAI: the off pixels are no-data; the Landsat one also sets off the pixels with a
//!    reflectance of zero or less and divides by the cosine of the sun zenith of step 3);
//! 5. `compile_topography` ([`topo::compile_topography`]): slope, aspect, illumination and the binned DEM;
//! 6. the cloud, shadow, snow and water flags (`detect_clouds` is not part of the core: they are an argument and are
//!    or-ed into the QAI), and the cirrus flag from the cirrus band ([`cirrus::detect_cirrus`], [`SceneParams::cirrus`]);
//! 7. `radiometric_correction` ([`l2::radiometric_correction`]) with the BRDF factor of [`brdf_fn`].
//!
//! What differs between the sensors: the bands (13 for Sentinel-2; 7 for TM and ETM+, 9 for OLI/TIRS, the cirrus and the
//! thermal band among them), the view geometry, the water vapour (estimated from the scene for Sentinel-2, read from
//! [`WvpSource`] for Landsat) and the gas correction of the BOA (Sentinel-2 only).
//!
//! What the core does not do, and the caller gives:
//!
//! * **The reading of the rasters.** The bands as `u16` on the grid of the scene, and the DEM on that grid, in metres, with
//!   the `DEM_NODATA` value where it has none (FORCE warps the DEM file to the grid of the scene with GDAL, bilinear by
//!   default; see [`crate::topo`]). For Sentinel-2 the grid is that of the finest band (the 20 and 60 m bands replicated by
//!   nearest neighbour, as `read_level1` does through GDAL), for Landsat that of the 30 m bands.
//! * **The projection.** The core has neither PROJ nor GDAL. The map points the correction converts to longitude and
//!   latitude are the upper left corners of the cells of the coarse grid of `Atc` (5000 m): [`geo_grid`] (or
//!   [`geo_grid_landsat`]) says which, the caller transforms them and gives the result as a [`GeoTable`]. Landsat's view
//!   geometry also asks for the middle of the top and of the bottom of the swath, which are pixel positions and not corners
//!   of that grid: [`LandsatScene::to_geo`] answers those.
//! * **The cloud detection.** The cloud, shadow, snow and water bits of the QAI ([`FLAG_MASK`]) are given per pixel (the
//!   cirrus is the exception, [`SceneParams::cirrus`]).
//! * **The output grid.** The products are on the grid of the scene; FORCE's reprojection to a datacube is not done.
//!
//! **The BRDF.** `brdf_factor` of FORCE's `brdf-ll.c` is not ported (and not read: its license is not verified). FORCE calls it
//! for every coarse cell whatever `DO_BRDF` says (the factor enters the AOD retrieval over water; `DO_BRDF` only decides whether
//! the surface reflectance is multiplied by it), and so does this. The factor of a coarse cell and band is Zeit's NBAR c-factor, written from Roy et al. (2016, 2017)
//! ([`crate::brdf`]): the ratio of the model at nadir with the standard sun zenith ([`radtran::standard_sunzenith`], the
//! sun zenith at the usual overpass time of the latitude of the cell) to the model at the sun and view angles of the cell.
//! The three red edge bands take the interpolation of Roy et al. (2017), the broad and narrow NIR the NIR parameters, and
//! the ultra blue, water vapour and cirrus bands no correction (factor 1; for the ultra blue that is what `force-l2ps`
//! outputs in every cell of the two scenes compared, taken from its results and not from its code). It is not FORCE's
//! code, so any difference between the two models shows in the result (with `dobrdf` in the surface reflectance, and
//! always in the AOD).
//!
//! **The sun.** [`SunTable`] replaces the sun position of the coarse cells by given angles: the comparison with FORCE,
//! whose `sun-cl.c` is not ported (Zeit's sun is [`crate::solpos`], written in a clean room), uses it to separate the
//! effect of the sun from the others.

use crate::atc::{Atc, Dn, AZI, ZEN};
use crate::atmo::{BrdfFn, L2Params};
use crate::brdf;
use crate::cirrus;
use crate::gas::{SceneGrid, Toa, WvpSource};
use crate::l2::{radiometric_correction, tick, L2Error, L2Options, Level2};
use crate::landsat_l1::{self, LandsatL1};
use crate::meta::Meta;
use crate::qai;
use crate::radtran::{self, Date};
use crate::s2l1c::{self, L1c, NB};
use crate::sunview::{self, GeoTable, Mission, SceneGeo};
use crate::topo;

/// The bits of the QAI that the cloud detection sets and the correction reads from it: the cloud state (2 bits), the
/// shadow, the snow and the water flag.
pub const FLAG_MASK: i16 = 0b11_1110;

/// The map points whose geographic coordinates the correction asks for, as a grid of corners: the corner of the column
/// `j`, row `i` is `(ulx + j * res, uly - i * res)`, for `j < nx`, `i < ny`. The grid is square (the larger side of the
/// coarse grid on both): `atmo_angledep` indexes the coarse cells with the numbers of columns and rows swapped, as FORCE
/// does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeoGrid {
    pub ulx: f64,
    pub uly: f64,
    pub res: f64,
    pub nx: usize,
    pub ny: usize,
}

/// What depends on the sensor at the input of [`level2_scene`].
#[derive(Clone, Copy)]
pub enum SceneL1<'a> {
    Sentinel2(&'a L1c),
    Landsat(LandsatScene<'a>),
}

/// A Landsat scene and what only Landsat needs.
#[derive(Clone, Copy)]
pub struct LandsatScene<'a> {
    pub l1: &'a LandsatL1,
    /// `IMPULSE_NOISE`: detect the impulse noise of the 8 bit data.
    pub impulse: bool,
    /// Where the water vapour comes from (`DIR_WVPLUT`, `WATER_VAPOR`, `STRICT_WATER_VAPOR`).
    pub wvp: &'a WvpSource,
    /// The map point `(x, y)` to `(lon, lat)` in degrees, for the points that are not corners of the coarse grid.
    pub to_geo: &'a (dyn Fn(f64, f64) -> (f64, f64) + Sync),
}

impl<'a> From<&'a L1c> for SceneL1<'a> {
    fn from(l1: &'a L1c) -> Self {
        SceneL1::Sentinel2(l1)
    }
}

impl<'a> From<LandsatScene<'a>> for SceneL1<'a> {
    fn from(l: LandsatScene<'a>) -> Self {
        SceneL1::Landsat(l)
    }
}

impl<'a> SceneL1<'a> {
    /// Columns and rows of the scene.
    fn size(self) -> (usize, usize) {
        match self {
            SceneL1::Sentinel2(l) => (l.tile.ncols as usize, l.tile.nrows as usize),
            SceneL1::Landsat(l) => (l.l1.ncols as usize, l.l1.nrows as usize),
        }
    }

    /// The resolution and the upper left corner.
    fn geotransform(self) -> (f64, f64, f64) {
        match self {
            SceneL1::Sentinel2(l) => (l.tile.res, l.tile.ulx, l.tile.uly),
            SceneL1::Landsat(l) => (l.l1.res, l.l1.ulx, l.l1.uly),
        }
    }

    fn date(self) -> Date {
        match self {
            SceneL1::Sentinel2(l) => l.product.date,
            SceneL1::Landsat(l) => l.l1.date,
        }
    }

    fn nb(self) -> usize {
        match self {
            SceneL1::Sentinel2(_) => NB,
            SceneL1::Landsat(l) => l.l1.nb,
        }
    }

    fn dn(self) -> Dn {
        match self {
            SceneL1::Sentinel2(l) => l.dn(),
            SceneL1::Landsat(l) => l.l1.dn(),
        }
    }

    fn meta(self) -> &'a Meta {
        match self {
            SceneL1::Sentinel2(l) => &l.meta,
            SceneL1::Landsat(l) => &l.l1.meta,
        }
    }

    fn mission(self) -> Mission {
        match self {
            SceneL1::Sentinel2(_) => Mission::Sentinel2,
            SceneL1::Landsat(_) => Mission::Landsat,
        }
    }

    /// The geography of a map point: the table and, for Landsat, [`LandsatScene::to_geo`] where the table has none.
    fn lonlat(self, table: &GeoTable, x: f64, y: f64) -> (f64, f64) {
        let p = table.lookup(x, y);
        match self {
            SceneL1::Landsat(l) if p.0.is_nan() || p.1.is_nan() => (l.to_geo)(x, y),
            _ => p,
        }
    }

    fn check_dn(self, dn: &[&[u16]]) -> Result<(), L2Error> {
        let ((nx, ny), nb) = (self.size(), self.nb());
        if dn.len() != nb || dn.iter().any(|b| b.len() != nx * ny) {
            return Err(L2Error::Other(format!("expected {nb} bands of {nx} x {ny} values")));
        }
        Ok(())
    }
}

/// The corners [`level2_scene`] needs the longitude and latitude of, for this scene.
pub fn geo_grid(l1: &L1c) -> Result<GeoGrid, L2Error> {
    coarse_corners(&l1.dn(), &l1.meta, l1.tile.ulx, l1.tile.uly)
}

/// [`geo_grid`] of a Landsat scene.
pub fn geo_grid_landsat(l1: &LandsatL1) -> Result<GeoGrid, L2Error> {
    coarse_corners(&l1.dn(), &l1.meta, l1.ulx, l1.uly)
}

/// The square of the larger side of the coarse grid of an image `dn` with the upper left corner `(ulx, uly)`.
fn coarse_corners(dn: &Dn, meta: &Meta, ulx: f64, uly: f64) -> Result<GeoGrid, L2Error> {
    let atc = Atc::allocate(dn, meta)?;
    let n = atc.xy_sun.nx.max(atc.xy_sun.ny);
    Ok(GeoGrid { ulx, uly, res: atc.xy_sun.res, nx: n, ny: n })
}

/// The sun zenith and azimuth (degrees, as `sunpos` returns them) of every cell of the coarse grid, row by row, to use in
/// place of the sun position of the core.
#[derive(Clone, Debug)]
pub struct SunTable {
    pub zen: Vec<f32>,
    pub azi: Vec<f32>,
}

/// What [`level2_scene`] needs besides the data: the parameters of the correction (`par_ll_t`), the no-data value of the
/// DEM, the buffer of the no-data pixels (`BUFFER_NODATA`), the cirrus detection and the threads.
#[derive(Clone, Copy, Debug)]
pub struct SceneParams {
    pub l2: L2Params,
    pub dem_nodata: i32,
    pub buffer_nodata: bool,
    /// Flag the cirrus from the cirrus band ([`cirrus::detect_cirrus`]) with this buffer in metres (FORCE's
    /// `CIRRUS_BUFFER`), after `flags` and before the hook. `None`: no detection. Nothing happens for TM and ETM+.
    pub cirrus: Option<f64>,
    pub n_jobs: i32,
}

impl SceneParams {
    /// The defaults of FORCE's parameter file: atmospheric, topographic and BRDF correction, adjacency effect, multiple
    /// scattering and AOD estimation on, the clouds not erased, every optional product on (DST, VZN, HOT, AOD, WVP),
    /// `DEM_NODATA = -32767`. The cirrus detection is off (`cirrus = None`), as the cloud flags are the caller's: who
    /// wants it sets it.
    pub fn force_defaults() -> Self {
        SceneParams {
            l2: L2Params {
                domulti: true,
                doenv: true,
                doatmo: true,
                dotopo: true,
                dobrdf: true,
                erase_cloud: false,
                doaod: true,
                odst: true,
                ovzn: true,
                ohot: true,
                oaod: true,
                owvp: true,
                wrap_short: false,
            },
            dem_nodata: -32767,
            buffer_nodata: false,
            cirrus: None,
            n_jobs: 1,
        }
    }
}

/// The result: the Level 2 products, the atmosphere (the coarse grids), the topography (binned DEM, slope, aspect, illumination
/// and sky view; `c` is the C-factor of the radiometric correction) and the QAI the radiometric correction started from (the
/// initial QAI with the sun, topography and cloud flags).
#[derive(Clone, Debug)]
pub struct SceneOut {
    pub level2: Level2,
    pub atc: Atc,
    pub top: topo::Top,
    pub qai_in: Vec<i16>,
}

/// The parameters of the BRDF model of a band of the sensor (by its domain), or `None` where there is no correction.
fn band_model(domain: &str) -> Option<brdf::RossLi> {
    brdf::role(match domain {
        "BLUE" => "blue",
        "GREEN" => "green",
        "RED" => "red",
        "REDEDGE1" => "rededge1",
        "REDEDGE2" => "rededge2",
        "REDEDGE3" => "rededge3",
        "BROADNIR" => "nir",
        "NIR" => "nir08",
        "SWIR1" => "swir1",
        "SWIR2" => "swir2",
        _ => return None, // ULTRABLUE, VAPOR, CIRRUS, TEMP
    })
}

/// The BRDF factor of the coarse cell `g` for every band: the NBAR c-factor with the standard sun zenith of the latitude
/// of the cell (see the module notes). `out` starts as 1 and keeps it for the bands without a model and for a cell
/// whose angles the model does not cover.
pub fn brdf_fn<'a>(domains: &'a [String], geo: &'a SceneGeo<'a>, date: &'a Date) -> impl Fn(&Atc, usize, &mut [f32]) + Sync + 'a {
    move |atc: &Atc, g: usize, out: &mut [f32]| {
        let (nx, res) = (atc.xy_sun.nx, atc.xy_sun.res);
        let (lon, lat) = geo.lonlat((g % nx) as i32, (g / nx) as i32, res);
        let norm = radtran::standard_sunzenith(date, lat, lon);
        let deg = |v: f32| (v as f64).to_degrees();
        let (sza, saa) = (deg(atc.xy_sun.bands[ZEN][g]), deg(atc.xy_sun.bands[AZI][g]));
        let (vza, vaa) = (deg(atc.xy_view.bands[ZEN][g]), deg(atc.xy_view.bands[AZI][g]));
        for (b, o) in out.iter_mut().enumerate() {
            if let Some(model) = domains.get(b).and_then(|d| band_model(d)) {
                let c = brdf::cfactor(model, sza, saa, vza, vaa, norm);
                if c.is_finite() {
                    *o = c as f32;
                }
            }
        }
    }
}

/// A step on the TOA reflectance between the cloud detection and the radiometric correction, where `force-l2ps` coregisters
/// and merges the resolutions: it gets the TOA (every band of the sensor, `-9999` where the pixel is off) and the QAI as they are at that
/// point (initial QAI, sun, topography and cloud flags) and may change both.
pub type ToaHook<'a> = &'a mut dyn FnMut(&mut Toa, &mut [i16]) -> Result<(), L2Error>;

/// The start of the correction: the coarse grid with the sun and view angles, the QAI and the TOA.
struct Start {
    atc: Atc,
    qai: Vec<i16>,
    toa: Toa,
}

/// `allocate_atc`, `bounds_level1`, `sun_target_view` and `convert_level1` (`dn` already checked).
fn start(
    l1: SceneL1,
    dn: &[&[u16]],
    scene_geo: &SceneGeo,
    sun: Option<&SunTable>,
    buffer_nodata: bool,
    n_jobs: i32,
    t: &mut std::time::Instant,
) -> Result<Start, L2Error> {
    let (nx, ny) = l1.size();
    let (res, _, _) = l1.geotransform();
    let (meta, mission) = (l1.meta(), l1.mission());
    let grid = SceneGrid { nx, ny, res };
    let dnb: Dn = l1.dn();
    let mut atc = Atc::allocate(&dnb, meta)?;

    // initialize the QAI: no-data and saturation
    let mut qai_v = match l1 {
        SceneL1::Sentinel2(_) => s2l1c::bounds_level1(dn, nx, ny, buffer_nodata).map_err(|e| L2Error::Other(e.to_string()))?,
        SceneL1::Landsat(l) => {
            landsat_l1::bounds_level1(l.l1, dn, buffer_nodata, l.impulse).map_err(|e| L2Error::Other(e.to_string()))?
        }
    };
    tick(t, "allocate, bounds");

    // sun-target-view geometry
    match sun {
        None => sunview::sun_target_view(&mut atc, meta, mission, scene_geo, &grid, &mut qai_v)?,
        Some(s) => {
            if s.zen.len() != atc.xy_sun.ncell() || s.azi.len() != atc.xy_sun.ncell() {
                return Err(L2Error::Other(format!("the sun table needs {} cells", atc.xy_sun.ncell())));
            }
            let f = |g: usize, _: f32, _: f32, _: &Date| (s.zen[g], s.azi[g]);
            sunview::sun_target_view_with(&mut atc, meta, mission, scene_geo, &grid, &mut qai_v, &f)?;
        }
    }
    if mission == Mission::Landsat && !atc.view.geo_angle_nadir.is_finite() {
        return Err(L2Error::Other(
            "no longitude and latitude for the middle of the top or bottom of the swath: the nadir line has no angle".into(),
        ));
    }
    tick(t, "sun_target_view");

    // TOA reflectance (and, for Landsat, brightness temperature)
    let bands = match l1 {
        SceneL1::Sentinel2(l) => {
            let radd: Vec<f32> = l.meta.cal.iter().map(|c| c.radd).collect();
            s2l1c::convert_level1(dn, &qai_v, &radd, l.product.dn_scale, n_jobs).map_err(|e| L2Error::Other(e.to_string()))?
        }
        SceneL1::Landsat(l) => {
            landsat_l1::convert_level1(l.l1, dn, &mut qai_v, &atc, n_jobs).map_err(|e| L2Error::Other(e.to_string()))?
        }
    };
    let toa = Toa { grid, bands, domain: dnb.domain };
    tick(t, "convert_level1");
    Ok(Start { atc, qai: qai_v, toa })
}

/// The QAI and the TOA of a Landsat scene as the correction has them before the topography and the clouds: what the cloud
/// detection reads. The arguments are those of [`level2_scene`].
pub fn landsat_toa(
    l1: LandsatScene,
    dn: &[&[u16]],
    geo: &GeoTable,
    sun: Option<&SunTable>,
    buffer_nodata: bool,
    n_jobs: i32,
) -> Result<(Vec<i16>, Toa), L2Error> {
    let l1 = SceneL1::Landsat(l1);
    l1.check_dn(dn)?;
    let (_, ulx, uly) = l1.geotransform();
    let to_geo = |x: f64, y: f64| l1.lonlat(geo, x, y);
    let scene_geo = SceneGeo { ulx, uly, date: l1.date(), to_geo: &to_geo };
    let s = start(l1, dn, &scene_geo, sun, buffer_nodata, n_jobs, &mut std::time::Instant::now())?;
    Ok((s.qai, s.toa))
}

/// `force-l2ps` for one Sentinel-2 L1C or Landsat Level 1 scene, from the digital numbers.
///
/// * `l1`: a `&L1c` (the metadata of [`s2l1c::parse_metadata`] with `subset` false, the image being the whole tile) or a
///   [`LandsatScene`]; its size is that of the bands.
/// * `dn`: the bands of the sensor (13 for Sentinel-2, [`LandsatL1::nb`] for Landsat; columns times rows values each) on the
///   grid of the scene.
/// * `flags`: the cloud, shadow, snow and water bits of the QAI per pixel (only [`FLAG_MASK`] is used), or `None`.
/// * `dem`: the elevation in metres on the grid of the scene (`sp.dem_nodata` where there is none), or `None` for the
///   flat DEM FORCE uses without `FILE_DEM`.
/// * `geo`: the geographic coordinates of the corners [`geo_grid`] (or [`geo_grid_landsat`]) lists.
/// * `sun`: the sun angles of the coarse cells (degrees) to use instead of the core's.
/// * `brdf`: the BRDF factor of every band and coarse cell (`brdf[b][g]`) to use instead of [`brdf_fn`]'s (FORCE's own
///   factors, for the comparison with FORCE).
/// * `toa_hook`: called once, after the flags are in the QAI and before the correction, with the TOA and the QAI; what it
///   writes there is what the correction reads (and `SceneOut::qai_in` has). `None`: nothing happens, as before.
#[allow(clippy::too_many_arguments)]
pub fn level2_scene<'a>(
    l1: impl Into<SceneL1<'a>>,
    dn: &[&[u16]],
    flags: Option<&[i16]>,
    dem: Option<&[f32]>,
    geo: &GeoTable,
    sun: Option<&SunTable>,
    brdf: Option<&[Vec<f32>]>,
    sp: &SceneParams,
    toa_hook: Option<ToaHook>,
) -> Result<SceneOut, L2Error> {
    let l1: SceneL1 = l1.into();
    let (nx, ny) = l1.size();
    let nc = nx * ny;
    let (res, ulx, uly) = l1.geotransform();
    l1.check_dn(dn)?;
    if flags.is_some_and(|f| f.len() != nc) || dem.is_some_and(|d| d.len() != nc) {
        return Err(L2Error::Other("the flags and the DEM must have as many values as a band".into()));
    }
    let mut t = std::time::Instant::now();
    let date = l1.date();
    let to_geo = |x: f64, y: f64| l1.lonlat(geo, x, y);
    let scene_geo = SceneGeo { ulx, uly, date, to_geo: &to_geo };

    let Start { mut atc, qai: mut qai_v, mut toa } = start(l1, dn, &scene_geo, sun, sp.buffer_nodata, sp.n_jobs, &mut t)?;
    let domains = toa.domain.clone();

    let nb = l1.nb();
    if brdf.is_some_and(|t| t.len() != nb || t.iter().any(|b| b.len() != atc.xy_sun.ncell())) {
        return Err(L2Error::Other(format!("the BRDF table needs {nb} bands of {} cells", atc.xy_sun.ncell())));
    }

    // topography
    let mut top = topo::compile_topography(dem, sp.dem_nodata, nx, ny, res, &mut atc, &mut qai_v)?;

    tick(&mut t, "compile_topography");

    // cloud, shadow, snow and water flags
    if let Some(f) = flags {
        for (q, &v) in qai_v.iter_mut().zip(f) {
            if !qai::off(*q) {
                *q |= v & FLAG_MASK;
            }
        }
    }

    // the cirrus, on the pixels the flags leave without cloud
    if let Some(buffer_m) = sp.cirrus {
        cirrus::detect_cirrus(&toa, &top.dem, &atc.dem, buffer_m, &mut qai_v, sp.n_jobs);
        tick(&mut t, "cirrus");
    }

    // the steps between the cloud detection and the radiometric correction that work on the TOA reflectance (FORCE's
    // `coregister` and `resolution_merge`), given by the caller
    if let Some(h) = toa_hook {
        h(&mut toa, &mut qai_v)?;
        tick(&mut t, "toa_hook");
    }

    let qai_in = qai_v.clone();

    // radiometric correction
    let wvp = match l1 {
        SceneL1::Sentinel2(_) => WvpSource { dir: None, wvp: 0.0, strict: false },
        SceneL1::Landsat(l) => l.wvp.clone(),
    };
    let opts = L2Options { aod_dir: None, wvp };
    let own = brdf_fn(&domains, &scene_geo, &date);
    let given = |_: &Atc, g: usize, out: &mut [f32]| {
        if let Some(t) = brdf {
            for (b, o) in out.iter_mut().enumerate() {
                *o = t[b][g];
            }
        }
    };
    // FORCE's `brdf_factor` runs for every coarse cell whatever `DO_BRDF` says: the factor is in the water AOD retrieval too;
    // `dobrdf` only decides whether the surface reflectance is multiplied by it
    let bf: Option<BrdfFn> = if brdf.is_some() { Some(&given) } else { Some(&own) };
    let level2 = radiometric_correction(
        &sp.l2,
        &opts,
        l1.meta(),
        l1.mission(),
        &scene_geo,
        &mut atc,
        &toa,
        &mut qai_v,
        None,
        &mut top,
        bf,
        sp.n_jobs,
    )?;
    tick(&mut t, "radiometric_correction");
    Ok(SceneOut { level2, atc, top, qai_in })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::{Cal, Meta, S2Meta};
    use crate::s2l1c::{ProductMeta, TileMeta};

    /// A 60 x 60 pixel scene of 10 m at 15 S (UTM 23S-like corner), baseline 05.09 offsets.
    fn l1(n: usize) -> L1c {
        let rsr_start = 43; // the last block of 13 response bands of the table (56 bands)
        let mut date = Date::from_year_doy(2023, 209);
        (date.hh, date.mm, date.ss) = (13, 22, 39);
        let product = ProductMeta {
            sensor: "SEN2B".into(),
            rsr_start,
            baseline: Some("05.09".into()),
            dn_scale: 10000.0,
            radd: [-1000.0; NB],
            date,
        };
        let cells = ((n as f64 * 10.0) / 5000.0).ceil() as usize;
        let tile = TileMeta {
            res: 10.0,
            tile_ncols: n as i32,
            tile_nrows: n as i32,
            tile_ulx: 199980.0,
            tile_uly: 8300020.0,
            ncols: n as i32,
            nrows: n as i32,
            ulx: 199980.0,
            uly: 8300020.0,
            left: 0,
            top: 0,
            right: n as i32,
            bottom: n as i32,
            s2: S2Meta { nodata: -9999.0, vzen: vec![5.0; cells * cells], vazi: vec![100.0; cells * cells], nx: cells, ny: cells },
            szen: vec![30.0; cells * cells],
            sazi: vec![40.0; cells * cells],
            epsg: Some(32723),
            tile_id: None,
        };
        let meta = Meta {
            cal: (0..NB).map(|b| Cal { rsr_band: rsr_start + b, radd: -1000.0, ..Cal::default() }).collect(),
            s2: tile.s2.clone(),
        };
        L1c { product, tile, meta, refsys_id: "T23LKC".into() }
    }

    /// The geography of the corner of the scene as an affine map: about 47 W, 16 S.
    fn table(l: &L1c) -> GeoTable {
        let g = geo_grid(l).unwrap();
        let mut t = GeoTable { ulx: g.ulx, uly: g.uly, res: g.res, nx: g.nx, ny: g.ny, lon: vec![], lat: vec![] };
        for i in 0..g.ny {
            for j in 0..g.nx {
                t.lon.push(-47.8 + (j as f64 * g.res) / 107000.0);
                t.lat.push(-15.36 - (i as f64 * g.res) / 111000.0);
            }
        }
        t
    }

    /// Digital numbers of a vegetated surface under a clear atmosphere: a gradient with a bright patch.
    fn dn(n: usize) -> Vec<Vec<u16>> {
        (0..NB)
            .map(|b| {
                (0..n * n)
                    .map(|p| {
                        let (i, j) = (p / n, p % n);
                        let base = 1200 + 130 * b + (i * 3 + j * 2) % 400;
                        (if (20..30).contains(&i) && (20..30).contains(&j) { base + 2500 } else { base }) as u16
                    })
                    .collect()
            })
            .collect()
    }

    fn dem(n: usize) -> Vec<f32> {
        (0..n * n).map(|p| 800.0 + ((p / n) as f32) * 2.0 + ((p % n) as f32).sin() * 3.0).collect()
    }

    fn run(n: usize, brdf: bool, jobs: i32, sun: Option<&SunTable>) -> SceneOut {
        let l = l1(n);
        let d = dn(n);
        let refs: Vec<&[u16]> = d.iter().map(|b| b.as_slice()).collect();
        let e = dem(n);
        let mut sp = SceneParams::force_defaults();
        sp.l2.dobrdf = brdf;
        sp.n_jobs = jobs;
        level2_scene(&l, &refs, None, Some(&e), &table(&l), sun, None, &sp, None).unwrap()
    }

    #[test]
    fn the_geo_grid_is_the_square_of_the_coarse_grid_corners() {
        let l = l1(1200);
        let g = geo_grid(&l).unwrap();
        assert_eq!((g.nx, g.ny, g.res, g.ulx, g.uly), (3, 3, 5000.0, 199980.0, 8300020.0));
    }

    #[test]
    fn a_scene_gives_every_product_and_the_threads_do_not_change_it() {
        let a = run(240, false, 1, None);
        let b = run(240, false, 4, None);
        assert_eq!(a.level2.boa.bands, b.level2.boa.bands);
        assert_eq!(a.level2.qai, b.level2.qai);
        let l2 = &a.level2;
        assert_eq!(l2.boa.bands.len(), 10);
        for p in [&l2.dst, &l2.vzn, &l2.hot, &l2.aod, &l2.wvp] {
            assert_eq!(p.as_ref().unwrap().len(), 240 * 240);
        }
        // a clear scene: reflectance of a few percent to a few tens, view zenith 5 degrees, a finite water vapour
        let red = &l2.boa.bands[2];
        let ok = red.iter().filter(|&&v| (100..8000).contains(&v)).count();
        assert!(ok > red.len() * 9 / 10, "{ok} of {}", red.len());
        assert!(l2.vzn.as_ref().unwrap().iter().all(|&v| (490..=510).contains(&v)));
        // the water vapour of a Sentinel-2 scene is the product (the scene's `atc.wvp` stays 0)
        let wvp = l2.wvp.as_ref().unwrap();
        let valid: Vec<i16> = wvp.iter().copied().filter(|&v| v != crate::l2::NODATA).collect();
        assert!(valid.len() > wvp.len() * 9 / 10 && valid.iter().all(|&v| (0..15000).contains(&v)), "{} valid", valid.len());
    }

    #[test]
    fn the_brdf_factor_changes_the_reflectance_a_little_and_the_sun_table_is_used() {
        let off = run(120, false, 1, None);
        let on = run(120, true, 1, None);
        let (a, b) = (&off.level2.boa.bands[3], &on.level2.boa.bands[3]);
        let diff = a.iter().zip(b).filter(|(x, y)| x != y).count();
        assert!(diff > a.len() / 2, "the BRDF factor leaves {diff} of {} pixels equal", a.len());
        let rel = a.iter().zip(b).map(|(&x, &y)| ((x as f64 - y as f64) / x as f64).abs()).fold(0.0, f64::max);
        assert!(rel < 0.3, "relative change {rel}");
        // the sun table: the sun of the core given back changes nothing, another sun changes the result
        let n = off.atc.xy_sun.ncell();
        let zen: Vec<f32> = off.atc.xy_sun.bands[ZEN].iter().map(|&r| (r as f64).to_degrees() as f32).collect();
        let azi: Vec<f32> = off.atc.xy_sun.bands[AZI].iter().map(|&r| (r as f64).to_degrees() as f32).collect();
        assert_eq!(zen.len(), n);
        let same = run(120, false, 1, Some(&SunTable { zen: zen.clone(), azi: azi.clone() }));
        let close = same.level2.boa.bands[3].iter().zip(a).filter(|(x, y)| (**x as i32 - **y as i32).abs() > 1).count();
        assert_eq!(close, 0);
        let higher = run(120, false, 1, Some(&SunTable { zen: zen.iter().map(|z| z + 10.0).collect(), azi }));
        assert_ne!(higher.level2.boa.bands[3], *a);
    }

    #[test]
    fn the_flags_of_the_cloud_detection_reach_the_qai_but_not_the_off_pixels() {
        let n = 120;
        let l = l1(n);
        let mut d = dn(n);
        d[0][5] = 0; // pixel 5 is off
        let refs: Vec<&[u16]> = d.iter().map(|b| b.as_slice()).collect();
        let e = dem(n);
        let mut flags = vec![0i16; n * n];
        flags[5] = 0b11_1110;
        flags[6] = 1 << 3;
        flags[7] = 1 << 4 | 1 << 10; // snow; the other bits are not read
        let sp = SceneParams::force_defaults();
        let out = level2_scene(&l, &refs, Some(&flags), Some(&e), &table(&l), None, None, &sp, None).unwrap();
        let q = &out.level2.qai;
        assert_eq!(q[5], 1);
        assert!(qai::shadow(q[6]) && !qai::snow(q[6]));
        assert!(qai::snow(q[7]) && !qai::lowsun(q[7]));
        assert!(!qai::shadow(q[8]));
    }

    #[test]
    fn the_cirrus_is_flagged_only_when_asked_and_before_the_hook() {
        let n = 120;
        let l = l1(n);
        let mut d = dn(n);
        for i in 40..50 {
            for j in 0..n {
                d[10][i * n + j] = 1500; // B10: 0.05 of TOA reflectance
            }
        }
        for (p, v) in d[10].iter_mut().enumerate() {
            if !(40..50).contains(&(p / n)) {
                *v = 1020;
            }
        }
        let refs: Vec<&[u16]> = d.iter().map(|b| b.as_slice()).collect();
        let e = dem(n);
        let mut flags = vec![0i16; n * n];
        flags[n * 45] = 2 << 1;
        let mut sp = SceneParams::force_defaults();
        let off = level2_scene(&l, &refs, Some(&flags), Some(&e), &table(&l), None, None, &sp, None).unwrap();
        sp.cirrus = Some(0.0);
        let mut seen = vec![];
        let mut hook = |_: &mut Toa, q: &mut [i16]| -> Result<(), L2Error> {
            seen = q.to_vec();
            Ok(())
        };
        let on = level2_scene(&l, &refs, Some(&flags), Some(&e), &table(&l), None, None, &sp, Some(&mut hook)).unwrap();
        assert_eq!(seen, on.qai_in);
        for (p, (&a, &b)) in off.qai_in.iter().zip(&on.qai_in).enumerate() {
            let cirrus = (40..50).contains(&(p / n)) && p != n * 45;
            assert_eq!(b, if cirrus { a | 3 << 1 } else { a }, "pixel {p}");
        }
        assert_eq!(qai::cloud(on.level2.qai[n * 42]), 3);
    }

    #[test]
    fn the_toa_hook_runs_once_after_the_flags_and_the_topography_and_its_writes_reach_the_correction() {
        let n = 120;
        let l = l1(n);
        let d = dn(n);
        let refs: Vec<&[u16]> = d.iter().map(|b| b.as_slice()).collect();
        let e = dem(n);
        let mut flags = vec![0i16; n * n];
        flags[6] = 1 << 3; // shadow
        let sp = SceneParams::force_defaults();
        let plain = level2_scene(&l, &refs, Some(&flags), Some(&e), &table(&l), None, None, &sp, None).unwrap();
        let red = plain.level2.boa.domain.iter().position(|s| s == "RED").unwrap();

        let mut calls = 0;
        let mut seen: Vec<i16> = vec![];
        let mut hook = |toa: &mut Toa, q: &mut [i16]| -> Result<(), L2Error> {
            calls += 1;
            seen = q.to_vec();
            assert_eq!(toa.bands.len(), NB);
            let r = toa.find_domain("RED").unwrap();
            for v in toa.bands[r].iter_mut() {
                *v = 3000;
            }
            qai::set_off(&mut q[10], true);
            Ok(())
        };
        let hooked = level2_scene(&l, &refs, Some(&flags), Some(&e), &table(&l), None, None, &sp, Some(&mut hook)).unwrap();
        assert_eq!(calls, 1);
        // the QAI the hook saw has the flags and the slope of the topography, and equals the plain run's qai_in
        assert!(qai::shadow(seen[6]));
        assert!(seen.iter().any(|&q| (q >> 13) & 1 != 0), "no slope bit of the topography in the QAI");
        assert_eq!(seen, plain.qai_in);
        // what the hook writes is in qai_in and in the correction
        assert!(qai::off(hooked.qai_in[10]));
        assert_ne!(hooked.level2.boa.bands[red], plain.level2.boa.bands[red]);
        // a hook that does nothing changes nothing
        let mut noop = |_: &mut Toa, _: &mut [i16]| -> Result<(), L2Error> { Ok(()) };
        let same = level2_scene(&l, &refs, Some(&flags), Some(&e), &table(&l), None, None, &sp, Some(&mut noop)).unwrap();
        assert_eq!(same.level2.boa.bands, plain.level2.boa.bands);
        assert_eq!(same.level2.qai, plain.level2.qai);
        // an error of the hook is the error of the scene
        let mut fail = |_: &mut Toa, _: &mut [i16]| -> Result<(), L2Error> { Err(L2Error::Other("hook".into())) };
        assert!(level2_scene(&l, &refs, Some(&flags), Some(&e), &table(&l), None, None, &sp, Some(&mut fail)).is_err());
    }

    #[test]
    fn the_geo_table_answers_for_its_corners_only() {
        let l = l1(1200);
        let t = table(&l);
        let g = geo_grid(&l).unwrap();
        let (lon, lat) = t.lookup(g.ulx + 5000.0, g.uly - 10000.0);
        assert_eq!((lon, lat), (t.lon[2 * 3 + 1], t.lat[2 * 3 + 1]));
        assert!(t.lookup(g.ulx + 5001.0, g.uly).0.is_nan());
        assert!(t.lookup(g.ulx + 15000.0, g.uly).0.is_nan());
    }

    /// A Collection 2 MTL of Landsat 8 (OLI/TIRS) or 5 (TM) with calibrations close to the real ones.
    fn mtl(lid: i32, nx: usize, ny: usize) -> LandsatL1 {
        let oli = lid >= 8;
        let bands: &[&str] = if oli { &["1", "2", "3", "4", "5", "9", "6", "7", "10"] } else { &["1", "2", "3", "4", "5", "7", "6"] };
        let thermal = if oli { "10" } else { "6" };
        let mut s = format!(
            "SPACECRAFT_ID = \"LANDSAT_{lid}\"\nWRS_PATH = 221\nWRS_ROW = 71\nDATE_ACQUIRED = 2023-07-28\n\
             SCENE_CENTER_TIME = \"13:20:40.0Z\"\nGRID_CELL_SIZE_REFLECTIVE = 30.00\nREFLECTIVE_LINES = {ny}\n\
             REFLECTIVE_SAMPLES = {nx}\nCORNER_UL_PROJECTION_X_PRODUCT = 200000.000\n\
             CORNER_UL_PROJECTION_Y_PRODUCT = 8300000.000\nCOLLECTION_CATEGORY = \"T1\"\n"
        );
        for &b in bands {
            let t = b == thermal;
            let (lmax, lmin, qmax) = match (oli, t) {
                (true, true) => (22.0, 0.1, 65535),
                (true, false) => (600.0, -50.0, 65535),
                (false, true) => (15.303, 1.238, 255),
                (false, false) => (190.0, -1.5, 255),
            };
            s += &format!("FILE_NAME_BAND_{b} = \"B{b}.TIF\"\nRADIANCE_MAXIMUM_BAND_{b} = {lmax}\n");
            s += &format!("RADIANCE_MINIMUM_BAND_{b} = {lmin}\nQUANTIZE_CAL_MAX_BAND_{b} = {qmax}\nQUANTIZE_CAL_MIN_BAND_{b} = 1\n");
            if t {
                let (k1, k2) = if oli { (774.89, 1321.08) } else { (607.76, 1260.56) };
                s += &format!("K1_CONSTANT_BAND_{b} = {k1}\nK2_CONSTANT_BAND_{b} = {k2}\n");
            } else {
                let (mul, add) = if oli { (0.00002, -0.1) } else { (0.0027, -0.007) };
                s += &format!("REFLECTANCE_MULT_BAND_{b} = {mul}\nREFLECTANCE_ADD_BAND_{b} = {add}\n");
            }
        }
        landsat_l1::parse_metadata(s.as_bytes(), "/d", 3).unwrap()
    }

    /// The digital numbers of a vegetated surface inside a slanted swath, zeros around it.
    fn landsat_dn(l: &LandsatL1) -> Vec<Vec<u16>> {
        let (nx, ny) = (l.ncols as usize, l.nrows as usize);
        l.domains
            .iter()
            .map(|&d| {
                let rho = match d {
                    "ULTRABLUE" | "BLUE" => 0.10,
                    "GREEN" => 0.09,
                    "RED" => 0.07,
                    "NIR" => 0.32,
                    "SWIR1" => 0.20,
                    "SWIR2" => 0.11,
                    "CIRRUS" => 0.002,
                    _ => 0.0,
                };
                (0..nx * ny)
                    .map(|p| {
                        let (i, j) = (p / nx, p % nx);
                        let left = 10 + (ny - i) / 5;
                        if i < 8 || i >= ny - 8 || j < left || j >= left + nx - 70 {
                            return 0;
                        }
                        let rho = rho * (1.0 + ((i * 3 + j * 2) % 40) as f64 / 200.0);
                        let v = match (l.dtype, d) {
                            (16, "TEMP") => 28000.0,
                            (_, "TEMP") => 140.0,
                            (16, _) => (rho * 0.7 + 0.1) / 0.00002,
                            _ => (rho * 0.7 + 0.007) / 0.0027,
                        };
                        v as u16
                    })
                    .collect()
            })
            .collect()
    }

    fn geography(l: &LandsatL1, x: f64, y: f64) -> (f64, f64) {
        (-47.8 + (x - l.ulx) / 107000.0, -15.36 + (y - l.uly) / 111000.0)
    }

    fn landsat_table(l: &LandsatL1) -> GeoTable {
        let g = geo_grid_landsat(l).unwrap();
        let mut t = GeoTable { ulx: g.ulx, uly: g.uly, res: g.res, nx: g.nx, ny: g.ny, lon: vec![], lat: vec![] };
        for i in 0..g.ny {
            for j in 0..g.nx {
                let (lon, lat) = geography(l, g.ulx + j as f64 * g.res, g.uly - i as f64 * g.res);
                t.lon.push(lon);
                t.lat.push(lat);
            }
        }
        t
    }

    fn run_landsat(l: &LandsatL1, d: &[Vec<u16>], impulse: bool, jobs: i32) -> SceneOut {
        let refs: Vec<&[u16]> = d.iter().map(|b| b.as_slice()).collect();
        let wvp = WvpSource { dir: None, wvp: 2.5, strict: false };
        let to_geo = |x: f64, y: f64| geography(l, x, y);
        let mut sp = SceneParams::force_defaults();
        sp.n_jobs = jobs;
        let scene = LandsatScene { l1: l, impulse, wvp: &wvp, to_geo: &to_geo };
        level2_scene(scene, &refs, None, None, &landsat_table(l), None, None, &sp, None).unwrap()
    }

    #[test]
    fn a_landsat_scene_gives_the_six_bands_the_given_water_vapor_and_the_view_of_the_swath() {
        for (lid, nb) in [(8, 9), (5, 7)] {
            let l = mtl(lid, 400, 360);
            assert_eq!(l.nb, nb);
            let g = geo_grid_landsat(&l).unwrap();
            assert_eq!((g.nx, g.ny, g.res, g.ulx, g.uly), (3, 3, 5000.0, l.ulx, l.uly));
            let d = landsat_dn(&l);
            let a = run_landsat(&l, &d, false, 1);
            let b = run_landsat(&l, &d, false, 4);
            assert_eq!(a.level2.boa.bands, b.level2.boa.bands);
            assert_eq!(a.level2.qai, b.level2.qai);
            let l2 = &a.level2;
            assert_eq!(l2.boa.domain, ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"]);
            assert_eq!(l2.boa.bands.len(), 6);
            let off: Vec<bool> = l2.qai.iter().map(|&q| qai::off(q)).collect();
            assert!(off[0] && off[400 * 180 + 399] && !off[400 * 180 + 200]);
            let on = off.iter().filter(|&&o| !o).count();
            assert!(on > off.len() / 2);
            for (band, domain) in l2.boa.bands.iter().zip(&l2.boa.domain) {
                let ok = band.iter().zip(&off).filter(|(&v, &o)| !o && (1..6000).contains(&v)).count();
                assert!(ok > on * 9 / 10, "LND{lid} {domain}: {ok} of {on}");
            }
            let wvp = l2.wvp.as_ref().unwrap();
            assert!(wvp.iter().zip(&off).all(|(&v, &o)| v == if o { crate::l2::NODATA } else { 2500 }));
            let vzn = l2.vzn.as_ref().unwrap();
            let view: Vec<i16> = vzn.iter().zip(&off).filter(|(_, &o)| !o).map(|(&v, _)| v).collect();
            let (lo, hi) = (*view.iter().min().unwrap(), *view.iter().max().unwrap());
            assert!(lo >= 0 && lo < hi && hi < 1000, "view zenith {lo} to {hi}");
        }
    }

    #[test]
    fn the_impulse_noise_is_for_the_8_bit_sensors_only() {
        for (lid, changes) in [(8, false), (5, true)] {
            let l = mtl(lid, 200, 180);
            let mut d = landsat_dn(&l);
            let red = l.domains.iter().position(|&x| x == "RED").unwrap();
            d[red][200 * 90 + 100] += 120;
            let (a, b) = (run_landsat(&l, &d, false, 1), run_landsat(&l, &d, true, 1));
            assert_eq!(a.level2.qai != b.level2.qai, changes, "LND{lid}");
            assert_eq!(a.level2.boa.bands != b.level2.boa.bands, changes, "LND{lid}");
        }
    }

    #[test]
    fn the_points_outside_the_table_are_asked_of_to_geo_and_a_nan_is_an_error() {
        let l = mtl(8, 200, 180);
        let d = landsat_dn(&l);
        let refs: Vec<&[u16]> = d.iter().map(|b| b.as_slice()).collect();
        let t = landsat_table(&l);
        let wvp = WvpSource { dir: None, wvp: 2.5, strict: false };
        let sp = SceneParams::force_defaults();
        let asked = std::sync::Mutex::new(Vec::new());
        let to_geo = |x: f64, y: f64| {
            asked.lock().unwrap().push((x, y));
            geography(&l, x, y)
        };
        let scene = LandsatScene { l1: &l, impulse: false, wvp: &wvp, to_geo: &to_geo };
        level2_scene(scene, &refs, None, None, &t, None, None, &sp, None).unwrap();
        let points = asked.lock().unwrap().clone();
        // the middle of the top and of the bottom of the swath
        assert_eq!(points.len(), 2, "{points:?}");
        assert!(points.iter().all(|&(x, y)| t.lookup(x, y).0.is_nan()));

        let nan = |_: f64, _: f64| (f64::NAN, f64::NAN);
        let scene = LandsatScene { to_geo: &nan, ..scene };
        let e = level2_scene(scene, &refs, None, None, &t, None, None, &sp, None).unwrap_err().to_string();
        assert!(e.contains("nadir line"), "{e}");
        assert!(landsat_toa(scene, &refs, &t, None, false, 1).is_err());
        // the number of bands is the sensor's
        let scene = LandsatScene { to_geo: &to_geo, ..scene };
        let e = level2_scene(scene, &refs[..8], None, None, &t, None, None, &sp, None).unwrap_err().to_string();
        assert!(e.contains("expected 9 bands"), "{e}");
    }
}
