//! The metadata of an image as the atmospheric correction reads it: the fields of FORCE's `meta_t` (`meta-ll.h`) that
//! `atc-ll.c`, `sunview-ll.c` and `atmo-ll.c` use. Ported from FORCE 3.11.00 (Copyright (C) 2013-2022 David Frantz,
//! GPL-3.0-or-later, https://github.com/davidfrantz/force).
//!
//! Only these fields are here: the response function band of each band of the sensor (`cal_t::rsr_band`) and the grids
//! of the view angles of Sentinel-2 (`s2_meta`: the view zenith and azimuth in degrees on the coarse grid, and the value
//! for a cell without data), the additive offset of the Sentinel-2 conversion to reflectance (`cal_t::radd`) and the
//! Landsat calibration constants of `cal_t` (`lmax`, ..., `k2`). The rest of `meta_t` (the sun angle grids, the
//! reference system, the file names) is not here; the reading of the Sentinel-2 metadata files
//! (`parse_metadata_sentinel2` of `meta-ll.c`) is in [`crate::s2l1c`], that of the Landsat MTL file in
//! [`crate::landsat_l1`].

/// The calibration of one band (`cal_t`): its row in the table of spectral response functions.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cal {
    /// `rsr_band`: ID in the RSR table ([`crate::radtran`]'s `wavelength`, `e0`, `wvp_transmitt`, ...).
    pub rsr_band: usize,
    /// `radd`: the additive offset of the DN to reflectance conversion of Sentinel-2 (`RADIO_ADD_OFFSET` of the
    /// metadata, -1000 since processing baseline 04.00; 0 before). Read by `convert_level1` ([`crate::s2l1c`]).
    pub radd: f32,
    /// The Landsat calibration of `cal_t`, read from the MTL file by [`crate::landsat_l1`]: radiance range (`lmax`,
    /// `lmin`), quantized range (`qmax`, `qmin`), reflectance scale factor (`rmul`; `radd` above is its offset) and the
    /// constants of the brightness temperature (`k1`, `k2`). `init_calibration` sets them to `fill`; Sentinel-2 does not
    /// use them (they are 0 there, `Cal::default()`).
    pub lmax: f32,
    pub lmin: f32,
    pub qmax: f32,
    pub qmin: f32,
    pub rmul: f32,
    pub k1: f32,
    pub k2: f32,
    /// `fill`: the value of a calibration constant not (yet) read, `SHRT_MIN` (-32768) in `init_calibration`.
    pub fill: f32,
}

/// The Sentinel-2 grids of the metadata (`s2_meta`): `ny` rows of `nx` cells (the coarse grid of the atmospheric
/// correction), row `e`, column `f` at `e * nx + f`.
#[derive(Clone, Debug, Default)]
pub struct S2Meta {
    /// The value of a cell without data (`nodata`).
    pub nodata: f32,
    /// The view zenith and azimuth in degrees (`vzen`, `vazi`).
    pub vzen: Vec<f32>,
    pub vazi: Vec<f32>,
    /// The grid: cells in x and y (`nx`, `ny`).
    pub nx: usize,
    pub ny: usize,
}

impl S2Meta {
    /// `meta->s2.vzen[e][f]`.
    #[inline]
    pub fn vzen_at(&self, e: usize, f: usize) -> f32 {
        self.vzen[e * self.nx + f]
    }

    /// `meta->s2.vazi[e][f]`.
    #[inline]
    pub fn vazi_at(&self, e: usize, f: usize) -> f32 {
        self.vazi[e * self.nx + f]
    }
}

/// The metadata (`meta_t`): the calibration of every band and the Sentinel-2 angle grids.
#[derive(Clone, Debug, Default)]
pub struct Meta {
    pub cal: Vec<Cal>,
    pub s2: S2Meta,
}

impl Meta {
    /// Metadata with the given response function bands (`cal[b].rsr_band`) and no Sentinel-2 grids.
    pub fn from_rsr_bands(rsr_band: &[usize]) -> Self {
        Meta {
            cal: rsr_band
                .iter()
                .map(|&b| Cal {
                    rsr_band: b,
                    radd: 0.0,
                    ..Cal::default()
                })
                .collect(),
            s2: S2Meta::default(),
        }
    }
}
