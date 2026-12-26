//! The algorithms of zeit, in Rust. Each module is a port of the C++ core of
//! zeit 1.x (src/, removed in 2.0; see RUST_MIGRATION.md) operation by
//! operation, the same sums in the same order, and gives the same bits: "the
//! C++" in the comments is that core. The Python bindings live in the zeit-py
//! crate.

// The C++'s tests such as `!(s > 0.0)` are kept as they are: they fail on NaN,
// where `s <= 0.0` would pass it.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

pub mod active_sample;
pub mod anomaly;
pub mod aoa;
pub mod aod;
pub mod ar_reml;
pub mod atc;
pub mod atmo;
pub mod bap;
pub mod bayes_smooth;
pub mod beast;
pub mod bfast;
pub mod bfast_lite;
pub mod bfast_monitor;
pub mod brdf;
pub mod ccdc;
pub mod cirrus;
pub mod cloud_dist;
pub mod cmath;
pub mod coded;
pub mod coreg;
pub mod coreg_local;
pub mod correlation;
pub mod cva;
pub mod dist;
pub mod eigen;
pub mod eof;
pub mod ewmacd;
pub mod fields;
pub mod fmask;
pub mod fusion;
pub mod gas;
pub mod gdal_grid;
pub mod gls;
pub mod gsl_brent;
pub mod gsl_nmsimplex;
pub mod gsl_symmv;
pub mod hotspots;
pub mod imad;
pub mod improphe;
pub mod knndm;
pub mod l2;
pub mod l2scene;
pub mod landsat_l1;
pub mod landtrendr;
pub mod lasso;
pub mod mann_kendall;
pub mod medoid;
pub mod meta;
pub mod mnf;
pub mod omnibus;
pub mod optimize;
pub mod pansharpen;
pub mod parallax;
pub mod parallel;
pub mod parts;
pub mod phenology;
pub mod postproc;
pub mod profile;
pub mod qai;
pub mod radtran;
mod radtran_tables;
pub mod recovery;
pub mod resmerge;
pub mod robustfit;
pub mod s2l1c;
pub mod sample64;
pub mod sccd;
pub mod sma;
pub mod snic;
pub mod solpos;
pub mod som;
pub mod spatial;
pub mod spatial_normalize;
pub mod specadjust;
mod specadjust_tables;
pub mod speckle;
pub mod starfm;
pub mod stl;
pub mod sunview;
pub mod tasseled;
pub mod texture;
pub mod tmask;
pub mod topo;
pub mod topocorr;
pub mod tsa;
pub mod twdtw;
pub mod variogram;
pub mod warp;
pub mod whittaker;
