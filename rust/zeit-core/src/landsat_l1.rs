//! Landsat Level 1 for the atmospheric correction: what FORCE's `force-l2ps` does before the correction to turn a
//! Landsat scene (TM, ETM+, OLI/TIRS of Collection 1 or 2) into the digital numbers, the metadata and the quality bits
//! `Atc::allocate` and `radiometric_correction` take, and into the TOA reflectance and brightness temperature. Ported from
//! FORCE 3.11.00 (Copyright (C) 2013-2022 David Frantz, GPL-3.0-or-later, https://github.com/davidfrantz/force); the
//! Sentinel-2 side is [`crate::s2l1c`]:
//!
//! * [`parse_metadata`]: `parse_metadata_landsat` of `meta-ll.c` with `parse_metadata_band`, `init_calibration` and
//!   `check_metadata`. The C reads the `MTL.txt` line by line (`fgets` into a 1024 byte buffer: a longer line is read in
//!   pieces), splits every line into words at ` =":` with `strtok_r` and looks at each pair of neighbouring words as a tag
//!   and its value (`tag = tokenptr` at the end of the loop: the value of one pair is the tag of the next); the function
//!   does the same on the bytes, so that what the C accepts and how it reads it is the same. It stops at a line with
//!   `END_GROUP = L1_METADATA_FILE` (a Collection 2 file has none and is read to its end). Collection 2 files list the
//!   `FILE_NAME_BAND_*` tags twice, before and after `SPACECRAFT_ID`: the first ones are read with no bands allocated yet
//!   and do nothing (the C loops over `nb` = 0 bands), the second ones give the file names. The rule "a constant is set
//!   only if it is still the fill value" makes the first of a repeated tag win.
//! * [`bounds_level1`] with [`impulse_noise_level1`]: the Landsat branch of `bounds_level1` and `impulse_noise_level1` of
//!   `read-ll.c` (the initial QAI: no-data, saturation, the optional buffer of the no-data pixels, the impulse noise of
//!   the 8 bit sensors).
//! * [`convert_level1`]: the Landsat branch of `convert_level1` of `read-ll.c` (DN to TOA reflectance and brightness
//!   temperature, both as `short`).
//! * [`LandsatL1::dn`]: the part of the DN brick `Atc::allocate` reads.
//!
//! Not here: the reading of the rasters (`read_level1` opens the band files with GDAL; the functions take the bands
//! already there), the projection of the image (the C gets it from the first band file with `GDALOpen`; the file names
//! are in [`LandsatL1::fname`]), the search of the `MTL` file in the directory (`findfile_pattern`; the function takes the
//! bytes of the file and the directory string the file names are built with, as the C does with `"%s/%s"`), and the
//! `week` and `ce` fields of the date (`doy2week`, `doy2ce`; nothing of the correction reads them).
//!
//! Where the Rust differs from the C: the C crashes (dereferences a `NULL`) when a tag that needs a value is the last word
//! of a line, or when `DATE_ACQUIRED` or the `SCENE_CENTER_TIME` is short; these are errors here. The size, resolution,
//! corner and date of the image, which the C does not check (it would read the uninitialised `date_t` and the defaults of
//! the new brick), are required here. A tag that sets the size of the brick before `SPACECRAFT_ID` crashes the C (the brick
//! does not exist yet); here the value is kept.
//!
//! Where FORCE's C has a bug, Zeit fixes it instead of reproducing it (four places, no compatibility switch):
//!
//! * `check_metadata` tests `lmax` twice and never `lmin`: here a missing `lmin` is an error ("error in Lmin").
//! * The tier of a Collection 2 file: the C sets it only from `DATA_TYPE`/`PRODUCT_TYPE` (absent in Collection 2) and lowers
//!   it from `COLLECTION_CATEGORY` (`T2` is 2, `RT` 3), so a `T1` scene keeps the fill value; here `T1` is tier 1, and the
//!   category wins over the product type.
//! * `impulse_noise_level1` updates the second largest standard deviation only when a new maximum is found (sd = [10, 40,
//!   30] gives 10 instead of 30); here it is the true second largest of the three.
//! * `convert_level1`: the C's `(short)(tmp * scale)` of a reflectance wraps when it exceeds the range of a `short` (very
//!   low sun); here it is clamped to `SHRT_MAX` (32767), the rule FORCE itself uses for the temperature.
//!
//! Still reproduced as the C does: the first value of a repeated tag wins, the first list of file names of Collection 2 is
//! ignored, the rest of the `DATE_ACQUIRED` line is not read, the QAI changes during the impulse noise scan (a pixel set
//! off leaves the neighbourhood of the later ones), a reflectance of zero or less sets the pixel off (the cirrus band gets
//! 0), and the old style branch with `E0` is unreachable from a file.

use crate::atc::{Atc, Dn, C_ZEN, FORCE_NO_DATA};
use crate::gas::ji2p;
use crate::l2::c_short;
use crate::meta::{Cal, Meta};
use crate::parallax;
use crate::parallel::for_each_row;
use crate::qai;
use crate::radtran::{self, md2doy, Date};
use crate::s2l1c::{atof, atoi, c_lines_n};

/// `NPOW_10`: the size of the line buffer and of the file names.
const NPOW_10: usize = 1024;
/// `SHRT_MIN`: the fill value of the calibration constants (as `float`) and of the tier, data type and saturation.
pub const FILL: f32 = -32768.0;
const FILL_I: i32 = i16::MIN as i32;
/// The scale of the TOA reflectance (`set_brick_scale(TOA, b, 10000)`) and of the brightness temperature (100).
pub const TOA_SCALE: f32 = 10000.0;
pub const TEMP_SCALE: f32 = 100.0;
/// The approximate wavelength of the thermal band in um (`set_brick_wavelength(DN, b, 11.0)`).
pub const TEMP_WAVELENGTH: f32 = 11.0;

/// An error of the metadata, of the arrays or of the bounds.
#[derive(Debug, Clone, PartialEq)]
pub enum LandsatL1Error {
    /// The FORCE `return FAILURE` (or a crash of the C on a missing word) with its message.
    Metadata(String),
    /// `Unacceptable tier.` (`exit(1)`): the tier of the product is above the one the parameters accept.
    Tier { tier: i32, max_tier: i32 },
    /// `zero-filled temperature.`: no pixel has a non-zero thermal band.
    ZeroTemperature,
    /// The domain of a band the impulse noise needs (`BLUE`, `GREEN`, `RED`) is not among the bands.
    Domain(&'static str),
    /// An array of the wrong size.
    Shape(String),
}

impl std::fmt::Display for LandsatL1Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LandsatL1Error::Metadata(m) => write!(f, "Landsat metadata: {m}"),
            LandsatL1Error::Tier { tier, max_tier } => {
                write!(
                    f,
                    "Unacceptable tier: the product is tier {tier}, at most {max_tier} is accepted"
                )
            }
            LandsatL1Error::ZeroTemperature => write!(f, "zero-filled temperature"),
            LandsatL1Error::Domain(d) => write!(f, "no {d} band available"),
            LandsatL1Error::Shape(m) => write!(f, "{m}"),
        }
    }
}
impl std::error::Error for LandsatL1Error {}

fn bad<T>(m: &str) -> Result<T, LandsatL1Error> {
    Err(LandsatL1Error::Metadata(m.to_string()))
}

/// The word of the C's `tokenptr` where the C does not test for NULL (and would crash).
fn need(w: Option<&[u8]>) -> Result<&[u8], LandsatL1Error> {
    w.map_or_else(|| bad("a line ends where a value was expected"), Ok)
}

/// `strtok_r` with the separators ` =":` (a newline is not one: it ends up in the last word of the line).
fn words(line: &[u8]) -> Vec<&[u8]> {
    line.split(|c| matches!(c, b' ' | b'=' | b'"' | b':'))
        .filter(|w| !w.is_empty())
        .collect()
}

/// `strstr(hay, needle) != NULL`.
fn contains(hay: &[u8], needle: &[u8]) -> bool {
    needle.is_empty() || hay.windows(needle.len()).any(|w| w == needle)
}

/// `init_calibration`: every constant is the fill value.
fn init_calibration() -> Cal {
    Cal {
        rsr_band: 0,
        radd: FILL,
        lmax: FILL,
        lmin: FILL,
        qmax: FILL,
        qmin: FILL,
        rmul: FILL,
        k1: FILL,
        k2: FILL,
        fill: FILL,
    }
}

/// A Landsat scene as the correction takes it.
#[derive(Clone, Debug)]
pub struct LandsatL1 {
    /// `meta_t`: the response function band, the calibration constants of each band.
    pub meta: Meta,
    /// The number of the spacecraft (the last character of `SPACECRAFT_ID`: 4, 5, 7, 8, 9) and `"LND%02d"`.
    pub lid: i32,
    pub sensor: String,
    /// `meta->dtype` (bits of the digital numbers, 8 or 16), `meta->sat` (the saturation value) and `meta->tier`
    /// (1 for `L1T`/`L1TP` of `DATA_TYPE`/`PRODUCT_TYPE`, 2 for `L1G`...; `COLLECTION_CATEGORY` `T1` is 1, `T2` 2, `RT` 3
    /// and wins over the product type; -32768 if neither tag says. FORCE's C leaves a Collection 2 `T1` file at -32768).
    pub dtype: i32,
    pub sat: i32,
    pub tier: i32,
    /// The number of bands (7 for TM and ETM+, 9 for OLI/TIRS) and the index of the thermal band (the last one).
    pub nb: usize,
    pub b_temp: usize,
    /// The index of the cirrus band (OLI/TIRS), if any.
    pub b_cirrus: Option<usize>,
    /// The domain of each band, in the order of the C (`"BLUE"`, ..., `"TEMP"`).
    pub domains: Vec<&'static str>,
    /// The band name in the original files (`orig_band`) and the file of each band (`fname`: the directory, a slash, the
    /// name of the file).
    pub orig_band: Vec<&'static str>,
    pub fname: Vec<String>,
    /// The image: columns, rows, resolution (m), upper left corner (the map coordinate of the pixel centre of the
    /// metadata minus 15 m in x and plus 15 m in y: `atof(...)-15`, `atof(...)+15`).
    pub ncols: i32,
    pub nrows: i32,
    pub res: f64,
    pub ulx: f64,
    pub uly: f64,
    /// The acquisition date and the scene centre time (the time zone is 0).
    pub date: Date,
    /// `meta->refsys_id`: `"%03d%03d"` of the WRS path and row (`refsys_type` is `"WRS-2"`).
    pub refsys_id: String,
}

/// The bands of the C, in order: the name in the original files and the domain.
fn band_table(lid: i32) -> &'static [(&'static str, &'static str)] {
    if lid >= 8 {
        &[
            ("1", "ULTRABLUE"),
            ("2", "BLUE"),
            ("3", "GREEN"),
            ("4", "RED"),
            ("5", "NIR"),
            ("9", "CIRRUS"),
            ("6", "SWIR1"),
            ("7", "SWIR2"),
            ("10", "TEMP"),
        ]
    } else {
        &[
            ("1", "BLUE"),
            ("2", "GREEN"),
            ("3", "RED"),
            ("4", "NIR"),
            ("5", "SWIR1"),
            ("7", "SWIR2"),
            ("6", "TEMP"),
        ]
    }
}

/// `parse_metadata_band`: the band-specific tags. `ty` is 0 for the file name, 1 `Lmax`, 2 `Lmin`, 3 `Qcalmax`, 4
/// `Qcalmin`, 5 reflectance multiplier, 6 reflectance offset, 7 `K1`, 8 `K2`. The tag of the band is compared with the
/// two spellings of the C (the Collection 1/2 name and the old one); a constant is set only if it is still the fill
/// value, so that the first of a repeated tag wins. The thermal band of Landsat 7 is the `_VCID_1` one.
#[allow(clippy::too_many_arguments, clippy::collapsible_match)]
fn parse_metadata_band(
    d_level1: &str,
    tag: &[u8],
    value: Option<&[u8]>,
    cal: &mut Cal,
    fname: &mut String,
    orig_band: &str,
    lid: i32,
    ty: u8,
) -> Result<(), LandsatL1Error> {
    let (add1, add2) = if lid == 7 && orig_band == "6" {
        ("_VCID_1", "1")
    } else {
        ("", "")
    };
    let is = |a: &str, b: Option<&str>| tag == a.as_bytes() || b.is_some_and(|b| tag == b.as_bytes());
    let val = || need(value);
    let ob = orig_band;
    match ty {
        0 => {
            if fname == "NULL" {
                let s1 = format!("FILE_NAME_BAND_{ob}{add1}");
                let s2 = format!("BAND{ob}{add2}_FILE_NAME");
                if is(&s1, Some(&s2)) {
                    let f = format!("{}/{}", d_level1, String::from_utf8_lossy(val()?));
                    if f.len() >= NPOW_10 {
                        return bad("Buffer Overflow in assembling filename");
                    }
                    *fname = f;
                }
            }
        }
        1 => {
            if cal.lmax == cal.fill
                && is(
                    &format!("RADIANCE_MAXIMUM_BAND_{ob}{add1}"),
                    Some(&format!("LMAX_BAND{ob}{add2}")),
                )
            {
                cal.lmax = atof(val()?) as f32;
            }
        }
        2 => {
            if cal.lmin == cal.fill
                && is(
                    &format!("RADIANCE_MINIMUM_BAND_{ob}{add1}"),
                    Some(&format!("LMIN_BAND{ob}{add2}")),
                )
            {
                cal.lmin = atof(val()?) as f32;
            }
        }
        3 => {
            if cal.qmax == cal.fill
                && is(
                    &format!("QUANTIZE_CAL_MAX_BAND_{ob}{add1}"),
                    Some(&format!("QCALMAX_BAND{ob}{add2}")),
                )
            {
                cal.qmax = atof(val()?) as f32;
            }
        }
        4 => {
            if cal.qmin == cal.fill
                && is(
                    &format!("QUANTIZE_CAL_MIN_BAND_{ob}{add1}"),
                    Some(&format!("QCALMIN_BAND{ob}{add2}")),
                )
            {
                cal.qmin = atof(val()?) as f32;
            }
        }
        5 => {
            if cal.rmul == cal.fill && is(&format!("REFLECTANCE_MULT_BAND_{ob}{add1}"), None) {
                cal.rmul = atof(val()?) as f32;
            }
        }
        6 => {
            if cal.radd == cal.fill && is(&format!("REFLECTANCE_ADD_BAND_{ob}{add1}"), None) {
                cal.radd = atof(val()?) as f32;
            }
        }
        7 => {
            if cal.k1 == cal.fill && is(&format!("K1_CONSTANT_BAND_{ob}{add1}"), None) {
                cal.k1 = atof(val()?) as f32;
            }
        }
        8 => {
            if cal.k2 == cal.fill && is(&format!("K2_CONSTANT_BAND_{ob}{add1}"), None) {
                cal.k2 = atof(val()?) as f32;
            }
        }
        _ => {}
    }
    Ok(())
}

/// `for (b=0; b<nb; b++) parse_metadata_band(...)` (with `if (b != b_temp)` for the reflectance coefficients: `skip_temp`);
/// nothing is done while no band is allocated yet (before `SPACECRAFT_ID`).
#[allow(clippy::too_many_arguments)]
fn band_loop(
    d_level1: &str,
    tag: &[u8],
    value: Option<&[u8]>,
    cal: &mut [Cal],
    fname: &mut [String],
    orig: &[&str],
    b_temp: usize,
    lid: i32,
    ty: u8,
    skip_temp: bool,
) -> Result<(), LandsatL1Error> {
    for b in 0..cal.len() {
        if skip_temp && b == b_temp {
            continue;
        }
        parse_metadata_band(d_level1, tag, value, &mut cal[b], &mut fname[b], orig[b], lid, ty)?;
    }
    Ok(())
}

/// `parse_metadata_landsat` of `meta-ll.c` on the bytes of the `MTL.txt` file, `d_level1` being the directory the file
/// names are put after (`"%s/%s"`), and `max_tier` the tier the parameters accept (`pl2->tier`). Runs `check_metadata`
/// at the end.
pub fn parse_metadata(mtl: &[u8], d_level1: &str, max_tier: i32) -> Result<LandsatL1, LandsatL1Error> {
    let mut lid = 0i32;
    let (mut path, mut row) = (0i32, 0i32);
    let (mut dtype, mut sat, mut tier) = (FILL_I, FILL_I, FILL_I);
    let mut cat_tier: Option<i32> = None;
    let mut nb = 0usize;
    let mut b_temp = 0usize;
    let mut cal: Vec<Cal> = Vec::new();
    let mut orig: Vec<&'static str> = Vec::new();
    let mut domains: Vec<&'static str> = Vec::new();
    let mut fname: Vec<String> = Vec::new();
    let (mut ncols, mut nrows): (Option<i32>, Option<i32>) = (None, None);
    let (mut res, mut ulx, mut uly): (Option<f64>, Option<f64>, Option<f64>) = (None, None, None);
    let mut date = Date::default();
    let (mut have_date, mut have_time) = (false, false);

    for line in c_lines_n(mtl, NPOW_10) {
        if contains(line, b"END_GROUP = L1_METADATA_FILE") {
            break;
        }
        let w = words(line);
        // get tag
        let Some(&first) = w.first() else { continue };
        let mut pos = 1usize;
        let mut tag: &[u8] = first;
        let mut cur: Option<&[u8]> = Some(first);

        // extract parameters by comparing tag
        while cur.is_some() {
            cur = w.get(pos).copied();
            pos += 1;
            if tag == b"SPACECRAFT_ID" {
                // Landsat sensor
                let v = need(cur)?;
                lid = atoi(&v[v.len() - 1..]);
                // set datatype, saturation value, and number of bands
                if lid >= 8 {
                    dtype = 16;
                    sat = 65535;
                    nb = 9;
                } else {
                    dtype = 8;
                    sat = 255;
                    nb = 7;
                }
                // set start of Relative Spectral Response Array
                let b_rsr = match lid {
                    4 => radtran::RSR_START_LND04,
                    5 => radtran::RSR_START_LND05,
                    7 => radtran::RSR_START_LND07,
                    8 => radtran::RSR_START_LND08,
                    9 => radtran::RSR_START_LND09,
                    _ => return bad("unknown satellite"),
                };
                let table = band_table(lid);
                cal = (0..nb)
                    .map(|b| Cal {
                        rsr_band: b_rsr + b,
                        ..init_calibration()
                    })
                    .collect();
                orig = table.iter().map(|t| t.0).collect();
                domains = table.iter().map(|t| t.1).collect();
                fname = vec!["NULL".to_string(); nb];
                b_temp = nb - 1;
            } else if contains(tag, b"FILE_NAME") {
                // file names
                band_loop(d_level1, tag, cur, &mut cal, &mut fname, &orig, b_temp, lid, 0, false)?;
            } else if tag == b"DATA_TYPE" || tag == b"PRODUCT_TYPE" {
                // product type
                let v = need(cur)?;
                tier = if contains(v, b"L1T") || contains(v, b"L1TP") {
                    1
                } else {
                    2
                };
            } else if tag == b"COLLECTION_CATEGORY" {
                // tier level (Zeit fixes the C: `T1` is tier 1, the C leaves a Collection 2 T1 file at the fill value);
                // the category wins over the product type wherever the two tags are, and the highest of a repeated tag
                // stays (the C only lowers the tier, never raises it)
                let v = need(cur)?;
                let t = if contains(v, b"RT") {
                    Some(3)
                } else if contains(v, b"T2") {
                    Some(2)
                } else if contains(v, b"T1") {
                    Some(1)
                } else {
                    None
                };
                if let Some(t) = t {
                    cat_tier = Some(cat_tier.map_or(t, |c: i32| c.max(t)));
                }
            } else if tag == b"PRODUCT_SAMPLES_REF" || tag == b"REFLECTIVE_SAMPLES" {
                // dimension variables
                ncols = Some(atoi(need(cur)?));
            } else if tag == b"PRODUCT_LINES_REF" || tag == b"REFLECTIVE_LINES" {
                nrows = Some(atoi(need(cur)?));
            } else if tag == b"GRID_CELL_SIZE_REF" || tag == b"GRID_CELL_SIZE_REFLECTIVE" {
                // resolution variables
                res = Some(atoi(need(cur)?) as f64);
            } else if tag == b"PRODUCT_UL_CORNER_MAPX" || tag == b"CORNER_UL_PROJECTION_X_PRODUCT" {
                // bounding box variables: map
                ulx = Some(atof(need(cur)?) - 15.0);
            } else if tag == b"PRODUCT_UL_CORNER_MAPY" || tag == b"CORNER_UL_PROJECTION_Y_PRODUCT" {
                uly = Some(atof(need(cur)?) + 15.0);
            } else if tag == b"WRS_PATH" {
                // acquisition variables
                path = atoi(need(cur)?);
            } else if tag == b"WRS_ROW" || tag == b"STARTING_ROW" {
                row = atoi(need(cur)?);
            } else if tag == b"ACQUISITION_DATE" || tag == b"DATE_ACQUIRED" {
                // strtok_r(tokenptr, "-", &saveptr): the value is split in place, and the saveptr ends after it: nothing
                // else of the line is read; the next tag is the first piece (the year)
                let v = need(cur)?;
                let mut parts = v.split(|&c| c == b'-').filter(|p| !p.is_empty());
                let year = need(parts.next())?;
                date.year = atoi(year);
                date.month = atoi(need(parts.next())?);
                date.day = atoi(need(parts.next())?);
                date.doy = md2doy(date.month, date.day);
                have_date = true;
                pos = w.len();
                cur = Some(year);
            } else if tag == b"SCENE_CENTER_TIME" || tag == b"SCENE_CENTER_SCAN_TIME" {
                // the C's strtok continues on the same line: hh, mm, ss are the next three words (the colons separate)
                date.hh = atoi(need(cur)?);
                let t1 = need(w.get(pos).copied())?;
                pos += 1;
                date.mm = atoi(t1);
                let t2 = need(w.get(pos).copied())?;
                pos += 1;
                date.ss = atoi(t2);
                date.tz = 0;
                have_time = true;
                cur = Some(t2);
            } else if !contains(tag, b"Q") && (contains(tag, b"LMAX_") || contains(tag, b"RADIANCE_MAXIMUM_")) {
                // calibration variables
                band_loop(d_level1, tag, cur, &mut cal, &mut fname, &orig, b_temp, lid, 1, false)?;
            } else if !contains(tag, b"Q") && (contains(tag, b"LMIN_") || contains(tag, b"RADIANCE_MINIMUM_")) {
                band_loop(d_level1, tag, cur, &mut cal, &mut fname, &orig, b_temp, lid, 2, false)?;
            } else if contains(tag, b"QCALMAX_") || contains(tag, b"QUANTIZE_CAL_MAX_") {
                band_loop(d_level1, tag, cur, &mut cal, &mut fname, &orig, b_temp, lid, 3, false)?;
            } else if contains(tag, b"QCALMIN_") || contains(tag, b"QUANTIZE_CAL_MIN_") {
                band_loop(d_level1, tag, cur, &mut cal, &mut fname, &orig, b_temp, lid, 4, false)?;
            } else if contains(tag, b"REFLECTANCE_MULT_") {
                band_loop(d_level1, tag, cur, &mut cal, &mut fname, &orig, b_temp, lid, 5, true)?;
            } else if contains(tag, b"REFLECTANCE_ADD_") {
                band_loop(d_level1, tag, cur, &mut cal, &mut fname, &orig, b_temp, lid, 6, true)?;
            } else if contains(tag, b"K1_CONSTANT_") || contains(tag, b"K2_CONSTANT_") {
                if cal.is_empty() {
                    return bad("a thermal constant before SPACECRAFT_ID");
                }
                let ty = if contains(tag, b"K1_CONSTANT_") { 7 } else { 8 };
                parse_metadata_band(
                    d_level1,
                    tag,
                    cur,
                    &mut cal[b_temp],
                    &mut fname[b_temp],
                    orig[b_temp],
                    lid,
                    ty,
                )?;
            }

            // in case tag (key words) is not the first word in a line
            tag = match cur {
                Some(c) => c,
                None => break,
            };
        }
    }

    if cal.is_empty() {
        return bad("no SPACECRAFT_ID");
    }
    let (Some(ncols), Some(nrows), Some(res), Some(ulx), Some(uly)) = (ncols, nrows, res, ulx, uly) else {
        return bad("no size, resolution or upper left corner of the image");
    };
    if !have_date || !have_time {
        return bad("no acquisition date or scene centre time");
    }
    let refsys_id = format!("{path:03}{row:03}");

    // if K1 was not given in MTL
    if cal[b_temp].k1 == FILL {
        match lid {
            7 => cal[b_temp].k1 = 666.09f64 as f32,
            5 => cal[b_temp].k1 = 607.76f64 as f32,
            4 => cal[b_temp].k1 = 671.62f64 as f32,
            _ => {}
        }
    }
    // if K2 was not given in MTL
    if cal[b_temp].k2 == FILL {
        match lid {
            7 => cal[b_temp].k2 = 1282.71f64 as f32,
            5 => cal[b_temp].k2 = 1260.56f64 as f32,
            4 => cal[b_temp].k2 = 1284.30f64 as f32,
            _ => {}
        }
    }

    if let Some(t) = cat_tier {
        tier = t;
    }

    // check_metadata
    if dtype == FILL_I {
        return bad("error in dtype");
    }
    if sat == FILL_I {
        return bad("error in sat");
    }
    if tier > max_tier {
        return Err(LandsatL1Error::Tier { tier, max_tier });
    }
    for (b, c) in cal.iter().enumerate() {
        if fname[b] == "NULL" {
            return bad("error in fname");
        }
        if c.lmax == c.fill {
            return bad("error in Lmax");
        }
        // the C tests `lmax` twice and never `lmin` (a typo); Zeit tests `lmin`
        if c.lmin == c.fill {
            return bad("error in Lmin");
        }
        if c.qmax == c.fill {
            return bad("error in Qcalmax");
        }
        if c.qmin == c.fill {
            return bad("error in Qcalmin");
        }
        if b != b_temp && c.rmul == c.fill {
            return bad("error in reflectance scale factor (x)");
        }
        if b != b_temp && c.radd == c.fill {
            return bad("error in reflectance scale factor (+)");
        }
    }
    if cal[b_temp].k1 == cal[b_temp].fill {
        return bad("error in k1");
    }
    if cal[b_temp].k2 == cal[b_temp].fill {
        return bad("error in k2");
    }

    let b_cirrus = domains.iter().position(|&d| d == "CIRRUS");
    Ok(LandsatL1 {
        meta: Meta { cal, ..Meta::default() },
        lid,
        sensor: format!("LND{lid:02}"),
        dtype,
        sat,
        tier,
        nb,
        b_temp,
        b_cirrus,
        domains,
        orig_band: orig,
        fname,
        ncols,
        nrows,
        res,
        ulx,
        uly,
        date,
        refsys_id,
    })
}

impl LandsatL1 {
    /// The part of the DN brick that `Atc::allocate` reads: the size and resolution of the image, and the wavelength
    /// (um) and domain of each band (the thermal band has the approximate 11 um).
    pub fn dn(&self) -> Dn {
        Dn {
            nx: self.ncols as usize,
            ny: self.nrows as usize,
            res: self.res,
            wavelength: self
                .meta
                .cal
                .iter()
                .enumerate()
                .map(|(b, c)| {
                    if b != self.b_temp {
                        radtran::wavelength(c.rsr_band)
                    } else {
                        TEMP_WAVELENGTH
                    }
                })
                .collect(),
            domain: self.domains.iter().map(|d| d.to_string()).collect(),
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// read-ll.c
// ---------------------------------------------------------------------------------------------------------------

fn check_bands(l1: &LandsatL1, dn: &[&[u16]]) -> Result<usize, LandsatL1Error> {
    let nc = l1.ncols.max(0) as usize * l1.nrows.max(0) as usize;
    if dn.len() != l1.nb || dn.iter().any(|b| b.len() != nc) {
        return Err(LandsatL1Error::Shape(format!(
            "expected {} bands of {nc} values",
            l1.nb
        )));
    }
    Ok(nc)
}

/// `bounds_level1` for Landsat: the initial QAI (`short`, [`crate::qai`]'s bits) of the image. A pixel is off (no-data)
/// where any band but the cirrus band is 0, and saturated where a band but the thermal one is at least `sat` (checked band
/// by band in order, and the search of a pixel stops at the first of either); the off flag is buffered by one pixel with
/// FORCE's midpoint circle (`buffer_`) if `buffer_nodata`; no pixel with a non-zero thermal band is an error; then the
/// impulse noise of [`impulse_noise_level1`] if `impulse`.
pub fn bounds_level1(
    l1: &LandsatL1,
    dn: &[&[u16]],
    buffer_nodata: bool,
    impulse: bool,
) -> Result<Vec<i16>, LandsatL1Error> {
    let nc = check_bands(l1, dn)?;
    let (nx, ny) = (l1.ncols as usize, l1.nrows as usize);
    let mut off = vec![false; nc];
    let mut qai = vec![0i16; nc];
    let mut tvalid = 0usize;
    for p in 0..nc {
        for (b, band) in dn.iter().enumerate() {
            // if any layer void --> boundary
            if Some(b) != l1.b_cirrus && band[p] == 0 {
                off[p] = true;
                break;
            }
            // if any (non-temp) layer saturated
            if b != l1.b_temp && band[p] as i32 >= l1.sat {
                qai::set_saturation(&mut qai[p], true);
                break;
            }
            // if temperature has any non-0 value (reached only if nothing above broke the loop)
            if b == l1.b_temp {
                tvalid += 1;
            }
        }
    }
    // buffer one pixel (pixels are somehow contaminated. due to resampling?)
    if buffer_nodata {
        off = parallax::buffer(&off, nx, ny, 1, true, 1);
    }
    for (q, &o) in qai.iter_mut().zip(&off) {
        qai::set_off(q, o);
    }
    if tvalid == 0 {
        return Err(LandsatL1Error::ZeroTemperature);
    }
    impulse_noise_level1(l1, dn, &mut qai, impulse)?;
    Ok(qai)
}

/// `var_recurrence` of `stats-cl.c`: the one-pass update of the mean and of the sum of squares of the deviations.
fn var_recurrence(x: f64, mx: &mut f64, vx: &mut f64, n: f64) {
    let (oldmx, oldvx) = (*mx, *vx);
    *mx = oldmx + (x - oldmx) / n;
    *vx = oldvx + (x - oldmx) * (x - *mx);
}

/// `standdev` of `stats-cl.c` (`sqrt(var / (n - 1))`).
fn standdev(var: f64, n: f64) -> f64 {
    (var / (n - 1.0)).sqrt()
}

/// The decision of `impulse_noise_level1` on the standard deviations of the three bands: the largest minus the second
/// largest above 15. The C updates the second largest only when a new largest is found (`if (sd[b] > maxsd){ max2sd =
/// maxsd; maxsd = sd[b];}`), so a value between the two is ignored (sd = [10, 40, 30] gives a second largest of 10); Zeit
/// fixes this and takes the true largest and second largest. NaN (a neighbourhood of one pixel) never flags.
fn impulse_noise(sd: [f64; 3]) -> bool {
    if sd.iter().any(|s| s.is_nan()) {
        return false;
    }
    let mut v = sd;
    v.sort_by(|a, b| b.total_cmp(a));
    (v[0] - v[1]) > 15.0
}

/// `impulse_noise_level1`: the impulse noise of the 8 bit Landsat data. For each pixel inside the border that is not off,
/// the standard deviation of the blue, green and red DN of its 3 x 3 neighbourhood (the pixels that are off left out) is
/// computed; the pixel is set off if the largest of the three is more than 15 above the "second" ([`impulse_noise`]). The
/// QAI is changed during the scan, in row order: a pixel set off is no longer in the neighbourhood of the later ones, as in
/// the C. Nothing is done for 16 bit data or if `impulse` is false.
pub fn impulse_noise_level1(
    l1: &LandsatL1,
    dn: &[&[u16]],
    qai: &mut [i16],
    impulse: bool,
) -> Result<(), LandsatL1Error> {
    // impact noise was not observed yet in 16bit data
    if l1.dtype != 8 || !impulse {
        return Ok(());
    }
    let nc = check_bands(l1, dn)?;
    if qai.len() != nc {
        return Err(LandsatL1Error::Shape(format!(
            "the QAI has {} values, not {nc}",
            qai.len()
        )));
    }
    let (nx, ny) = (l1.ncols as usize, l1.nrows as usize);
    let find = |d: &'static str| l1.domains.iter().position(|&x| x == d).ok_or(LandsatL1Error::Domain(d));
    let bands = [find("BLUE")?, find("GREEN")?, find("RED")?];

    for i in 1..ny.saturating_sub(1) {
        for j in 1..nx.saturating_sub(1) {
            let p = i * nx + j;
            if qai::off(qai[p]) {
                continue;
            }
            let mut k = 0i32;
            let mut mx = [0.0f64; 3];
            let mut varx = [0.0f64; 3];
            for ii in 0..3 {
                for jj in 0..3 {
                    let q = nx * (i + ii - 1) + j + jj - 1;
                    if qai::off(qai[q]) {
                        continue;
                    }
                    k += 1;
                    if k == 1 {
                        for b in 0..3 {
                            mx[b] = dn[bands[b]][q] as f64;
                        }
                    } else {
                        for b in 0..3 {
                            var_recurrence(dn[bands[b]][q] as f64, &mut mx[b], &mut varx[b], k as f64);
                        }
                    }
                }
            }
            if k > 0 {
                let sd = [
                    standdev(varx[0], k as f64),
                    standdev(varx[1], k as f64),
                    standdev(varx[2], k as f64),
                ];
                if impulse_noise(sd) {
                    qai::set_off(&mut qai[p], true);
                }
            }
        }
    }
    Ok(())
}

/// `doy2dsun` of `sun-cl.c`: the Earth-Sun distance (astronomical units) of a day of year, as a `float`.
pub fn doy2dsun(doy: i32) -> f32 {
    let doy = doy.min(365);
    // 2*M_PI*(doy-1)/365 in double, stored in a float; cos(), sin() take the float as a double and 2*day_angle is a float
    let day_angle: f32 = (2.0 * std::f64::consts::PI * (doy - 1) as f64 / 365.0) as f32;
    let (a, a2) = (day_angle as f64, (2.0 * day_angle) as f64);
    (1.0 / (1.00011 + 0.034221 * a.cos() + 0.001280 * a.sin() + 0.000719 * a2.cos() + 0.000077 * a2.sin()).sqrt())
        as f32
}

/// `convert_level1` for Landsat: the TOA reflectance of each band (scaled by [`TOA_SCALE`]) and the brightness temperature
/// of the thermal band (kelvin, scaled by [`TEMP_SCALE`]), as `short`s, with the C's single precision arithmetic; the
/// no-data value (-9999) where the QAI is off. `qai` is changed: where a reflective band comes out below `FLT_MIN` (a
/// reflectance of zero or less) the pixel is set off, and the later bands see it (the cirrus band gets 0 and the pixel is
/// kept). `atc` gives the cosine of the sun zenith of the coarse cell under the pixel (`xy_sun`, band `cZEN`) and the solar
/// irradiance of each band (`E0`, for the old style conversion of a file with no `REFLECTANCE_MULT`, which `check_metadata`
/// in fact refuses).
///
/// The types of the C: `A = (lmax - lmin) / (qmax - qmin)` and `rad = A * (dn - qmin) + lmin` are floats; the temperature is
/// `k2 / log(k1 / rad + 1) * scale` with the division inside the `log` in float and the rest in double (`log` is the
/// double function), stored in a float, then `tmp < SHRT_MAX ? (short)tmp : SHRT_MAX`; the reflectance is a float
/// (`(radd + rmul * dn) / sun`) and `(short)(tmp * scale)`, which Zeit clamps to `SHRT_MAX` where `tmp * scale` is
/// 32767 or more (the C wraps there, with gcc's conversion of an out of range float, [`c_short`]); in range it truncates.
pub fn convert_level1(
    l1: &LandsatL1,
    dn: &[&[u16]],
    qai: &mut [i16],
    atc: &Atc,
    n_jobs: i32,
) -> Result<Vec<Vec<i16>>, LandsatL1Error> {
    let nc = check_bands(l1, dn)?;
    if qai.len() != nc {
        return Err(LandsatL1Error::Shape(format!(
            "the QAI has {} values, not {nc}",
            qai.len()
        )));
    }
    if atc.e0.len() < l1.nb || atc.xy_sun.bands.len() <= C_ZEN || atc.xy_sun.bands[C_ZEN].len() < atc.xy_sun.ncell() {
        return Err(LandsatL1Error::Shape(
            "the Atc has no solar irradiance or cZEN for these bands".to_string(),
        ));
    }
    let nodata = FORCE_NO_DATA as i16;
    let sun = &atc.xy_sun;
    let sun_ = &sun.bands[C_ZEN];
    let nx = l1.ncols as usize;
    const W: usize = 4096;

    let dsun = doy2dsun(l1.date.doy);
    let pi_dsun2: f32 = (std::f64::consts::PI * dsun as f64 * dsun as f64) as f32;

    let mut toa = vec![vec![0i16; nc]; l1.nb];
    for b in 0..l1.nb {
        let toa_scale: f32 = if b != l1.b_temp { TOA_SCALE } else { TEMP_SCALE };
        let cal = l1.meta.cal[b];
        let a: f32 = (cal.lmax - cal.lmin) / (cal.qmax - cal.qmin);
        let band = dn[b];
        let is_cirrus = Some(b) == l1.b_cirrus;
        let is_temp = b == l1.b_temp;

        // [toa, qai] of each pixel: a pixel is written by one thread only
        let mut out: Vec<[i16; 2]> = qai.iter().map(|&q| [0, q]).collect();
        for_each_row(
            &mut out,
            W,
            n_jobs,
            || (),
            |_, k, row| {
                for (q, o) in row.iter_mut().enumerate() {
                    let p = k * W + q;
                    if qai::off(o[1]) {
                        o[0] = nodata;
                        continue;
                    }
                    // dn to radiance
                    let rad: f32 = a * (band[p] as f32 - cal.qmin) + cal.lmin;
                    if is_temp {
                        // radiance to brightness temperature in kelvin
                        let t = ((cal.k1 / rad) + 1.0f32) as f64;
                        let tmp: f32 = (cal.k2 as f64 / t.ln() * toa_scale as f64) as f32;
                        o[0] = if tmp < i16::MAX as f32 {
                            c_short(tmp as f64)
                        } else {
                            i16::MAX
                        };
                    } else {
                        // radiance to reflectance
                        let (i, j) = (p / nx, p % nx);
                        let g = ji2p(l1.res, sun.res, sun.nx, i, j);
                        let tmp: f32 = if cal.rmul == cal.fill {
                            // old-style DN -> radiance -> reflectance conversion
                            rad * pi_dsun2 / (atc.e0[b] * sun_[g])
                        } else {
                            // new DN -> reflectance conversion
                            (cal.radd + cal.rmul * band[p] as f32) / sun_[g]
                        };
                        if tmp < f32::MIN_POSITIVE {
                            if is_cirrus {
                                o[0] = 0;
                            } else {
                                o[0] = nodata;
                                qai::set_off(&mut o[1], true);
                            }
                        } else {
                            // the C's `(short)(tmp * scale)` wraps when the value is out of range (very low sun);
                            // Zeit clamps to SHRT_MAX, the rule FORCE uses for the temperature
                            let v = tmp * toa_scale;
                            o[0] = if v >= i16::MAX as f32 {
                                i16::MAX
                            } else {
                                c_short(v as f64)
                            };
                        }
                    }
                }
            },
        );
        for (p, o) in out.iter().enumerate() {
            toa[b][p] = o[0];
            qai[p] = o[1];
        }
    }
    Ok(toa)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The band names of the original files of a Collection 2 MTL (the order of the file, with the bands FORCE ignores).
    fn bands(lid: i32) -> Vec<&'static str> {
        if lid >= 8 {
            vec!["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"]
        } else if lid == 7 {
            vec!["1", "2", "3", "4", "5", "6_VCID_1", "6_VCID_2", "7", "8"]
        } else {
            vec!["1", "2", "3", "4", "5", "6", "7"]
        }
    }

    fn is_thermal(lid: i32, b: &str) -> bool {
        if lid >= 8 {
            b == "10" || b == "11"
        } else {
            b.starts_with('6')
        }
    }

    /// A Collection 2 Level 1 MTL file as USGS writes it (the groups and the tags that matter, the file names listed twice,
    /// before and after `SPACECRAFT_ID`), with the values made up from the position of the band: `lmax` 100 + n, `lmin`
    /// -n, `qmax` 65535 (255 for 8 bit), `qmin` 1, `rmul` 2^-13, `radd` -0.25, `k1` 700 + n, `k2` 1300 + n.
    fn c2(lid: i32, nx: i32, ny: i32, thermal_constants: bool, category: &str) -> String {
        let bs = bands(lid);
        let qmax = if lid >= 8 { 65535 } else { 255 };
        let craft = format!("LANDSAT_{lid}");
        let prefix = format!(
            "L{}0{lid}_L1TP_190023_20260809_20260816_02_{category}",
            if lid >= 8 { "C" } else { "E" }
        );
        let mut s = String::new();
        s += "GROUP = LANDSAT_METADATA_FILE\n  GROUP = PRODUCT_CONTENTS\n    ORIGIN = \"Image courtesy of the U.S. Geological Survey\"\n";
        s += &format!("    LANDSAT_PRODUCT_ID = \"{prefix}\"\n    PROCESSING_LEVEL = \"L1TP\"\n    COLLECTION_NUMBER = 02\n    COLLECTION_CATEGORY = \"T1\"\n    OUTPUT_FORMAT = \"GEOTIFF\"\n");
        for b in &bs {
            s += &format!("    FILE_NAME_BAND_{b} = \"WRONG_{b}.TIF\"\n");
        }
        s += "    FILE_NAME_ANGLE_COEFFICIENT = \"x_ANG.txt\"\n    DATA_TYPE_BAND_1 = \"UINT16\"\n  END_GROUP = PRODUCT_CONTENTS\n";
        s += &format!(
            "  GROUP = IMAGE_ATTRIBUTES\n    SPACECRAFT_ID = \"{craft}\"\n    SENSOR_ID = \"OLI_TIRS\"\n    WRS_TYPE = 2\n    WRS_PATH = 190\n    WRS_ROW = 23\n    DATE_ACQUIRED = 2026-08-09\n    SCENE_CENTER_TIME = \"09:43:40.4089500Z\"\n    CLOUD_COVER = 1.90\n  END_GROUP = IMAGE_ATTRIBUTES\n"
        );
        s += &format!(
            "  GROUP = PROJECTION_ATTRIBUTES\n    MAP_PROJECTION = \"UTM\"\n    GRID_CELL_SIZE_PANCHROMATIC = 15.00\n    GRID_CELL_SIZE_REFLECTIVE = 30.00\n    REFLECTIVE_LINES = {ny}\n    REFLECTIVE_SAMPLES = {nx}\n    CORNER_UL_PROJECTION_X_PRODUCT = 185700.000\n    CORNER_UL_PROJECTION_Y_PRODUCT = 6010200.000\n    CORNER_UR_PROJECTION_X_PRODUCT = 429900.000\n  END_GROUP = PROJECTION_ATTRIBUTES\n"
        );
        s += &format!("  GROUP = LEVEL1_PROCESSING_RECORD\n    PROCESSING_LEVEL = \"L1TP\"\n    COLLECTION_CATEGORY = \"{category}\"\n    OUTPUT_FORMAT = \"GEOTIFF\"\n");
        for b in &bs {
            s += &format!("    FILE_NAME_BAND_{b} = \"{prefix}_B{b}.TIF\"\n");
        }
        s += "  END_GROUP = LEVEL1_PROCESSING_RECORD\n  GROUP = LEVEL1_MIN_MAX_RADIANCE\n";
        for (n, b) in bs.iter().enumerate() {
            s += &format!(
                "    RADIANCE_MAXIMUM_BAND_{b} = {}.5\n    RADIANCE_MINIMUM_BAND_{b} = -{n}.25\n",
                100 + n
            );
        }
        s += "  END_GROUP = LEVEL1_MIN_MAX_RADIANCE\n  GROUP = LEVEL1_MIN_MAX_REFLECTANCE\n";
        for b in bs.iter().filter(|b| !is_thermal(lid, b)) {
            s += &format!("    REFLECTANCE_MAXIMUM_BAND_{b} = 1.210700\n    REFLECTANCE_MINIMUM_BAND_{b} = -0.099\n");
        }
        s += "  END_GROUP = LEVEL1_MIN_MAX_REFLECTANCE\n  GROUP = LEVEL1_MIN_MAX_PIXEL_VALUE\n";
        for b in &bs {
            s += &format!("    QUANTIZE_CAL_MAX_BAND_{b} = {qmax}\n    QUANTIZE_CAL_MIN_BAND_{b} = 1\n");
        }
        s += "  END_GROUP = LEVEL1_MIN_MAX_PIXEL_VALUE\n  GROUP = LEVEL1_RADIOMETRIC_RESCALING\n";
        for b in &bs {
            s += &format!("    RADIANCE_MULT_BAND_{b} = 1.2216E-02\n");
        }
        for b in &bs {
            s += &format!("    RADIANCE_ADD_BAND_{b} = -61.07758\n");
        }
        for b in bs.iter().filter(|b| !is_thermal(lid, b)) {
            s += &format!("    REFLECTANCE_MULT_BAND_{b} = 0.0001220703125\n");
        }
        for b in bs.iter().filter(|b| !is_thermal(lid, b)) {
            s += &format!("    REFLECTANCE_ADD_BAND_{b} = -0.250000\n");
        }
        s += "  END_GROUP = LEVEL1_RADIOMETRIC_RESCALING\n";
        if thermal_constants {
            s += "  GROUP = LEVEL1_THERMAL_CONSTANTS\n";
            for (n, b) in bs.iter().enumerate().filter(|(_, b)| is_thermal(lid, b)) {
                s += &format!(
                    "    K1_CONSTANT_BAND_{b} = {}.5\n    K2_CONSTANT_BAND_{b} = {}.25\n",
                    700 + n,
                    1300 + n
                );
            }
            s += "  END_GROUP = LEVEL1_THERMAL_CONSTANTS\n";
        }
        s += "  GROUP = LEVEL1_PROJECTION_PARAMETERS\n    MAP_PROJECTION = \"UTM\"\n    UTM_ZONE = 34\n  END_GROUP = LEVEL1_PROJECTION_PARAMETERS\nEND_GROUP = LANDSAT_METADATA_FILE\nEND\n";
        s
    }

    fn parse(s: &str) -> LandsatL1 {
        parse_metadata(s.as_bytes(), "/data/scene", 3).unwrap()
    }

    fn fails(s: &str, max_tier: i32) -> String {
        parse_metadata(s.as_bytes(), "/d", max_tier).unwrap_err().to_string()
    }

    #[test]
    fn collection_2_oli_gives_the_nine_bands() {
        let l = parse(&c2(8, 8141, 8221, true, "T1"));
        assert_eq!(
            (l.lid, l.sensor.as_str(), l.dtype, l.sat, l.nb, l.b_temp),
            (8, "LND08", 16, 65535, 9, 8)
        );
        // a Collection 2 T1 file is tier 1 (the C leaves it at the fill value)
        assert_eq!(l.tier, 1);
        assert_eq!(
            l.domains,
            [
                "ULTRABLUE",
                "BLUE",
                "GREEN",
                "RED",
                "NIR",
                "CIRRUS",
                "SWIR1",
                "SWIR2",
                "TEMP"
            ]
        );
        assert_eq!(l.orig_band, ["1", "2", "3", "4", "5", "9", "6", "7", "10"]);
        assert_eq!(l.b_cirrus, Some(5));
        for b in 0..9 {
            assert_eq!(l.meta.cal[b].rsr_band, radtran::RSR_START_LND08 + b);
        }
        // the file names are the second ones (after SPACECRAFT_ID); the first list did nothing
        assert_eq!(
            l.fname[0],
            "/data/scene/LC08_L1TP_190023_20260809_20260816_02_T1_B1.TIF"
        );
        assert_eq!(
            l.fname[5],
            "/data/scene/LC08_L1TP_190023_20260809_20260816_02_T1_B9.TIF"
        );
        assert_eq!(
            l.fname[8],
            "/data/scene/LC08_L1TP_190023_20260809_20260816_02_T1_B10.TIF"
        );
        // the calibration of the band 9 (cirrus) is at position 8 of the file, band 10 (TEMP) at 9 (band 11 is ignored)
        let c = l.meta.cal[5];
        assert_eq!((c.lmax, c.lmin, c.qmax, c.qmin), (108.5, -8.25, 65535.0, 1.0));
        assert_eq!((c.rmul, c.radd), (1.0 / 8192.0, -0.25));
        let t = l.meta.cal[8];
        assert_eq!((t.lmax, t.lmin, t.k1, t.k2), (109.5, -9.25, 709.5, 1309.25));
        assert_eq!((t.rmul, t.radd), (FILL, FILL));
        assert_eq!(
            (l.ncols, l.nrows, l.res, l.ulx, l.uly),
            (8141, 8221, 30.0, 185685.0, 6010215.0)
        );
        assert_eq!(l.refsys_id, "190023");
        assert_eq!(
            l.date,
            Date {
                year: 2026,
                month: 8,
                day: 9,
                doy: 221,
                hh: 9,
                mm: 43,
                ss: 40,
                tz: 0
            }
        );
        // Landsat 9 has the same bands, the same RSR as 8
        let l9 = parse(&c2(9, 100, 100, true, "T1"));
        assert_eq!(
            (l9.sensor.as_str(), l9.nb, l9.meta.cal[0].rsr_band),
            ("LND09", 9, radtran::RSR_START_LND09)
        );
        // the DN brick for the atmospheric correction
        let dn = l.dn();
        assert_eq!((dn.nx, dn.ny, dn.res, dn.wavelength.len()), (8141, 8221, 30.0, 9));
        assert_eq!(dn.wavelength[8], 11.0);
        assert!((dn.wavelength[3] - 0.655).abs() < 0.01, "{}", dn.wavelength[3]);
        assert_eq!(dn.domain[5], "CIRRUS");
    }

    #[test]
    fn collection_2_tm_and_etm_plus() {
        let l = parse(&c2(5, 100, 80, true, "T1"));
        assert_eq!(
            (l.sensor.as_str(), l.dtype, l.sat, l.nb, l.b_temp, l.b_cirrus),
            ("LND05", 8, 255, 7, 6, None)
        );
        assert_eq!(l.domains, ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2", "TEMP"]);
        assert_eq!(l.orig_band, ["1", "2", "3", "4", "5", "7", "6"]);
        assert_eq!(l.meta.cal[0].rsr_band, radtran::RSR_START_LND05);
        // the file of the band 7 is the 6th band of the sensor; the thermal band is the file with 6
        assert!(l.fname[5].ends_with("_B7.TIF") && l.fname[6].ends_with("_B6.TIF"));
        // band 7 is at position 6 of the file, band 6 at 5
        assert_eq!(l.meta.cal[5].lmax, 106.5);
        assert_eq!(
            (l.meta.cal[6].lmax, l.meta.cal[6].k1, l.meta.cal[6].k2),
            (105.5, 705.5, 1305.25)
        );
        assert_eq!((l.meta.cal[0].qmax, l.meta.cal[0].qmin), (255.0, 1.0));
        // Landsat 4 has its own start of the RSR table
        assert_eq!(
            parse(&c2(4, 100, 80, true, "T1")).meta.cal[0].rsr_band,
            radtran::RSR_START_LND04
        );

        // ETM+: the thermal band is the VCID_1 one of 6; VCID_2 and the panchromatic band 8 are ignored
        let e = parse(&c2(7, 100, 80, true, "T1"));
        assert_eq!((e.sensor.as_str(), e.nb, e.orig_band[6]), ("LND07", 7, "6"));
        assert!(e.fname[6].ends_with("_B6_VCID_1.TIF"), "{}", e.fname[6]);
        assert_eq!(
            (e.meta.cal[6].lmax, e.meta.cal[6].k1, e.meta.cal[6].k2),
            (105.5, 705.5, 1305.25)
        );
        assert_eq!(e.meta.cal[5].lmax, 107.5); // band 7 is the 8th of the file
        assert_eq!(e.meta.cal[0].rsr_band, radtran::RSR_START_LND07);

        // the default constants of the thermal band when the file has none
        for (lid, k1, k2) in [(7, 666.09f32, 1282.71f32), (5, 607.76, 1260.56), (4, 671.62, 1284.30)] {
            let d = parse(&c2(lid, 100, 80, false, "T1"));
            assert_eq!((d.meta.cal[6].k1, d.meta.cal[6].k2), (k1, k2), "lid {lid}");
        }
        // and for OLI/TIRS there is no default
        assert!(fails(&c2(8, 100, 80, false, "T1"), 3).contains("k1"));
    }

    #[test]
    fn collection_1_and_old_tags() {
        // the pre-collection names (BAND1_FILE_NAME, LMAX_BAND1, QCALMAX_BAND1, ...), no reflectance coefficients
        let mut s = String::from("GROUP = L1_METADATA_FILE\n  GROUP = METADATA_FILE_INFO\n    METADATA_FILE_NAME = \"LT50.MTL.txt\"\n  END_GROUP = METADATA_FILE_INFO\n  GROUP = PRODUCT_METADATA\n    PRODUCT_TYPE = \"L1T\"\n    SPACECRAFT_ID = \"Landsat5\"\n    STARTING_ROW = 71\n    WRS_PATH = 221\n    ACQUISITION_DATE = 2010-05-04\n    SCENE_CENTER_SCAN_TIME = \"15:18:07.5Z\"\n    PRODUCT_UL_CORNER_MAPX = 500015.000\n    PRODUCT_UL_CORNER_MAPY = 7000000.000\n    PRODUCT_SAMPLES_REF = 7000\n    PRODUCT_LINES_REF = 6000\n    GRID_CELL_SIZE_REF = 30.000\n");
        for (b, f) in [("1", 1), ("2", 2), ("3", 3), ("4", 4), ("5", 5), ("6", 6), ("7", 7)] {
            s += &format!("    BAND{b}_FILE_NAME = \"LT5_B{f}.TIF\"\n");
        }
        s += "  END_GROUP = PRODUCT_METADATA\n  GROUP = MIN_MAX_RADIANCE\n";
        for b in ["1", "2", "3", "4", "5", "6", "7"] {
            s += &format!("    LMAX_BAND{b} = 200.{b}\n    LMIN_BAND{b} = -1.5\n");
        }
        s += "  END_GROUP = MIN_MAX_RADIANCE\n  GROUP = MIN_MAX_PIXEL_VALUE\n";
        for b in ["1", "2", "3", "4", "5", "6", "7"] {
            s += &format!("    QCALMAX_BAND{b} = 255.0\n    QCALMIN_BAND{b} = 1.0\n");
        }
        s += "  END_GROUP = MIN_MAX_PIXEL_VALUE\nEND_GROUP = L1_METADATA_FILE\n";
        // after the END_GROUP line nothing is read
        let tail = "  K1_CONSTANT_BAND_6 = 1.0\nEND\n";
        // the old file has no REFLECTANCE_MULT/ADD: check_metadata refuses it (the old style branch of convert_level1 is
        // unreachable from a file), with the message about the multiplier
        assert!(fails(&format!("{s}{tail}"), 3).contains("reflectance scale factor (x)"));
        // with the coefficients of the later files it is read
        let coef: String = ["1", "2", "3", "4", "5", "7"]
            .iter()
            .map(|b| format!("    REFLECTANCE_MULT_BAND_{b} = 0.5\n    REFLECTANCE_ADD_BAND_{b} = -0.25\n"))
            .collect();
        let with = s.replace(
            "  GROUP = MIN_MAX_RADIANCE\n",
            &format!("  GROUP = RADIOMETRIC_RESCALING\n{coef}  GROUP = MIN_MAX_RADIANCE\n"),
        );
        let l = parse(&format!("{with}{tail}"));
        assert_eq!((l.tier, l.refsys_id.as_str(), l.nb), (1, "221071", 7));
        assert_eq!(l.fname[6], "/data/scene/LT5_B6.TIF");
        assert_eq!(l.fname[5], "/data/scene/LT5_B7.TIF");
        assert_eq!(
            (l.meta.cal[0].lmax, l.meta.cal[0].lmin, l.meta.cal[0].qmax),
            (200.1, -1.5, 255.0)
        );
        assert_eq!((l.meta.cal[0].rmul, l.meta.cal[0].radd), (0.5, -0.25));
        // K1 after the end of the file is not read: the default of Landsat 5
        assert_eq!(l.meta.cal[6].k1, 607.76f32);
        assert_eq!((l.ncols, l.nrows, l.ulx, l.uly), (7000, 6000, 500_000.0, 7_000_015.0));
        assert_eq!((l.date.year, l.date.month, l.date.day, l.date.doy), (2010, 5, 4, 124));
        assert_eq!((l.date.hh, l.date.mm, l.date.ss), (15, 18, 7));
        // a geometric correction other than L1T is tier 2
        let g = with.replace("\"L1T\"", "\"L1G\"");
        assert_eq!(parse(&format!("{g}{tail}")).tier, 2);
        // L1TP of Collection 1 is tier 1 too (DATA_TYPE)
        assert_eq!(
            parse(&format!(
                "{}{tail}",
                with.replace("PRODUCT_TYPE = \"L1T\"", "DATA_TYPE = \"L1TP\"")
            ))
            .tier,
            1
        );
    }

    #[test]
    fn the_checks_of_the_c() {
        let ok = c2(8, 100, 80, true, "T1");
        // tier: T2 is 2 and RT is 3, refused above the accepted tier
        let t2 = c2(8, 100, 80, true, "T2");
        assert_eq!(parse_metadata(t2.as_bytes(), "d", 2).unwrap().tier, 2);
        assert_eq!(
            parse_metadata(t2.as_bytes(), "d", 1).unwrap_err(),
            LandsatL1Error::Tier { tier: 2, max_tier: 1 }
        );
        assert_eq!(
            parse_metadata(c2(8, 100, 80, true, "RT").as_bytes(), "d", 3)
                .unwrap()
                .tier,
            3
        );
        assert!(parse_metadata(c2(8, 100, 80, true, "RT").as_bytes(), "d", 2).is_err());
        // the missing constants
        assert!(fails(
            &ok.replace("QUANTIZE_CAL_MAX_BAND_3 =", "XQUANTIZE_CAL_MAX_BAND_3 ="),
            3
        )
        .contains("Qcalmax"));
        assert!(fails(&ok.replace("QUANTIZE_CAL_MIN_BAND_4 =", "X ="), 3).contains("Qcalmin"));
        assert!(fails(&ok.replace("RADIANCE_MAXIMUM_BAND_5 =", "X ="), 3).contains("Lmax"));
        assert!(fails(&ok.replace("REFLECTANCE_MULT_BAND_2 =", "X ="), 3).contains("(x)"));
        assert!(fails(&ok.replace("REFLECTANCE_ADD_BAND_7 =", "X ="), 3).contains("(+)"));
        assert!(fails(&ok.replace("K2_CONSTANT_BAND_10 =", "X ="), 3).contains("k2"));
        // the C checks lmax twice and never lmin; Zeit refuses a missing Lmin
        assert!(fails(&ok.replace("RADIANCE_MINIMUM_BAND_3 =", "X ="), 3).contains("Lmin"));
        // no file name after SPACECRAFT_ID (only the list before it, which does nothing)
        let first_list_only = {
            let i = ok.find("  GROUP = LEVEL1_PROCESSING_RECORD").unwrap();
            let j = ok.find("  GROUP = LEVEL1_MIN_MAX_RADIANCE").unwrap();
            format!("{}{}", &ok[..i], &ok[j..])
        };
        assert!(fails(&first_list_only, 3).contains("fname"));
        // an unknown spacecraft, no spacecraft, a short date
        assert!(fails(&ok.replace("LANDSAT_8", "LANDSAT_6"), 3).contains("unknown satellite"));
        assert!(fails(&ok.replace("SPACECRAFT_ID", "X"), 3).contains("SPACECRAFT_ID"));
        assert!(fails(&ok.replace("2026-08-09", "2026-08"), 3).contains("value was expected"));
        // a tag that needs a value as the last word of the file (the C reads a NULL)
        assert!(fails(&format!("{ok}WRS_ROW"), 3).contains("value was expected"));
        // a file that does not say the size of the image
        assert!(fails(&ok.replace("REFLECTIVE_LINES", "X"), 3).contains("size"));
    }

    #[test]
    fn the_words_and_pairs_of_the_c() {
        // separators are space = " :, a newline is part of the last word
        assert_eq!(words(b"  A = \"b:c d\"\n"), vec![&b"A"[..], b"b", b"c", b"d", b"\n"]);
        // every neighbouring pair is a (tag, value): a tag can be the value of the pair before it
        let mut s = c2(8, 100, 80, true, "T1");
        s = s.replace("    WRS_PATH = 190\n", "    XXX = WRS_PATH = 77\n");
        assert_eq!(parse(&s).refsys_id, "077023");
        // fgets: a line of more than 1023 bytes is read in pieces, the second piece is a line of its own
        let long = format!("    {} WRS_PATH = 66\n", "X".repeat(1019));
        let s2 = c2(8, 100, 80, true, "T1").replace("    WRS_PATH = 190\n", &long);
        // 4 + 1019 = 1023 bytes in the first piece: the second starts with " WRS_PATH = 66"
        assert_eq!(parse(&s2).refsys_id, "066023");
        // a time with the colons as separators; the date's rest of the line is not read
        let s3 = c2(8, 100, 80, true, "T1").replace("2026-08-09", "2026-08-09 WRS_ROW = 99");
        assert_eq!(parse(&s3).refsys_id, "190023");
        // a repeated tag: the first value of a constant wins
        let s4 = c2(8, 100, 80, true, "T1").replace(
            "  END_GROUP = LEVEL1_MIN_MAX_RADIANCE\n",
            "    RADIANCE_MAXIMUM_BAND_1 = 5.0\n  END_GROUP = LEVEL1_MIN_MAX_RADIANCE\n",
        );
        assert_eq!(parse(&s4).meta.cal[0].lmax, 100.5);
        // CRLF line ends do not change anything
        let crlf = c2(8, 100, 80, true, "T1").replace('\n', "\r\n");
        let l = parse(&crlf);
        assert_eq!(
            (l.refsys_id.as_str(), l.date.day, l.meta.cal[0].qmin, l.ncols),
            ("190023", 9, 1.0, 100)
        );
    }

    /// A 6 x 5 scene of nb bands of Landsat `lid`, the DN `v` everywhere.
    fn scene(lid: i32, nx: i32, ny: i32, v: u16) -> (LandsatL1, Vec<Vec<u16>>) {
        let l = parse(&c2(lid, nx, ny, true, "T1"));
        let bands = vec![vec![v; (nx * ny) as usize]; l.nb];
        (l, bands)
    }

    fn views(b: &[Vec<u16>]) -> Vec<&[u16]> {
        b.iter().map(|x| x.as_slice()).collect()
    }

    #[test]
    fn the_quality_bits_of_the_digital_numbers() {
        let (l, mut bands) = scene(8, 6, 5, 1500);
        // off: a band (not the cirrus one, 5) that is 0
        bands[0][7] = 0;
        bands[5][8] = 0; // cirrus may be 0
        bands[3][9] = 65535; // saturated
        bands[8][10] = 65535; // the thermal band is not tested for saturation
        bands[2][11] = 0; // off before the saturated band 3
        bands[3][11] = 65535;
        bands[3][12] = 65535; // saturated, then a 0 that is not looked at
        bands[6][12] = 0;
        bands[8][13] = 0; // off by the thermal band
        let qai = bounds_level1(&l, &views(&bands), false, true).unwrap();
        let f: Vec<(bool, bool)> = qai.iter().map(|&q| (qai::off(q), qai::saturation(q))).collect();
        assert_eq!(f[7], (true, false));
        assert_eq!(f[8], (false, false));
        assert_eq!(f[9], (false, true));
        assert_eq!(f[10], (false, false));
        assert_eq!(f[11], (true, false));
        assert_eq!(f[12], (false, true));
        assert_eq!(f[13], (true, false));
        assert_eq!(f.iter().filter(|x| x.0 || x.1).count(), 5);
        // the buffer of the off flag: pixels (1,1) [7] and (2,1) [13]: with the circle of FORCE
        let buf = bounds_level1(&l, &views(&bands), true, true).unwrap();
        let off: Vec<usize> = (0..30).filter(|&p| qai::off(buf[p])).collect();
        assert!(off.contains(&7) && off.contains(&13) && off.contains(&1) && off.contains(&6) && off.contains(&8));
        assert!(off.len() > 5);
        // no thermal value: refused
        let (l2, mut b2) = scene(8, 6, 5, 1500);
        b2[8] = vec![0; 30];
        assert_eq!(
            bounds_level1(&l2, &views(&b2), false, true).unwrap_err(),
            LandsatL1Error::ZeroTemperature
        );
        // a thermal band that is reached only by saturated pixels counts for nothing either
        let (l3, mut b3) = scene(8, 6, 5, 1500);
        b3[0] = vec![65535; 30];
        assert_eq!(
            bounds_level1(&l3, &views(&b3), false, true).unwrap_err(),
            LandsatL1Error::ZeroTemperature
        );
        // a wrong number of bands
        assert!(matches!(
            bounds_level1(&l, &views(&bands)[..8], false, true),
            Err(LandsatL1Error::Shape(_))
        ));
    }

    #[test]
    fn impulse_noise_of_the_8_bit_sensors() {
        // Landsat 5, 5 x 5 pixels, all DN 100 but a red pixel of 200 in the centre
        let (l, mut bands) = scene(5, 5, 5, 100);
        bands[2][12] = 200;
        let q = bounds_level1(&l, &views(&bands), false, true).unwrap();
        // the scan goes row by row and the QAI changes on the way: (1,1), (1,2), (1,3) and (2,1) have the spike in their
        // neighbourhood (the sd of red is 33 to 35, the others 0): off, and no longer counted by the next ones; the spike
        // itself is then off (its sd is 44.7 with the 4 pixels around it that are left); the pixels (2,3), (3,1), (3,2) and
        // (3,3) see 100 everywhere (the spike is off and left out): kept. Without the change in place all nine would be off.
        let off: Vec<usize> = (0..25).filter(|&p| qai::off(q[p])).collect();
        assert_eq!(off, vec![6, 7, 8, 11, 12]);
        // not asked for
        let q = bounds_level1(&l, &views(&bands), false, false).unwrap();
        assert!(q.iter().all(|&x| !qai::off(x)));
        // 16 bit data have none
        let (l8, mut b8) = scene(8, 5, 5, 100);
        b8[3][12] = 200;
        assert!(bounds_level1(&l8, &views(&b8), false, true)
            .unwrap()
            .iter()
            .all(|&x| !qai::off(x)));
        // a spike on the border is in the neighbourhood of the interior pixels next to it, not itself tested
        let (l, mut bands) = scene(5, 5, 5, 100);
        bands[2][0] = 200;
        let off: Vec<usize> = bounds_level1(&l, &views(&bands), false, true)
            .unwrap()
            .iter()
            .enumerate()
            .filter(|(_, &x)| qai::off(x))
            .map(|(p, _)| p)
            .collect();
        assert_eq!(off, vec![6]);
        // the standard deviation by recurrence: 8 x 100 and 200
        let (mut m, mut v) = (100.0, 0.0);
        for k in 2..=9 {
            var_recurrence(if k == 9 { 200.0 } else { 100.0 }, &mut m, &mut v, k as f64);
        }
        assert!((standdev(v, 9.0) - 33.333333).abs() < 1e-5);
    }

    #[test]
    fn the_second_largest_sd_is_the_true_second_largest() {
        // [10, 40, 30]: the C gives a second largest of 10 (40 - 10 > 15, flagged); the true one is 30 (difference 10)
        assert!(!impulse_noise([10.0, 40.0, 30.0]));
        assert!(!impulse_noise([30.0, 40.0, 10.0]));
        assert!(!impulse_noise([40.0, 30.0, 10.0]));
        assert!(impulse_noise([10.0, 40.0, 20.0]));
        assert!(impulse_noise([40.0, 10.0, 20.0]));
        assert!(impulse_noise([40.0, 20.0, 10.0]));
        assert!(!impulse_noise([40.0, 40.0, 0.0]));
        assert!(!impulse_noise([5.0, 5.0, 5.0]));
        assert!(impulse_noise([0.0, 0.0, 16.0]));
        assert!(!impulse_noise([0.0, 0.0, 15.0]));
        // NaN (a neighbourhood of one pixel): never
        assert!(!impulse_noise([f64::NAN, f64::NAN, f64::NAN]));
    }

    #[test]
    fn the_tier_of_collection_2_t1_is_1_and_the_category_wins() {
        for (cat, tier) in [("T1", 1), ("T2", 2), ("RT", 3)] {
            assert_eq!(parse(&c2(8, 100, 80, true, cat)).tier, tier, "{cat}");
        }
        // Collection 1: PRODUCT_TYPE says L1T (tier 1), the category T2 wins wherever it is
        let c1 =
            c2(8, 100, 80, true, "T2").replace("    PROCESSING_LEVEL = \"L1TP\"\n", "    PRODUCT_TYPE = \"L1T\"\n");
        assert!(c1.contains("PRODUCT_TYPE"));
        assert_eq!(parse(&c1).tier, 2);
        let after = c1.replace("    PRODUCT_TYPE = \"L1T\"\n", "");
        let after = after.replace(
            "  END_GROUP = LEVEL1_PROCESSING_RECORD\n",
            "    PRODUCT_TYPE = \"L1T\"\n  END_GROUP = LEVEL1_PROCESSING_RECORD\n",
        );
        assert_eq!(parse(&after).tier, 2);
        // no category at all: the product type alone
        let none = c1
            .replace("COLLECTION_CATEGORY", "X")
            .replace("    PRODUCT_TYPE = \"L1T\"\n", "    PRODUCT_TYPE = \"L1G\"\n");
        assert_eq!(parse(&none).tier, 2);
    }

    #[test]
    fn a_reflectance_that_does_not_fit_a_short_is_the_largest_short() {
        // OLI, DN 8192: (-0.25 + 1) / cz; cz = 0.2 -> 3.75 -> 37500 (the C wraps it); cz = 0.5 -> 15000 (in range, kept)
        let (l, bands) = scene(8, 4, 3, 8192);
        for (cz, want) in [(0.2f32, i16::MAX), (0.1, i16::MAX), (0.5, 15000)] {
            let mut qai = bounds_level1(&l, &views(&bands), false, true).unwrap();
            let toa = convert_level1(&l, &views(&bands), &mut qai, &atc_for(&l, cz), 1).unwrap();
            assert_eq!(toa[3][0], want, "cz {cz}");
        }
        // just below the limit: truncation as before
        let cz = 0.23f32;
        let t: f32 = (-0.25f32 + (1.0f32 / 8192.0) * 8192.0) / cz;
        assert!(t * 10000.0 < 32767.0 && t * 10000.0 > 32000.0);
        let mut qai = bounds_level1(&l, &views(&bands), false, true).unwrap();
        let toa = convert_level1(&l, &views(&bands), &mut qai, &atc_for(&l, cz), 1).unwrap();
        assert_eq!(toa[3][0], (t * 10000.0) as i16);
    }

    #[test]
    fn the_sun_distance() {
        // perihelion early January, aphelion early July (about 0.983 and 1.017 AU)
        assert!((doy2dsun(1) - 0.98292).abs() < 1e-4, "{}", doy2dsun(1));
        assert!((doy2dsun(185) - 1.01714).abs() < 1e-4, "{}", doy2dsun(185));
        assert_eq!(doy2dsun(366), doy2dsun(365));
    }

    /// The atc of a scene with the cosine of the sun zenith `cz` in every coarse cell.
    fn atc_for(l: &LandsatL1, cz: f32) -> Atc {
        let mut atc = Atc::allocate(&l.dn(), &l.meta).unwrap();
        for v in atc.xy_sun.bands[C_ZEN].iter_mut() {
            *v = cz;
        }
        atc
    }

    #[test]
    fn the_toa_reflectance_and_the_temperature() {
        // OLI: the reflectance (radd + rmul * dn) / cos: (-0.25 + 2^-13 * 8192) / 0.5 = 1.5 -> 15000
        let (l, mut bands) = scene(8, 4, 3, 8192);
        let atc = atc_for(&l, 0.5);
        let mut qai = bounds_level1(&l, &views(&bands), false, true).unwrap();
        let toa = convert_level1(&l, &views(&bands), &mut qai, &atc, 1).unwrap();
        for (b, t) in toa.iter().take(8).enumerate() {
            assert_eq!(t[0], 15000, "band {b}");
        }
        // the temperature: lmax 109.5, lmin -9.25, qmax 65535, qmin 1 -> rad = A * (8192 - 1) - 9.25 (float), then
        // k2 / ln(k1 / rad + 1) * 100
        let a = (109.5f32 + 9.25) / (65535.0f32 - 1.0);
        let rad = a * (8192.0f32 - 1.0) + -9.25;
        let want = 1309.25f64 / (((709.5f32 / rad) + 1.0) as f64).ln() * 100.0;
        assert!(want > 0.0 && want < 32767.0);
        assert_eq!(toa[8][0], want as f32 as i16, "{want}");
        // a thermal band so cold the value does not fit a short: SHRT_MAX
        bands[8] = vec![40000; 12];
        let mut qai = bounds_level1(&l, &views(&bands), false, true).unwrap();
        let toa = convert_level1(&l, &views(&bands), &mut qai, &atc_for(&l, 0.5), 1).unwrap();
        assert_eq!(toa[8][0], i16::MAX);
        // the cos of 0.75: 0.75 / 0.75 = 1 -> 10000
        let (l, bands) = scene(8, 4, 3, 8192);
        let mut qai = bounds_level1(&l, &views(&bands), false, true).unwrap();
        let toa = convert_level1(&l, &views(&bands), &mut qai, &atc_for(&l, 0.75), 1).unwrap();
        assert_eq!(toa[3][5], 10000);
    }

    #[test]
    fn the_temperature_that_does_not_fit_is_the_largest_short() {
        // a made-up calibration: A = 1 (lmax 200 / qmax 200 - qmin 0), rad = dn, k1 = 300, k2 = 1000
        let (mut l, bands) = scene(8, 4, 3, 8192);
        l.meta.cal[8] = Cal {
            lmax: 200.0,
            lmin: 0.0,
            qmax: 200.0,
            qmin: 0.0,
            k1: 300.0,
            k2: 1000.0,
            ..l.meta.cal[8]
        };
        let mut b = bands.clone();
        b[8] = vec![100; 12];
        let mut qai = vec![0i16; 12];
        let atc = atc_for(&l, 0.5);
        // rad = 100: 1000 / ln(4) * 100 = 72134.75: SHRT_MAX
        let toa = convert_level1(&l, &views(&b), &mut qai, &atc, 1).unwrap();
        assert_eq!(toa[8][0], 32767);
        // k2 = 100: 7213.47 -> 7213
        l.meta.cal[8].k2 = 100.0;
        let toa = convert_level1(&l, &views(&b), &mut qai, &atc, 1).unwrap();
        assert_eq!(toa[8][0], 7213);
        // a negative radiance: ln of a negative number: NaN is not below SHRT_MAX, SHRT_MAX
        l.meta.cal[8].lmin = -500.0;
        let toa = convert_level1(&l, &views(&b), &mut qai, &atc, 1).unwrap();
        assert_eq!(toa[8][0], i16::MAX);
    }

    #[test]
    fn a_reflectance_of_zero_or_less_sets_the_pixel_off_for_the_later_bands() {
        let (l, mut bands) = scene(8, 4, 3, 8192);
        // pixel 1: DN 1 in the cirrus band 5: radd + rmul < 0: cirrus 0, the pixel is kept
        bands[5][1] = 1;
        // pixel 2: DN 1 in the blue band 1: nodata and off, so the bands after it see it: -9999, the earlier band 0 not
        bands[1][2] = 1;
        let atc = atc_for(&l, 0.5);
        let mut qai = bounds_level1(&l, &views(&bands), false, true).unwrap();
        assert!(!qai::off(qai[2]));
        let toa = convert_level1(&l, &views(&bands), &mut qai, &atc, 1).unwrap();
        assert_eq!((toa[5][1], qai::off(qai[1])), (0, false));
        assert_eq!(toa[0][1], 15000);
        assert_eq!(toa[7][1], 15000);
        assert_eq!(
            (toa[0][2], toa[1][2], toa[2][2], toa[5][2], toa[8][2]),
            (15000, -9999, -9999, -9999, -9999)
        );
        assert!(qai::off(qai[2]));
        assert!(!qai::off(qai[0]));
    }

    #[test]
    fn the_old_style_conversion_uses_the_sun_distance_and_the_solar_irradiance() {
        let (mut l, bands) = scene(8, 4, 3, 8192);
        for c in l.meta.cal.iter_mut() {
            c.rmul = FILL;
        }
        let atc = atc_for(&l, 0.5);
        let mut qai = vec![0i16; 12];
        let toa = convert_level1(&l, &views(&bands), &mut qai, &atc, 1).unwrap();
        let (c, b) = (l.meta.cal[1], 1usize);
        let a: f32 = (c.lmax - c.lmin) / (c.qmax - c.qmin);
        let rad: f32 = a * (8192.0 - c.qmin) + c.lmin;
        let dsun = doy2dsun(221);
        let pd2: f32 = (std::f64::consts::PI * dsun as f64 * dsun as f64) as f32;
        let tmp: f32 = rad * pd2 / (atc.e0[b] * 0.5);
        assert!(tmp > 0.0);
        assert_eq!(toa[b][0], c_short((tmp * 10000.0) as f64));
    }

    #[test]
    fn the_result_does_not_depend_on_the_threads() {
        let (nx, ny) = (120, 90);
        let l = parse(&c2(8, nx, ny, true, "T1"));
        let nc = (nx * ny) as usize;
        let bands: Vec<Vec<u16>> = (0..9)
            .map(|b| {
                (0..nc)
                    .map(|p| (((p * 7 + b * 131) % 2000) + if (p + b) % 97 == 0 { 0 } else { 3000 }) as u16)
                    .collect()
            })
            .collect();
        let atc = atc_for(&l, 0.6);
        let mut q1 = bounds_level1(&l, &views(&bands), true, true).unwrap();
        let mut q2 = q1.clone();
        let t1 = convert_level1(&l, &views(&bands), &mut q1, &atc, 1).unwrap();
        let t2 = convert_level1(&l, &views(&bands), &mut q2, &atc, 3).unwrap();
        assert_eq!(t1, t2);
        assert_eq!(q1, q2);
        assert!(q1.iter().any(|&q| qai::off(q)));
    }
}
