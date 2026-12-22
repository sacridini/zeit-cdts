//! The cirrus flag of the QAI (cloud state 3) for the sensors with a cirrus band (Sentinel-2, Landsat 8 and 9).
//!
//! The rule was obtained by comparing the outputs of FORCE's `force-l2ps` with its inputs (a black box), not from FORCE's
//! source code, which is not read for it (`benchmarks/vs_originals/level2_cirrus.py` checks it).

use crate::atc::DemStats;
use crate::fmask::run::buffer_radius_px;
use crate::gas::Toa;
use crate::parallax;
use crate::qai;

/// Flags the cirrus cloud in `qai` from the cirrus band of `toa` (reflectance times 10000); a TOA without that band changes
/// nothing.
///
/// A pixel is detected if it is not off nor snow (the snow bit of `qai`, with its buffer) and its reflectance `c` is above 100 and above `70 + 70 z^2`, `z` in km being the
/// middle of its elevation class (`dem_bin * step + min + step / 2`, the binned DEM and its statistics of
/// [`crate::topo::compile_topography`]). The snow only counts before the buffer. With a `buffer_m` of at least one pixel the detected pixels are dilated (FORCE's
/// `CIRRUS_BUFFER`, the midpoint circle that loses the pixels closer to the edge than the radius). The cloud state becomes
/// 3 only where the pixel is not off and has no cloud yet: the confident cloud and its ring stay. The shadow, snow and water
/// bits are not changed.
pub fn detect_cirrus(toa: &Toa, dem_bin: &[u8], dem: &DemStats, buffer_m: f64, qai: &mut [i16], n_jobs: i32) {
    let Some(b) = toa.find_domain("CIRRUS") else { return };
    let (nx, ny) = (toa.grid.nx, toa.grid.ny);
    let mut found: Vec<bool> = toa.bands[b]
        .iter()
        .zip(dem_bin)
        .zip(qai.iter())
        .map(|((&c, &bin), &q)| {
            let z = bin as f32 * dem.step + dem.min + dem.step / 2.0;
            !qai::off(q) && !qai::snow(q) && c > 100 && c as f32 > 70.0 + 70.0 * z * z
        })
        .collect();
    let r = buffer_radius_px(buffer_m, toa.grid.res);
    if r > 0 {
        found = parallax::buffer(&found, nx, ny, r, true, n_jobs);
    }
    for (q, f) in qai.iter_mut().zip(found) {
        if f && !qai::off(*q) && qai::cloud(*q) == 0 {
            *q |= 3 << qai::BIT_CLD;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gas::SceneGrid;

    /// A TOA of `n x n` pixels of 10 m with the cirrus band `c`.
    fn toa(n: usize, c: Vec<i16>) -> Toa {
        Toa { grid: SceneGrid { nx: n, ny: n, res: 10.0 }, bands: vec![vec![0; n * n], c], domain: vec!["RED".into(), "CIRRUS".into()] }
    }

    /// Classes of 10 m from sea level: the middle of the class 100 is 1.005 km.
    const DEM: DemStats = DemStats { avg: 0.0, min: 0.0, max: 2.55, step: 0.01, cnum: 255 };
    const FLAT: DemStats = DemStats { avg: 0.0, min: 0.0, max: 0.001, step: 0.001 / 255.0, cnum: 255 };

    #[test]
    fn snow_is_not_cirrus_but_the_buffer_can_cover_it() {
        let n = 9;
        let t = toa(n, vec![500; n * n]);
        let snow = 1i16 << qai::BIT_SNW;
        let mut q = vec![snow; n * n];
        q[4 * n + 4] = 0;
        let mut plain = q.clone();
        detect_cirrus(&t, &[0; 81], &FLAT, 0.0, &mut plain, 1);
        assert_eq!(states(&plain).iter().filter(|&&s| s == 3).count(), 1);
        detect_cirrus(&t, &[0; 81], &FLAT, 10.0, &mut q, 1);
        assert_eq!((qai::cloud(q[4 * n + 5]), q[4 * n + 5] & snow), (3, snow));
        assert_eq!(qai::cloud(q[0]), 0);
    }

    fn states(q: &[i16]) -> Vec<i8> {
        q.iter().map(|&v| qai::cloud(v)).collect()
    }

    #[test]
    fn the_threshold_is_above_100_and_above_the_altitude_curve() {
        let t = toa(3, vec![100, 101, -9999, 141, 142, 0, 3000, 100, 101]);
        let mut q = vec![0i16; 9];
        detect_cirrus(&t, &[0; 9], &FLAT, 0.0, &mut q, 1);
        assert_eq!(states(&q), [0, 3, 0, 3, 3, 0, 3, 0, 3]);
        // at z = 1.005 km the threshold is 140.70: 141 is above, 101 is not
        let mut q = vec![0i16; 9];
        detect_cirrus(&t, &[100; 9], &DEM, 0.0, &mut q, 1);
        assert_eq!(states(&q), [0, 0, 0, 3, 3, 0, 3, 0, 0]);
        // the altitude is that of the middle of the class: 0.005 km in the class 0, below the floor of 100
        let mut q = vec![0i16; 9];
        detect_cirrus(&t, &[0; 9], &DEM, 0.0, &mut q, 1);
        assert_eq!(states(&q), [0, 3, 0, 3, 3, 0, 3, 0, 3]);
    }

    #[test]
    fn the_cloud_and_its_ring_win_and_off_pixels_and_the_other_bits_stay() {
        let t = toa(3, vec![500; 9]);
        let mut q = vec![0i16; 9];
        q[0] = 1; // off
        q[1] = 1 << 1; // ring
        q[2] = 2 << 1; // confident
        q[3] = 1 << 3; // shadow
        q[4] = 1 << 5; // water
        q[5] = 1 << 4; // snow
        detect_cirrus(&t, &[0; 9], &FLAT, 0.0, &mut q, 1);
        assert_eq!(&q[..6], &[1, 1 << 1, 2 << 1, 1 << 3 | 3 << 1, 1 << 5 | 3 << 1, 1 << 4]);
        assert!(q[6..].iter().all(|&v| v == 3 << 1));
    }

    #[test]
    fn the_buffer_dilates_the_detection_also_from_under_the_cloud_and_not_onto_off_pixels() {
        let n = 21;
        let mut c = vec![0i16; n * n];
        c[n * 10 + 10] = 500;
        let t = toa(n, c);
        let mut q = vec![0i16; n * n];
        q[n * 10 + 10] = 2 << 1; // the only detection is under the cloud
        q[n * 10 + 11] = 1;
        let mut plain = q.clone();
        detect_cirrus(&t, &vec![0; n * n], &FLAT, 9.9, &mut plain, 1); // less than a pixel
        assert_eq!(plain, q);
        detect_cirrus(&t, &vec![0; n * n], &FLAT, 30.0, &mut q, 1);
        assert_eq!(qai::cloud(q[n * 10 + 10]), 2);
        assert_eq!(q[n * 10 + 11], 1);
        assert_eq!((qai::cloud(q[n * 10 + 13]), qai::cloud(q[n * 10 + 14])), (3, 0));
        assert_eq!(qai::cloud(q[n * 7 + 10]), 3);
    }

    #[test]
    fn a_toa_without_the_cirrus_band_changes_nothing() {
        let mut t = toa(3, vec![500; 9]);
        t.domain[1] = "NIR".into();
        let mut q = vec![0i16; 9];
        detect_cirrus(&t, &[0; 9], &FLAT, 30.0, &mut q, 1);
        assert_eq!(q, [0; 9]);
    }
}
