"""Two measurements of the Sentinel-2 downloads from Earth Engine, on small real areas (they need an Earth Engine project).

1. ``masks``: ``cloud="cs_plus"``, ``"scl"`` and ``"both"``: the fraction of the valid observations each masks and the spectral
   temporal metrics of NDVI and blue over a year; the same metrics from the Planetary Computer with the SCL.
2. ``duplicates``: the areas are where two MGRS tiles overlap, so the same acquisition is in the collection twice. The metrics
   and the annual medoid are computed with the duplicates (what ``download_gee_timeseries`` does) and without them.

    python benchmarks/vs_references/gee_sentinel2.py --project MY_PROJECT [--only masks|duplicates|planetary] [--sites cerrado,germany]
"""
import argparse
import io
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

N, RES, YEAR = 100, 20, 2023
SITES = {"cerrado": (32723, 303000, 8250000), "germany": (32633, 403020, 5850000)}  # EPSG, upper left corner
METRICS = ("median", "p10", "p25", "p75", "p90", "std", "count")


def pixels(ee, img, site):
    """``img`` as (band, y, x) float64 on the grid of the site, NaN where masked."""
    epsg, x, y = SITES[site]
    grid = dict(dimensions=dict(width=N, height=N), crsCode=f"EPSG:{epsg}",
                affineTransform=dict(scaleX=RES, shearX=0, translateX=x, shearY=0, scaleY=-RES, translateY=y))
    a = np.load(io.BytesIO(ee.data.computePixels(dict(expression=img.unmask(-9999).toFloat(), fileFormat="NPY", grid=grid))))
    out = np.stack([a[n] for n in a.dtype.names]).astype(np.float64)
    out[out == -9999] = np.nan
    return out


def region(ee, site):
    epsg, x, y = SITES[site]
    return ee.Geometry.Rectangle([x, y - N * RES, x + N * RES, y], f"EPSG:{epsg}", False)


def diff(a, b, scale=1.0):
    d = np.abs(a - b) * scale
    return f"mean |diff| {np.nanmean(d):.4f}, p95 {np.nanpercentile(d, 95):.4f}, max {np.nanmax(d):.4f}"


def collection(ee, site, **kw):
    from zeit.gee.harmonization import get_sentinel2_collection

    return get_sentinel2_collection(region(ee, site), f"{YEAR}-01-01", f"{YEAR + 1}-01-01", scale=RES, **kw)


def masks(ee, site):
    from zeit.gee.harmonization import deduplicate_by_date_orbit
    from zeit.gee.main import compute_stm

    res, clear = {}, {}
    for c in ("cs_plus", "scl", "both"):
        col = collection(ee, site, cloud=c, keep_clear_band=True)
        band = "zeit_clear"
        s = col.select(band)
        both = pixels(ee, s.sum().rename("s").addBands(s.count().rename("n")), site)
        clear[c] = both
        stm = compute_stm(deduplicate_by_date_orbit(collection(ee, site, cloud=c)), ["NDVI", "blue"], METRICS, sensor="sentinel2")
        res[c] = dict(zip([f"{b}_{m}" for b in ("NDVI", "blue") for m in METRICS], pixels(ee, stm, site)))
        print(f"  {c:8s} masked {100 * (1 - np.nansum(both[0]) / np.nansum(both[1])):5.1f}% of the valid observations; clear dates per pixel "
              f"{np.nanmean(res[c]['NDVI_count']):5.1f}; pixels without any {np.isnan(res[c]['NDVI_median']).sum()}; mean NDVI std "
              f"{np.nanmean(res[c]['NDVI_std']):.4f}; mean blue p90 {np.nanmean(res[c]['blue_p90']):.4f}, std {np.nanmean(res[c]['blue_std']):.4f}")
    for c in ("scl", "both"):
        for m in ("NDVI_median", "NDVI_p10", "NDVI_p90", "NDVI_std", "blue_p90"):
            print(f"    {c} against cs_plus, {m:12s} {diff(res[c][m], res['cs_plus'][m])}")
    return res


def planetary(ee, site, res):
    """The metrics from the Planetary Computer with the SCL, on the same grid, against Earth Engine with the SCL."""
    from rasterio.warp import transform_bounds

    import zeit

    epsg, x, y = SITES[site]
    box = transform_bounds(f"EPSG:{epsg}", 4326, x, y - N * RES, x + N * RES, y)
    names = [m for m in METRICS]
    da = zeit.build_spectral_temporal_metrics(collection="sentinel-2-l2a", bbox=list(box), start_year=YEAR, end_year=YEAR, indices=["NDVI"],
                                              metrics=names, resolution=RES, epsg=epsg, cloud_cover_max=100).compute()
    print("  Planetary Computer grid", dict(da.sizes), "first x, y", float(da.x[0]), float(da.y[0]))
    da = da.squeeze(drop=True).sel(x=x + RES * np.arange(N), y=y - RES * np.arange(N), method="nearest", tolerance=1)  # stackstac: upper left corners
    for k, m in enumerate(names):
        a = np.asarray(da.isel(band=k)).astype(float)
        for c in ("scl", "cs_plus"):
            print(f"    Planetary Computer (SCL) against Earth Engine {c:8s} NDVI_{m:7s} {diff(a, res[c][f'NDVI_{m}'])}")


def duplicates(ee, site):
    from zeit.gee.composites import create_annual_medoid
    from zeit.gee.harmonization import deduplicate_by_date_orbit
    from zeit.gee.main import compute_stm

    col = collection(ee, site)
    once = deduplicate_by_date_orbit(col)
    print(f"  images {col.size().getInfo()}, after joining date and orbit {once.size().getInfo()}")
    a, b = (dict(zip([f"{n}_{m}" for n in ("NDVI", "blue") for m in METRICS],
                     pixels(ee, compute_stm(c, ["NDVI", "blue"], METRICS, sensor="sentinel2"), site))) for c in (col, once))
    n, m = a["NDVI_count"], b["NDVI_count"]
    print(f"  clear observations per pixel {np.nanmean(n):.1f} with duplicates, {np.nanmean(m):.1f} without")
    for k in ("NDVI_median", "NDVI_p10", "NDVI_p90", "NDVI_std", "blue_median", "blue_p90"):
        print(f"    {k:12s} {diff(a[k], b[k])}")
    p, q = (pixels(ee, create_annual_medoid(c, YEAR), site) for c in (col, once))
    print(f"    medoid: the same observation in {100 * (np.abs(p - q).max(0) < 1e-3).mean():.1f}% of the pixels; red {diff(p[2], q[2], 1e-4)}; "
          f"nir {diff(p[3], q[3], 1e-4)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--only", choices=("masks", "duplicates", "planetary"))
    ap.add_argument("--sites", default="cerrado,germany")
    a = ap.parse_args()
    import ee

    warnings.simplefilter("ignore")
    ee.Initialize(project=a.project)
    for site in a.sites.split(","):
        print(f"\n===== {site}, {YEAR}, {N} x {N} pixels of {RES} m =====", flush=True)
        if a.only != "duplicates":
            res = masks(ee, site)
            if a.only != "masks":
                planetary(ee, site, res)
        if a.only in (None, "duplicates"):
            duplicates(ee, site)


if __name__ == "__main__":
    main()
