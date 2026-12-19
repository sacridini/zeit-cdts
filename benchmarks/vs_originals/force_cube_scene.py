"""A synthetic Sentinel-2 L1C granule for ``force_cube.py``: a full 23LKC-sized tile (10980 x 10980 at 10 m) of digital numbers
made of smooth fields (water, vegetation, bare soil), clouds, a block and a border of no data, put at the place of a German tile
(UTM 32N) so that it falls in 2 x 2 tiles of GLANCE7-EU and in 5 x 5 tiles of an EPSG:3035 grid of 30 km.

Why synthetic: the comparison is of the Level 2 datacube step (reprojection, tiling, writing), not of the atmosphere, and no real
L1C scene was on disk. The granule metadata file is the real one of ``tests/data/s2_23LKC_20230723_MTD_TL.xml`` (the angle grids
are valid over the whole tile, so FORCE crops nothing with the reprojection on), with the corner moved; the product file is a
minimal one with the tags ``parse_metadata_sentinel2`` reads. The band files are GeoTIFFs named ``*_Bxx.jp2``, as
``force_l2ps_real/safe_to_tiff.py`` makes them (the GDAL of FORCE's env has no JPEG 2000 driver).

    python benchmarks/vs_originals/force_cube_scene.py OUT_DIR
"""
import re
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine

REPO = Path(__file__).resolve().parent.parent.parent
TL = REPO / "tests" / "data" / "s2_23LKC_20230723_MTD_TL.xml"
ULX, ULY, EPSG = 500000, 5700000, 32632
GRANULE = "L1C_T32UMC_A033383_20230728T132239"
SAFE_NAME = "S2B_MSIL1C_20230728T132239_N0509_R038_T32UMC_20230728T150149.SAFE"
# band file, resolution (m)
BANDS = [("01", 60), ("02", 10), ("03", 10), ("04", 10), ("05", 20), ("06", 20), ("07", 20), ("08", 10), ("8A", 20),
         ("09", 60), ("10", 60), ("11", 20), ("12", 20)]
# reflectance (x 10000) of water, vegetation and bare soil in the 13 bands, and of cloud
WATER = [700, 650, 600, 400, 300, 250, 200, 180, 160, 150, 3, 80, 60]
VEG = [600, 500, 800, 450, 1300, 2800, 3400, 3600, 3700, 3800, 5, 2000, 1000]
SOIL = [1200, 1400, 1700, 2200, 2500, 2700, 2800, 2900, 3000, 3000, 8, 3500, 3000]
CLOUD = [8200, 8400, 8600, 8700, 8800, 8800, 8800, 8800, 8700, 7500, 500, 6000, 4500]
PRODUCT_XML = """<?xml version="1.0" encoding="UTF-8"?>
<n1:Level-1C_User_Product xmlns:n1="https://psd-14.sentinel2.eo.esa.int/PSD/User_Product_Level-1C.xsd">
  <n1:General_Info>
    <Product_Info>
      <PRODUCT_START_TIME>2023-07-28T13:22:39.024Z</PRODUCT_START_TIME>
      <PROCESSING_LEVEL>Level-1C</PROCESSING_LEVEL>
      <Datatake datatakeIdentifier="GS2B_20230728T132239_033383_N05.09">
        <SPACECRAFT_NAME>Sentinel-2B</SPACECRAFT_NAME>
      </Datatake>
    </Product_Info>
    <Product_Image_Characteristics>
      <QUANTIFICATION_VALUES_LIST>
        <BOA_QUANTIFICATION_VALUE unit="none">10000</BOA_QUANTIFICATION_VALUE>
      </QUANTIFICATION_VALUES_LIST>
      <Reflectance_Conversion>
        <U>0.97</U>
      </Reflectance_Conversion>
      <QUANTIFICATION_VALUE unit="none">10000</QUANTIFICATION_VALUE>
      <Radiometric_Offset_List>
{offsets}
      </Radiometric_Offset_List>
    </Product_Image_Characteristics>
  </n1:General_Info>
</n1:Level-1C_User_Product>
"""


def _field(rng, n, octaves=((8, 1.0), (24, 0.5), (80, 0.25))):
    """Smooth random field on an n x n grid in [0, 1]: bilinearly upsampled coarse noise, a few octaves."""
    out = np.zeros((n, n), np.float32)
    for k, w in octaves:
        c = rng.random((k + 1, k + 1)).astype(np.float32)
        ix = np.linspace(0, k, n, dtype=np.float32)
        i0 = np.minimum(ix.astype(np.int32), k - 1)
        f = ix - i0
        rows = c[i0] * (1 - f)[:, None] + c[i0 + 1] * f[:, None]
        out += w * (rows[:, i0] * (1 - f)[None, :] + rows[:, i0 + 1] * f[None, :])
    out -= out.min()
    return out / out.max()


def make_scene(dest: Path, seed: int = 7) -> Path:
    """Writes the granule under ``dest/SAFE_NAME`` and returns the granule directory (what force-l2ps is given)."""
    safe = Path(dest) / SAFE_NAME
    gran = safe / "GRANULE" / GRANULE
    img = gran / "IMG_DATA"
    img.mkdir(parents=True, exist_ok=True)
    offsets = "\n".join(f'        <RADIO_ADD_OFFSET band_id="{b}">-1000</RADIO_ADD_OFFSET>' for b in range(13))
    (safe / "MTD_MSIL1C.xml").write_text(PRODUCT_XML.format(offsets=offsets), encoding="utf-8")
    tl = TL.read_text(encoding="utf-8")
    tl = re.sub(r"<ULX>\d+</ULX>", f"<ULX>{ULX}</ULX>", tl)
    tl = re.sub(r"<ULY>\d+</ULY>", f"<ULY>{ULY}</ULY>", tl)
    tl = tl.replace("EPSG:32723", f"EPSG:{EPSG}")
    (gran / "MTD_TL.xml").write_text(tl, encoding="utf-8")
    rng = np.random.default_rng(seed)
    n = 1830                                                  # the 60 m grid
    land = _field(rng, n)
    veg = _field(rng, n)
    water = (land < 0.22).astype(np.float32)
    soil = np.clip((veg - 0.55) * 4.0, 0, 1) * (1 - water)
    vegw = (1 - soil) * (1 - water)
    # clouds: one big in the south-west (a 30 km tile with a lot of cloud), two small
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)

    def disc(cx, cy, r):
        d = np.hypot(xx - cx, yy - cy) / r
        return np.clip(1.6 - 1.6 * d, 0, 1) ** 0.7

    cloud = np.maximum.reduce([disc(380, 1450, 330), disc(1300, 600, 90), disc(1650, 1350, 60)])
    nodata = np.zeros((n, n), bool)
    nodata[:610, 1220:] = True                                # a 36 x 37 km block in the north-east
    nodata[:, :25] = True                                     # a 1.5 km border strip in the west
    nodata |= np.hypot(xx - 900, yy - 1000) < 40              # a hole
    transform0 = Affine(10, 0, ULX, 0, -10, ULY)
    for band, res in BANDS:
        i = [b for b, _ in BANDS].index(band)
        size = 10980 * 10 // res
        k = size // n
        sig = lambda s: np.asarray(s[i], np.float32)          # noqa: E731
        base = (water * sig(WATER) + vegw * sig(VEG) + soil * sig(SOIL))
        refl = base * (1 - cloud) + cloud * sig(CLOUD)
        refl = np.repeat(np.repeat(refl, k, 0), k, 1) if k > 1 else refl
        cl = np.repeat(np.repeat(cloud, k, 0), k, 1) if k > 1 else cloud
        refl = refl * (1 + 0.04 * rng.standard_normal(refl.shape, dtype=np.float32) * (1 - cl))
        dn = np.clip(np.rint(refl + 1000), 1, 65534).astype(np.uint16)
        nd = np.repeat(np.repeat(nodata, k, 0), k, 1) if k > 1 else nodata
        dn[nd] = 0
        t = Affine(res, 0, ULX, 0, -res, ULY)
        prof = dict(driver="GTiff", dtype="uint16", count=1, width=size, height=size, crs=f"EPSG:{EPSG}", transform=t,
                    compress="deflate", predictor=2, tiled=True, blockxsize=512, blockysize=512)
        with rasterio.open(img / f"T32UMC_20230728T132239_B{band}.jp2", "w", **prof) as d:
            d.write(dn, 1)
        print("band", band, size, int((dn == 0).sum()), flush=True)
    del transform0
    return gran


if __name__ == "__main__":
    print(make_scene(Path(sys.argv[1])))
