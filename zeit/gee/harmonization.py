import math
import warnings
from collections.abc import Mapping
from datetime import datetime, timedelta

import ee

SENSORS = ("landsat", "sentinel2", "hls", "sentinel1")
_COMMON_BANDS = ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7']
_ROLES = ('blue', 'green', 'red', 'nir', 'swir1', 'swir2')
# Collection 2 Level 2 digital number -> reflectance: reflectance = _DN_SCALE * DN + _DN_OFFSET
_DN_SCALE, _DN_OFFSET = 2.75e-05, -0.2

# Sentinel-2 L2A harmonized collection (baseline 04.00 +1000 offset already removed by GEE)
_S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
_CS_PLUS_COLLECTION = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
_S2_CLOUD_MODES = ("cs_plus", "scl", "both")
_CS_BANDS = ("cs_cdf", "cs")
_S2_NIR_BANDS = ("B8A", "B8")

# HLS v2.0 collections (surface reflectance already scaled at Earth Engine ingestion)
_HLS_L30_COLLECTION = "NASA/HLS/HLSL30/v002"
_HLS_S30_COLLECTION = "NASA/HLS/HLSS30/v002"
_HLS_L30_BANDS = ("B2", "B3", "B4", "B5", "B6", "B7")
_HLS_S30_BANDS = ("B2", "B3", "B4", "B8A", "B11", "B12")

# Sentinel-1 GRD, IW mode: sigma0 in linear power (no radiometric terrain flattening)
_S1_COLLECTION = "COPERNICUS/S1_GRD_FLOAT"
_S1_BANDS = ("VV", "VH")

# Temporary clear-mask band carried through dense collections for local noise screening.
_CLEAR_BAND = "zeit_clear"  # Earth Engine refuses band names that start with "_"


def _through(end_date):
    """The end to give ``filterDate``, which leaves its end out, so that the day ``end_date`` (YYYY-MM-DD) is in, as in
    the STAC builders. Anything else (a date with a time, an ``ee.Date``) is an instant and stays as it is."""
    try:
        return (datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
    except (TypeError, ValueError):
        return end_date


def _focal_buffer(mask_img, radius_px: int):
    """Dilate a binary mask image on Earth Engine using a circular pixel kernel."""
    return mask_img.focalMax(radius=int(radius_px), kernelType="circle", units="pixels")


def _buffer_radii(buffer, mask, scale: float) -> dict:
    """Per-class integer pixel radii for ``buffer=`` at ``scale`` metres/pixel."""
    if buffer is None:
        return {}
    from .._qa import buffer_radii_px, normalize_buffer

    return buffer_radii_px(normalize_buffer(buffer, mask), scale)


def _landsat_class_hit(qa, cls: str):
    """Binary core-class mask on Landsat C2 QA_PIXEL (excludes fill and pre-dilated bit 1)."""
    from .._qa import _LANDSAT_CORE_BITS

    return qa.bitwiseAnd(1).eq(0).And(qa.bitwiseAnd(_LANDSAT_CORE_BITS[cls]).neq(0))


def _scl_class_hit(scl, cls: str):
    """Binary class mask on Sentinel-2 SCL."""
    from .._qa import SCL_CLASSES

    codes = SCL_CLASSES[cls]
    hit = scl.eq(codes[0])
    for code in codes[1:]:
        hit = hit.Or(scl.eq(code))
    return hit


def _hls_class_hit(fmask, cls: str):
    """Binary core-class mask on HLS v2.0 Fmask (excludes fill 255 and adjacent bit 2)."""
    from .._qa import _HLS_CORE_BITS

    return fmask.neq(255).And(fmask.bitwiseAnd(_HLS_CORE_BITS[cls]).neq(0))


def _landsat_clear(image: ee.Image, mask=None, buffer=None, scale: float = 30):
    """Boolean clear-sky mask image from Landsat Collection 2 QA_PIXEL."""
    from .._qa import landsat_bits

    qa = image.select('QA_PIXEL')
    bad, needs_clear = landsat_bits(mask)
    clear = qa.bitwiseAnd(bad).eq(0)
    if needs_clear:
        clear = clear.And(qa.bitwiseAnd(1 << 6).gt(0))
    for cls, r in _buffer_radii(buffer, mask, scale).items():
        clear = clear.And(_focal_buffer(_landsat_class_hit(qa, cls), r).eq(0))
    return clear


def apply_cloud_mask(image: ee.Image, mask=None, buffer=None, scale: float = 30) -> ee.Image:
    """
    Applies a cloud mask using the QA_PIXEL band.

    Args:
        image (ee.Image): Landsat Collection 2 Level 2 image.
        mask (optional): The classes to mask. ``None`` (changed in 3.13.0, it masked bits 3 and 4 only) is the
            convention of all of Zeit, as in the STAC builders (``zeit.build_annual_composites``): cloud,
            shadow, cirrus and snow, not water. A name or a sequence of names of
            ``zeit.cube.MASK_CLASSES`` ("cloud", "shadow", "cirrus", "snow", "water") chooses the classes;
            ``"none"`` (or an empty list) removes only the pixels without data. Fill (bit 0) always goes;
            "cloud" is dilated cloud and cloud (bits 1 and 3) and requires the clear bit 6, "shadow" bit 4,
            "cirrus" bit 2, "snow" bit 5, "water" bit 7.
        buffer (float or Mapping, optional): Buffer distance in metres around masked classes (dilated
            server-side with ``focalMax`` on core class pixels, excluding pre-dilated bit 1).
        scale (float): Pixel size in metres used to convert ``buffer`` to pixels (default 30).

    Returns:
        ee.Image: Cloud-masked image.
    """
    return image.updateMask(_landsat_clear(image, mask=mask, buffer=buffer, scale=scale))


def _dn_line(slope: float, intercept: float):
    """The line of a reflectance adjustment (``r' = slope * r + intercept``) in digital numbers
    (``DN' = slope * DN + intercept_dn``): reflectance is ``_DN_SCALE * DN + _DN_OFFSET``."""
    return slope, (intercept + _DN_OFFSET * (slope - 1.0)) / _DN_SCALE


def _roy_dn_lines(harmonize: str, fit: str):
    """(slopes, intercepts in DN) of Roy et al. (2016) for SR_B2 ... SR_B7."""
    from .._bandpass import roy_2016_lines

    lines = roy_2016_lines(harmonize, fit)
    pairs = [_dn_line(*lines[role]) for role in _ROLES]
    return [p[0] for p in pairs], [p[1] for p in pairs]

def harmonize_oli_to_etm(image: ee.Image) -> ee.Image:
    """
    Deprecated (removed in 2.0): rescales Landsat 8/9 (OLI) bands with coefficients that are
    not those of Roy et al. (2016) and have no known source, applied to the digital numbers
    rather than to reflectance. ``get_harmonized_collection`` no longer uses it.

    Args:
        image (ee.Image): Landsat 8 or 9 image.

    Returns:
        ee.Image: The rescaled image.
    """
    warnings.warn("harmonize_oli_to_etm is deprecated and will be removed in zeit 2.0: its coefficients are not "
                  "Roy et al.'s (2016) and Landsat Collection 2 surface reflectance is used across sensors "
                  "without an adjustment", DeprecationWarning, stacklevel=2)
    bands = ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7']
    # Simplified coefficients (slope, intercept) from Roy et al. 2016
    slopes = ee.Image.constant([0.9747, 0.9783, 0.9806, 1.0004, 0.9859, 0.9888])
    intercepts = ee.Image.constant([-0.0002, -0.0039, -0.0028, 0.0007, 0.0016, 0.0003])
    
    harmonized = image.select(bands).multiply(slopes).add(intercepts)
    # Return harmonized bands while preserving other properties and non-harmonized bands (like QA)
    return image.addBands(harmonized, overwrite=True)

def check_mask_harmonize(mask, harmonize, fit):
    """Validate ``mask``, ``harmonize`` and ``fit`` (call it before any Earth Engine request);
    returns the normalized mask."""
    from ..cube import _check_mask_harmonize

    return _check_mask_harmonize("landsat-c2-l2", mask, harmonize, fit, True)


def get_harmonized_collection(roi: ee.Geometry, start_date: str, end_date: str, mask=None,
                              harmonize: str = None, fit: str = "rma",
                              buffer=None, scale: float = 30,
                              keep_clear_band: bool = False,
                              merge_granules: bool = True) -> ee.ImageCollection:
    """
    Landsat 5, 7, 8 and 9 Collection 2 surface reflectance as one cloud-masked collection, with
    the bands of Landsat 5/7 renamed as Landsat 8/9's (SR_B2 blue ... SR_B7 SWIR2). By default the
    reflectance is not adjusted between sensors: Collection 2 is used across them as it comes
    (Earth Engine's FAQ on cross-sensor harmonization).

    Args:
        roi (ee.Geometry): Region of interest.
        start_date (str): Start date (YYYY-MM-DD).
        end_date (str): End date (YYYY-MM-DD), included.
        mask (optional): Classes to mask, as in `apply_cloud_mask` (None: cloud, shadow,
            cirrus and snow, not water; changed in 3.13.0).
        harmonize (str, optional): ``"oli_to_etm"`` adjusts Landsat 8/9 to ETM+ and
            ``"etm_to_oli"`` Landsat 5/7 to OLI, with the lines of Roy et al. (2016)
            (``zeit._bandpass.roy_2016_lines``) applied to the reflectance, folded into the
            digital numbers the collection holds. None leaves them as they come.
        fit (str): ``"rma"`` (default) or ``"ols"``, the regression of Roy et al.'s lines.
        buffer (float or Mapping, optional): Buffer distance in metres around masked classes.
        scale (float): Pixel size in metres for converting ``buffer`` to pixels (default 30).
        keep_clear_band (bool): If True, mask only fill pixels on the spectral bands and append
            the binary clear mask as ``"zeit_clear"`` (used for local noise screening).
        merge_granules (bool): Count each overpass once (default): the scenes of neighbouring rows of
            one pass, which overlap, become one image (same spacecraft, WRS path and solar day, with the
            time of the first), joined **before** the mask and its buffer, the last on top where it has
            data. False keeps every scene as an image of its own.

    Returns:
        ee.ImageCollection: The cloud-masked Landsat collection, SR_B2 ... SR_B7.
    """
    from .._qa import normalize_buffer

    common_bands = _COMMON_BANDS
    mask = check_mask_harmonize(mask, harmonize, fit)
    normalize_buffer(buffer, mask)
    eff_scale = 30 if scale is None else float(scale)
    slopes = intercepts = None
    if harmonize is not None:
        slopes, intercepts = _roy_dn_lines(harmonize, fit)

    def adjust(img: ee.Image) -> ee.Image:
        # The line on the six bands; the image keeps its properties (system:time_start...).
        adjusted = img.select(common_bands).multiply(ee.Image.constant(slopes)).add(ee.Image.constant(intercepts))
        return img.addBands(adjusted, None, True)

    def masked(image: ee.Image) -> ee.Image:
        if keep_clear_band:
            qa = image.select('QA_PIXEL')
            fill_ok = qa.bitwiseAnd(1).eq(0)
            clear = _landsat_clear(image, mask=mask, buffer=buffer, scale=eff_scale)
            return image.updateMask(fill_ok).addBands(clear.unmask(0).toFloat().rename(_CLEAR_BAND), overwrite=True)
        return apply_cloud_mask(image, mask, buffer=buffer, scale=eff_scale)

    l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterBounds(roi).filterDate(start_date, _through(end_date))
    l9 = ee.ImageCollection("LANDSAT/LC09/C02/T1_L2").filterBounds(roi).filterDate(start_date, _through(end_date))

    selected_oli = common_bands + ([_CLEAR_BAND] if keep_clear_band else [])
    etm_sr = ['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7']
    oli = l8.merge(l9)
    if merge_granules:
        oli = _one_per_overpass(oli, common_bands + ['QA_PIXEL'], _landsat_has_data, _landsat_overpass)
    oli = oli.map(masked).select(selected_oli).map(lambda img: img.toFloat())
    if harmonize == "oli_to_etm":
        oli = oli.map(adjust)

    l5 = ee.ImageCollection("LANDSAT/LT05/C02/T1_L2").filterBounds(roi).filterDate(start_date, _through(end_date))
    l7 = ee.ImageCollection("LANDSAT/LE07/C02/T1_L2").filterBounds(roi).filterDate(start_date, _through(end_date))
    
    def rename_etm(image: ee.Image) -> ee.Image:
        etm_bands = etm_sr
        oli_bands = ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7']
        if keep_clear_band:
            etm_bands = etm_bands + [_CLEAR_BAND]
            oli_bands = oli_bands + [_CLEAR_BAND]
        return image.select(etm_bands, oli_bands).toFloat()
    
    etm = l5.merge(l7)
    if merge_granules:
        etm = _one_per_overpass(etm, etm_sr + ['QA_PIXEL'], _landsat_has_data, _landsat_overpass)
    etm = etm.map(masked).map(rename_etm)
    if harmonize == "etm_to_oli":
        etm = etm.map(adjust)

    # Merge and sort by time
    return oli.merge(etm).sort('system:time_start')


def _sentinel2_scl_clear(image: ee.Image, mask=None, buffer=None, scale: float = 10):
    """Boolean clear-sky mask image from Sentinel-2 SCL using Zeit's unified classes."""
    from .._qa import SCL_CLASSES, normalize_mask

    classes = normalize_mask(mask)
    scl = image.select("SCL")
    # 0 (no data), 1 (saturated), 2 (dark) and anything above 11 are always removed; 7 stays clear.
    clear = scl.gte(3).And(scl.lte(11))
    for cls in classes:
        for code in SCL_CLASSES[cls]:
            clear = clear.And(scl.neq(code))
    for cls, r in _buffer_radii(buffer, mask, scale).items():
        clear = clear.And(_focal_buffer(_scl_class_hit(scl, cls), r).eq(0))
    return clear


def apply_sentinel2_scl_mask(image: ee.Image, mask=None, buffer=None, scale: float = 10) -> ee.Image:
    """Apply Zeit's unified SCL cloud/shadow/cirrus/snow/water mask to a Sentinel-2 L2A image."""
    return image.updateMask(_sentinel2_scl_clear(image, mask, buffer=buffer, scale=scale))


def _sentinel2_cs_clear(image: ee.Image, cs_band: str = "cs_cdf", cs_threshold: float = 0.60, buffer_px: int = 0):
    """Boolean clear-sky mask image from Cloud Score+ (`cs_cdf` or `cs` >= threshold)."""
    clear = image.select(cs_band).gte(cs_threshold)
    if buffer_px and int(buffer_px) > 0:
        clear = clear.And(_focal_buffer(clear.Not(), int(buffer_px)).eq(0))
    return clear


def apply_sentinel2_cs_plus_mask(
    image: ee.Image, cs_band: str = "cs_cdf", cs_threshold: float = 0.60, buffer=None, scale: float = 10
) -> ee.Image:
    """Apply a Cloud Score+ mask to a Sentinel-2 image linked to GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED."""
    radii = _buffer_radii(buffer, None, scale)
    sky_r = max((radii[c] for c in ("cloud", "shadow", "cirrus") if c in radii), default=0)
    return image.updateMask(_sentinel2_cs_clear(image, cs_band=cs_band, cs_threshold=cs_threshold, buffer_px=sky_r))


def _sentinel2_mask_clear(
    image: ee.Image,
    *,
    cloud: str = "cs_plus",
    cs_band: str = "cs_cdf",
    cs_threshold: float = 0.60,
    mask=None,
    buffer=None,
    scale: float = 10,
):
    """Boolean clear-sky mask image for Sentinel-2 according to ``cloud``, ``mask``, and ``buffer``."""
    from .._qa import buffer_radii_px, normalize_buffer, normalize_mask

    norm_mask = normalize_mask(mask)
    if mask is not None and norm_mask == ():
        normalize_buffer(buffer, mask)
        return _sentinel2_scl_clear(image, mask, buffer=buffer, scale=scale)

    cloud_norm = str(cloud).lower()
    if cloud_norm not in _S2_CLOUD_MODES:
        raise ValueError(f"cloud must be one of {_S2_CLOUD_MODES}, got {cloud!r}.")
    if cs_band not in _CS_BANDS:
        raise ValueError(f"cs_band must be one of {_CS_BANDS}, got {cs_band!r}.")
    if isinstance(cs_threshold, bool) or not isinstance(cs_threshold, (int, float)) or not math.isfinite(cs_threshold) or not (0.0 <= float(cs_threshold) <= 1.0):
        raise ValueError(f"cs_threshold must be a finite number in [0.0, 1.0], got {cs_threshold!r}.")

    buf_map = normalize_buffer(buffer, mask)
    need_scl_for_mask = mask is not None and bool(set(norm_mask) & {"snow", "water"})
    need_scl_for_buf = isinstance(buffer, Mapping) and bool(set(buf_map) & {"snow", "water"})
    effective = cloud_norm
    if cloud_norm == "cs_plus" and (need_scl_for_mask or need_scl_for_buf):
        effective = "both"
        warnings.warn(
            "Cloud Score+ does not separate snow or water from clear sky; "
            "combining Cloud Score+ with SCL masking (effective cloud='both').",
            UserWarning,
            stacklevel=2,
        )

    radii = buffer_radii_px(buf_map, scale) if buf_map else {}
    sky_r = max((radii[c] for c in ("cloud", "shadow", "cirrus") if c in radii), default=0)

    if effective == "cs_plus":
        return _sentinel2_cs_clear(image, cs_band=cs_band, cs_threshold=float(cs_threshold), buffer_px=sky_r)
    if effective == "scl":
        return _sentinel2_scl_clear(image, mask, buffer=buffer, scale=scale)
    return _sentinel2_cs_clear(image, cs_band=cs_band, cs_threshold=float(cs_threshold), buffer_px=sky_r).And(
        _sentinel2_scl_clear(image, mask, buffer=buffer, scale=scale)
    )


def apply_sentinel2_mask(
    image: ee.Image,
    *,
    cloud: str = "cs_plus",
    cs_band: str = "cs_cdf",
    cs_threshold: float = 0.60,
    mask=None,
    buffer=None,
    scale: float = 10,
) -> ee.Image:
    """Apply Sentinel-2 masking using Cloud Score+ (`"cs_plus"`), SCL (`"scl"`), or both (`"both"`).

    If `mask` is explicitly `"none"` or empty, only valid SCL codes (3..11) are kept.
    If `cloud="cs_plus"` is called with an explicit `mask` containing `"snow"` or `"water"`,
    or a `buffer` dict specifying `"snow"` or `"water"`, the effective mode is upgraded to
    `"both"` because Cloud Score+ does not separate those classes.
    """
    clear = _sentinel2_mask_clear(
        image,
        cloud=cloud,
        cs_band=cs_band,
        cs_threshold=cs_threshold,
        mask=mask,
        buffer=buffer,
        scale=scale,
    )
    return image.updateMask(clear)


def _check_index_source(indices, sensor: str) -> None:
    """Radar indices only from Sentinel-1, and nothing but them, VV and VH from it."""
    from ..indices import RADAR_INDICES, canonical_index, refuse_radar_indices

    if str(sensor).lower() != "sentinel1":
        refuse_radar_indices(indices, "zeit.gee", instead=", or pass sensor='sentinel1'")
        return
    for b in [indices] if isinstance(indices, str) else (indices or []):
        if canonical_index(b) not in RADAR_INDICES and str(b).upper() not in _S1_BANDS:
            raise ValueError(f"sensor='sentinel1' is radar: indices takes VV, VH, {' and '.join(RADAR_INDICES)}, "
                             f"not {b!r}.")


def check_sensor_options(
    sensor: str = "landsat",
    *,
    mask=None,
    harmonize=None,
    fit: str = "rma",
    cloud=None,
    cs_band: str = "cs_cdf",
    cs_threshold: float = 0.60,
    nir=None,
    indices=None,
    scale=None,
    buffer=None,
    noise=None,
    relative_orbit=None,
    orbit_state=None,
) -> dict:
    """Validate all sensor-specific options before making any Earth Engine request."""
    from .._qa import normalize_buffer, normalize_mask
    from ..cube import _check_noise, _check_orbit
    from ..indices import canonical_index

    sensor_norm = str(sensor).lower()
    _check_index_source(indices, sensor_norm)
    if sensor_norm not in SENSORS:
        raise ValueError(f"sensor must be one of {SENSORS}, got {sensor!r}.")

    noise_pair = _check_noise(noise)

    if scale is not None:
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or float(scale) <= 0:
            raise ValueError(f"scale must be a finite positive number, got {scale!r}.")
        scale_val = float(scale)
    else:
        scale_val = None

    if sensor_norm == "sentinel1":
        for name, value in (("mask", mask), ("harmonize", harmonize), ("cloud", cloud), ("nir", nir),
                            ("buffer", buffer), ("noise", noise)):
            if value is not None:
                raise ValueError(f"{name} is not supported for sensor='sentinel1': it is radar, with no cloud mask "
                                 "and no optical bands.")
        relative_orbit, orbit_state = _check_orbit(relative_orbit, orbit_state)
        return dict(
            sensor="sentinel1",
            mask=None,
            effective_cloud=None,
            cs_band=cs_band,
            cs_threshold=cs_threshold,
            nir=None,
            scale=10 if scale_val is None else scale_val,
            harmonize=None,
            fit=fit,
            buffer=None,
            noise=None,
            warn_cs_scl=False,
            relative_orbit=relative_orbit,
            orbit_state=orbit_state,
        )
    if relative_orbit is not None or orbit_state is not None:
        raise ValueError(f"relative_orbit and orbit_state are only for sensor='sentinel1', not sensor={sensor_norm!r}.")

    if sensor_norm == "landsat":
        if cloud is not None:
            raise ValueError("cloud is only supported for sensor='sentinel2', not sensor='landsat'.")
        if nir is not None:
            raise ValueError("nir is only supported for sensor='sentinel2', not sensor='landsat'.")
        norm_mask = check_mask_harmonize(mask, harmonize, fit)
        buf_map = normalize_buffer(buffer, mask)
        return dict(
            sensor="landsat",
            mask=norm_mask,
            effective_cloud=None,
            cs_band=cs_band,
            cs_threshold=cs_threshold,
            nir=None,
            scale=30 if scale_val is None else scale_val,
            harmonize=harmonize,
            fit=fit,
            buffer=buf_map,
            noise=noise_pair,
            warn_cs_scl=False,
        )

    if sensor_norm == "hls":
        if harmonize is not None:
            raise ValueError("harmonize is only supported for sensor='landsat', not sensor='hls'.")
        if cloud is not None:
            raise ValueError("cloud is only supported for sensor='sentinel2', not sensor='hls'.")
        if nir is not None:
            raise ValueError("nir is only supported for sensor='sentinel2', not sensor='hls'.")
        norm_mask = normalize_mask(mask)
        buf_map = normalize_buffer(buffer, mask)
        return dict(
            sensor="hls",
            mask=norm_mask,
            effective_cloud=None,
            cs_band=cs_band,
            cs_threshold=cs_threshold,
            nir=None,
            scale=30 if scale_val is None else scale_val,
            harmonize=None,
            fit=fit,
            buffer=buf_map,
            noise=noise_pair,
            warn_cs_scl=False,
        )

    # sentinel2
    if harmonize is not None:
        raise ValueError("harmonize is only supported for sensor='landsat', not sensor='sentinel2'.")

    norm_mask = normalize_mask(mask)
    buf_map = normalize_buffer(buffer, mask)
    eff_cloud = "cs_plus" if cloud is None else str(cloud).lower()
    if eff_cloud not in _S2_CLOUD_MODES:
        raise ValueError(f"cloud must be one of {_S2_CLOUD_MODES}, got {cloud!r}.")
    if cs_band not in _CS_BANDS:
        raise ValueError(f"cs_band must be one of {_CS_BANDS}, got {cs_band!r}.")
    if isinstance(cs_threshold, bool) or not isinstance(cs_threshold, (int, float)) or not math.isfinite(cs_threshold) or not (0.0 <= float(cs_threshold) <= 1.0):
        raise ValueError(f"cs_threshold must be a finite number in [0.0, 1.0], got {cs_threshold!r}.")

    if nir is None:
        nir_norm = "B8A"
    else:
        nir_upper = str(nir).upper()
        if nir_upper not in _S2_NIR_BANDS:
            raise ValueError(f"nir must be one of {_S2_NIR_BANDS}, got {nir!r}.")
        nir_norm = nir_upper

    if indices is not None:
        for b in indices:
            if canonical_index(b) == "NDFI":
                raise ValueError(
                    "NDFI is not supported for sensor='sentinel2': Souza et al. (2005) endmembers are Landsat-specific."
                )

    warn_cs_scl = False
    need_scl_for_mask = mask is not None and norm_mask != () and bool(set(norm_mask) & {"snow", "water"})
    need_scl_for_buf = isinstance(buffer, Mapping) and bool(set(buf_map) & {"snow", "water"})
    if eff_cloud == "cs_plus" and (need_scl_for_mask or need_scl_for_buf):
        eff_cloud = "both"
        warn_cs_scl = True

    return dict(
        sensor="sentinel2",
        mask=norm_mask,
        effective_cloud=eff_cloud,
        cs_band=cs_band,
        cs_threshold=float(cs_threshold),
        nir=nir_norm,
        scale=10 if scale_val is None else scale_val,
        harmonize=None,
        fit=fit,
        buffer=buf_map,
        noise=noise_pair,
        warn_cs_scl=warn_cs_scl,
    )


def get_sentinel2_collection(
    roi: ee.Geometry,
    start_date: str,
    end_date: str,
    *,
    cloud: str = "cs_plus",
    cs_band: str = "cs_cdf",
    cs_threshold: float = 0.60,
    nir: str = "B8A",
    mask=None,
    buffer=None,
    scale: float = 10,
    keep_clear_band: bool = False,
    merge_granules: bool = True,
) -> ee.ImageCollection:
    """Sentinel-2 L2A (`COPERNICUS/S2_SR_HARMONIZED`) masked with Cloud Score+ and/or SCL.

    Selected bands are renamed to ``blue, green, red, nir, swir1, swir2`` as float32
    scaled integers (scale ``1e-4``, offset ``0.0``; baseline 04.00 ``+1000`` shift is
    already removed by Earth Engine). ``QA60`` is intentionally not used because it is
    masked out in Earth Engine between 2022-01-25 and 2024-02-28 inclusive.

    ``merge_granules``: where MGRS tiles overlap, an acquisition is in the collection once per
    tile; the granules of a date and orbit become one image **before** the mask, so each pixel
    has the spectra and the mask of one granule (`deduplicate_by_date_orbit`).
    """
    cfg = check_sensor_options(
        "sentinel2",
        mask=mask,
        cloud=cloud,
        cs_band=cs_band,
        cs_threshold=cs_threshold,
        nir=nir,
        scale=scale,
        buffer=buffer,
    )
    effective_cloud = cfg["effective_cloud"]
    if cfg["warn_cs_scl"]:
        warnings.warn(
            "Cloud Score+ does not separate snow or water from clear sky; "
            "combining Cloud Score+ with SCL masking (effective cloud='both').",
            UserWarning,
            stacklevel=2,
        )

    s2 = ee.ImageCollection(_S2_COLLECTION).filterBounds(roi).filterDate(start_date, _through(end_date))
    mask_none = mask is not None and cfg["mask"] == ()
    if effective_cloud in ("cs_plus", "both") and not mask_none:
        cs_plus = ee.ImageCollection(_CS_PLUS_COLLECTION)
        s2 = s2.linkCollection(cs_plus, [cfg["cs_band"]])

    src_bands = ["B2", "B3", "B4", cfg["nir"], "B11", "B12"]
    out_bands = list(_ROLES)
    if merge_granules:
        s2 = deduplicate_by_date_orbit(s2)

    def _prepare(image: ee.Image) -> ee.Image:
        if keep_clear_band:
            scl = image.select("SCL")
            fill_ok = scl.gte(3).And(scl.lte(11))
            clear = _sentinel2_mask_clear(
                image,
                cloud=effective_cloud,
                cs_band=cfg["cs_band"],
                cs_threshold=cfg["cs_threshold"],
                mask=mask,
                buffer=buffer,
                scale=cfg["scale"],
            )
            return (
                image.updateMask(fill_ok)
                .addBands(clear.unmask(0).toFloat().rename(_CLEAR_BAND), overwrite=True)
                .select(src_bands + [_CLEAR_BAND], out_bands + [_CLEAR_BAND])
                .toFloat()
            )
        masked = apply_sentinel2_mask(
            image,
            cloud=effective_cloud,
            cs_band=cfg["cs_band"],
            cs_threshold=cfg["cs_threshold"],
            mask=mask,
            buffer=buffer,
            scale=cfg["scale"],
        )
        return masked.select(src_bands, out_bands).toFloat()

    return s2.map(_prepare).sort("system:time_start")


def _join_and_mosaic(col: ee.ImageCollection, key: str, keep=()) -> ee.ImageCollection:
    """One image per value of the property ``key``: the mosaic of its images, in order of time (the last on top),
    with the ``system:time_start`` of the first and its properties ``keep`` (``mosaic`` drops them all)."""
    # A join, not one filter per value: filtering the collection again for each overpass exceeds Earth Engine's
    # memory limit with a year of images.
    same = ee.Filter.equals(leftField=key, rightField=key)
    groups = ee.Join.saveAll("matches", "system:time_start", True).apply(col.distinct(key), col, same)

    def _mosaic(first):
        image = ee.ImageCollection.fromImages(ee.List(first.get("matches"))).mosaic()
        for name in ("system:time_start", *keep):
            image = image.set(name, first.get(name))
        return image

    return ee.ImageCollection(groups).map(_mosaic).sort("system:time_start")


def _solar_day(image: ee.Image, path):
    """The date of a Landsat overpass by the local clock of its WRS path (longitude of the path at the equator):
    the daytime pass is near 10 h, never near midnight, while in UTC it is over eastern Australia."""
    hours = ee.Number(-64.6).subtract(ee.Number(path).subtract(1).multiply(1.5451)).divide(15)
    return ee.Date(image.get("system:time_start")).advance(hours, "hour").format("YYYY-MM-dd")


def _landsat_overpass(image: ee.Image):
    path = ee.Number(image.get("WRS_PATH"))
    return (ee.String(image.get("SPACECRAFT_ID")).cat("_").cat(path.format("%d")).cat("_")
            .cat(_solar_day(image, path)))


def _l30_overpass(image: ee.Image):
    # LC08_L1TP_193022_20230603_...: platform and path; HLS L30 has no SPACECRAFT_ID. A list starts with the first.
    product = ee.String(image.get("LANDSAT_PRODUCT_ID"))
    path = product.slice(10, 13)
    return product.slice(0, 4).cat("_").cat(path).cat("_").cat(_solar_day(image, ee.Number.parse(path)))


def _s30_overpass(image: ee.Image):
    # T32UQC_20230605T101601: the time is the start of the datatake, the same in every tile
    return ee.String("S30_").cat(ee.String(ee.String(image.get("system:index")).split("_").get(1)))


def _landsat_has_data(image: ee.Image):
    return image.select("QA_PIXEL").bitwiseAnd(1).eq(0)


def _hls_has_data(image: ee.Image):
    return image.select("Fmask").neq(255)


def _one_per_overpass(col: ee.ImageCollection, bands, has_data, overpass) -> ee.ImageCollection:
    """One image per overpass of the raw ``bands``, before any mask: the fill is taken off first, so the fill of
    one scene does not cover the data of another."""

    def _tag(image):
        image = image.select(list(bands))
        return image.updateMask(has_data(image)).set("overpass", overpass(image))

    return _join_and_mosaic(col.map(_tag).sort("system:time_start"), "overpass")


def deduplicate_by_date_orbit(col: ee.ImageCollection) -> ee.ImageCollection:
    """Collapse overlapping Sentinel-2 granules from the same UTC date and orbit into one mosaic.

    Each group is mosaicked into a single image carrying the `'system:time_start'` of its
    first image, and the resulting collection is sorted chronologically.
    """
    def _tag(img):
        day = ee.Date(img.get("system:time_start")).format("YYYY-MM-dd")
        orbit = ee.Algorithms.String(img.get("SENSING_ORBIT_NUMBER"))
        return img.set("date_orbit", ee.String(day).cat("_").cat(orbit))

    return _join_and_mosaic(col.map(_tag), "date_orbit")


def _hls_fmask_clear(image: ee.Image, mask=None, buffer=None, scale: float = 30):
    """Boolean clear-sky mask image from HLS v2.0 Fmask using Zeit's unified classes."""
    from .._qa import HLS_BITS, normalize_mask

    classes = normalize_mask(mask)
    fmask = image.select("Fmask")
    clear = fmask.neq(255)
    bad = sum(HLS_BITS[c] for c in classes)
    if bad:
        clear = clear.And(fmask.bitwiseAnd(bad).eq(0))
    for cls, r in _buffer_radii(buffer, mask, scale).items():
        clear = clear.And(_focal_buffer(_hls_class_hit(fmask, cls), r).eq(0))
    return clear


def apply_hls_mask(image: ee.Image, mask=None, buffer=None, scale: float = 30) -> ee.Image:
    """Apply Zeit's unified Fmask cloud/shadow/cirrus/snow/water mask to an HLS v2.0 image."""
    return image.updateMask(_hls_fmask_clear(image, mask, buffer=buffer, scale=scale))


def get_hls_collection(
    roi: ee.Geometry,
    start_date: str,
    end_date: str,
    *,
    mask=None,
    buffer=None,
    scale: float = 30,
    keep_clear_band: bool = False,
    merge_granules: bool = True,
) -> ee.ImageCollection:
    """Merged HLS v2.0 (`NASA/HLS/HLSL30/v002` + `NASA/HLS/HLSS30/v002`) collection masked with Fmask.

    Both collections already store float surface reflectance (the 0.0001 scale is applied at
    Earth Engine ingestion). Selected bands are renamed to ``blue, green, red, nir, swir1, swir2``
    as float32, each image carries ``'hls_sensor'`` (``"L30"`` or ``"S30"``), and the merged
    collection is sorted by ``'system:time_start'``.

    ``merge_granules`` (default True) counts each overpass once: where MGRS tiles overlap, the tiles of one
    pass (S30: one datatake; L30: one platform, WRS path and solar day) become one image **before** the mask and
    its buffer, with the time of the first. L30 and S30 are not joined to each other. False keeps every tile.
    """
    cfg = check_sensor_options("hls", mask=mask, buffer=buffer, scale=scale)
    eff_scale = cfg["scale"]
    out_bands = list(_ROLES)

    def _prepare(image: ee.Image, src_bands, tag: str) -> ee.Image:
        if keep_clear_band:
            fmask = image.select("Fmask")
            fill_ok = fmask.neq(255)
            clear = _hls_fmask_clear(image, mask, buffer=buffer, scale=eff_scale)
            return (
                image.updateMask(fill_ok)
                .addBands(clear.unmask(0).toFloat().rename(_CLEAR_BAND), overwrite=True)
                .select(list(src_bands) + [_CLEAR_BAND], out_bands + [_CLEAR_BAND])
                .toFloat()
                .set("hls_sensor", tag)
            )
        return (
            apply_hls_mask(image, mask, buffer=buffer, scale=eff_scale)
            .select(list(src_bands), out_bands)
            .toFloat()
            .set("hls_sensor", tag)
        )

    def _sensor(name: str, src_bands, tag: str, overpass) -> ee.ImageCollection:
        col = ee.ImageCollection(name).filterBounds(roi).filterDate(start_date, _through(end_date))
        if merge_granules:   # each collection by itself: merging L30 and S30 changes system:index
            col = _one_per_overpass(col, list(src_bands) + ["Fmask"], _hls_has_data, overpass)
        return col.map(lambda img: _prepare(img, src_bands, tag))

    l30 = _sensor(_HLS_L30_COLLECTION, _HLS_L30_BANDS, "L30", _l30_overpass)
    s30 = _sensor(_HLS_S30_COLLECTION, _HLS_S30_BANDS, "S30", _s30_overpass)
    return l30.merge(s30).sort("system:time_start")


def _pick_s1_orbit(passes: dict) -> tuple:
    """The (orbit, pass) with the most passes (then the most images, then the lowest orbit number), as
    ``zeit.build_time_series(relative_orbit="auto")``. ``passes``: {(orbit, pass): [pass id of each image]}."""
    return max(sorted(passes), key=lambda k: (len(set(passes[k])), len(passes[k]), -k[0]))


def get_sentinel1_collection(
    roi: ee.Geometry,
    start_date: str,
    end_date: str,
    *,
    relative_orbit=None,
    orbit_state: str = None,
    merge_slices: bool = True,
) -> ee.ImageCollection:
    """Sentinel-1 GRD in linear power (`COPERNICUS/S1_GRD_FLOAT`): IW mode, VV and VH at 10 m.

    The values are sigma0 as Earth Engine prepares it (calibrated and terrain corrected, without
    radiometric terrain flattening); what is not positive is masked. Each image carries
    ``'relative_orbit'`` and ``'orbit_state'`` (``"ascending"`` or ``"descending"``), and the
    collection is sorted by ``'system:time_start'``. It asks Earth Engine once for the orbits of
    the images found (``getInfo``).

    Args:
        roi (ee.Geometry): Region of interest.
        start_date (str): Start date (YYYY-MM-DD).
        end_date (str): End date (YYYY-MM-DD), included.
        relative_orbit (int or str, optional): A relative orbit number (1 to 175), or ``"auto"``
            for the orbit and pass with the most passes. None keeps them all, with a warning when
            there is more than one combination.
        orbit_state (str, optional): ``"ascending"`` or ``"descending"``.
        merge_slices (bool): A pass is cut into slices; join those of one pass (same platform and
            datatake) into one image, with the time of the first (default).
    """
    from ..cube import _check_orbit, _orbit_label

    relative_orbit, orbit_state = _check_orbit(relative_orbit, orbit_state)
    col = (
        ee.ImageCollection(_S1_COLLECTION)
        .filterBounds(roi)
        .filterDate(start_date, _through(end_date))
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .filter(ee.Filter.eq("resolution_meters", 10))
    )
    if relative_orbit is not None and relative_orbit != "auto":
        col = col.filter(ee.Filter.eq("relativeOrbitNumber_start", relative_orbit))
    if orbit_state is not None:
        col = col.filter(ee.Filter.eq("orbitProperties_pass", orbit_state.upper()))

    found = ee.Dictionary({
        "orbit": col.aggregate_array("relativeOrbitNumber_start"),
        "state": col.aggregate_array("orbitProperties_pass"),
        "id": col.aggregate_array("system:index"),
    }).getInfo()
    if not found["id"]:
        wanted = "" if relative_orbit in (None, "auto") else f", relative orbit {relative_orbit}"
        wanted += "" if orbit_state is None else f", {orbit_state}"
        raise ValueError(f"No Sentinel-1 IW VV+VH image in {_S1_COLLECTION} for this area from {start_date} to "
                         f"{end_date}{wanted}.")
    passes = {}
    for orbit, state, index in zip(found["orbit"], found["state"], found["id"]):
        # S1A_IW_GRDH_1SDV_<start>_<end>_<orbit>_<datatake>_<id>: the slices of a pass share platform and datatake
        parts = index.split("_")
        passes.setdefault((int(orbit), state.lower()), []).append((parts[0], parts[7]))

    if relative_orbit == "auto":
        best = _pick_s1_orbit(passes)
        print(f"relative_orbit='auto': orbit {_orbit_label(best)} ({len(set(passes[best]))} passes, "
              f"{len(passes[best])} of {len(found['id'])} images kept)")
        col = (col.filter(ee.Filter.eq("relativeOrbitNumber_start", best[0]))
               .filter(ee.Filter.eq("orbitProperties_pass", best[1].upper())))
    elif len(passes) > 1:
        counts = ", ".join(f"{_orbit_label(k)}: {len(set(v))} passes" for k, v in sorted(passes.items()))
        warnings.warn(f"The series mixes Sentinel-1 orbits ({counts}). The backscatter depends on the viewing "
                      "geometry: use relative_orbit='auto' or a relative orbit number.", stacklevel=2)

    def _prepare(image: ee.Image) -> ee.Image:
        bands = image.select(list(_S1_BANDS)).toFloat()
        parts = ee.String(image.get("system:index")).split("_")
        return (
            bands.updateMask(bands.gt(0))  # before the mosaic: a zero border of a slice must not cover the other
            .set("relative_orbit", image.get("relativeOrbitNumber_start"))
            .set("orbit_state", ee.String(image.get("orbitProperties_pass")).toLowerCase())
            .set("pass_id", ee.String(parts.get(0)).cat("_").cat(ee.String(parts.get(7))))
        )

    col = col.map(_prepare).sort("system:time_start")
    if not merge_slices:
        return col

    return _join_and_mosaic(col, "pass_id", keep=("relative_orbit", "orbit_state"))


def get_sensor_collection(
    roi: ee.Geometry,
    start_date: str,
    end_date: str,
    *,
    sensor: str = "landsat",
    mask=None,
    harmonize: str = None,
    fit: str = "rma",
    cloud=None,
    cs_band: str = "cs_cdf",
    cs_threshold: float = 0.60,
    nir=None,
    buffer=None,
    scale=None,
    keep_clear_band: bool = False,
    relative_orbit=None,
    orbit_state: str = None,
) -> ee.ImageCollection:
    """Return the masked Earth Engine ImageCollection for the requested sensor."""
    cfg = check_sensor_options(
        sensor,
        mask=mask,
        harmonize=harmonize,
        fit=fit,
        cloud=cloud,
        cs_band=cs_band,
        cs_threshold=cs_threshold,
        nir=nir,
        scale=scale,
        buffer=buffer,
        relative_orbit=relative_orbit,
        orbit_state=orbit_state,
    )
    if cfg["sensor"] == "sentinel1":
        return get_sentinel1_collection(roi, start_date, end_date, relative_orbit=cfg["relative_orbit"],
                                        orbit_state=cfg["orbit_state"])
    if cfg["sensor"] == "landsat":
        return get_harmonized_collection(
            roi,
            start_date,
            end_date,
            mask=mask,
            harmonize=harmonize,
            fit=fit,
            buffer=buffer,
            scale=cfg["scale"],
            keep_clear_band=keep_clear_band,
        )
    if cfg["sensor"] == "hls":
        return get_hls_collection(
            roi,
            start_date,
            end_date,
            mask=mask,
            buffer=buffer,
            scale=cfg["scale"],
            keep_clear_band=keep_clear_band,
        )
    return get_sentinel2_collection(
        roi,
        start_date,
        end_date,
        cloud="cs_plus" if cloud is None else cloud,
        cs_band=cfg["cs_band"],
        cs_threshold=cfg["cs_threshold"],
        nir=cfg["nir"],
        mask=mask,
        buffer=buffer,
        scale=cfg["scale"],
        keep_clear_band=keep_clear_band,
    )
