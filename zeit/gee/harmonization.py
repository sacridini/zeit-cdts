import warnings

import ee

_COMMON_BANDS = ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7']
_ROLES = ('blue', 'green', 'red', 'nir', 'swir1', 'swir2')
# Collection 2 Level 2 digital number -> reflectance: reflectance = _DN_SCALE * DN + _DN_OFFSET
_DN_SCALE, _DN_OFFSET = 2.75e-05, -0.2


def apply_cloud_mask(image: ee.Image, mask=None) -> ee.Image:
    """
    Applies a cloud mask using the QA_PIXEL band.

    Args:
        image (ee.Image): Landsat Collection 2 Level 2 image.
        mask (optional): ``None`` masks QA_PIXEL bits 3 (cloud) and 4 (cloud shadow) only.
            Otherwise the classes to mask, names of ``zeit.cube.MASK_CLASSES`` ("cloud",
            "shadow", "cirrus", "snow", "water"; a name or a sequence), with the bits of the
            STAC builders (``zeit.build_annual_composites``): fill (bit 0) always, "cloud"
            is dilated cloud and cloud (bits 1 and 3) and requires the clear bit 6,
            "shadow" bit 4, "cirrus" bit 2, "snow" bit 5, "water" bit 7.

    Returns:
        ee.Image: Cloud-masked image.
    """
    qa = image.select('QA_PIXEL')
    if mask is None:
        # Bits 3 (cloud), 4 (cloud shadow)
        cloud_shadow_bitmask = (1 << 4)
        clouds_bitmask = (1 << 3)

        clear = (qa.bitwiseAnd(cloud_shadow_bitmask).eq(0)
                 .And(qa.bitwiseAnd(clouds_bitmask).eq(0)))
        return image.updateMask(clear)

    from ..cube import _LANDSAT_BITS, _normalize_mask

    mask = _normalize_mask(mask)
    bad = 1 | sum(b for k, b in _LANDSAT_BITS.items() if k in mask)
    clear = qa.bitwiseAnd(bad).eq(0)
    if "cloud" in mask:
        clear = clear.And(qa.bitwiseAnd(1 << 6).gt(0))
    return image.updateMask(clear)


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
                              harmonize: str = None, fit: str = "rma") -> ee.ImageCollection:
    """
    Landsat 5, 7, 8 and 9 Collection 2 surface reflectance as one cloud-masked collection, with
    the bands of Landsat 5/7 renamed as Landsat 8/9's (SR_B2 blue ... SR_B7 SWIR2). By default the
    reflectance is not adjusted between sensors: Collection 2 is used across them as it comes
    (Earth Engine's FAQ on cross-sensor harmonization).

    Args:
        roi (ee.Geometry): Region of interest.
        start_date (str): Start date (YYYY-MM-DD).
        end_date (str): End date (YYYY-MM-DD).
        mask (optional): Classes to mask, as in `apply_cloud_mask` (None: bits 3 and 4).
        harmonize (str, optional): ``"oli_to_etm"`` adjusts Landsat 8/9 to ETM+ and
            ``"etm_to_oli"`` Landsat 5/7 to OLI, with the lines of Roy et al. (2016)
            (``zeit._bandpass.roy_2016_lines``) applied to the reflectance, folded into the
            digital numbers the collection holds. None leaves them as they come.
        fit (str): ``"rma"`` (default) or ``"ols"``, the regression of Roy et al.'s lines.

    Returns:
        ee.ImageCollection: The cloud-masked Landsat collection, SR_B2 ... SR_B7.
    """
    common_bands = _COMMON_BANDS
    mask = check_mask_harmonize(mask, harmonize, fit)
    slopes = intercepts = None
    if harmonize is not None:
        slopes, intercepts = _roy_dn_lines(harmonize, fit)

    def adjust(img: ee.Image) -> ee.Image:
        # The line on the six bands; the image keeps its properties (system:time_start...).
        adjusted = img.select(common_bands).multiply(ee.Image.constant(slopes)).add(ee.Image.constant(intercepts))
        return img.addBands(adjusted, None, True)

    def masked(image: ee.Image) -> ee.Image:
        return apply_cloud_mask(image, mask)

    l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterBounds(roi).filterDate(start_date, end_date)
    l9 = ee.ImageCollection("LANDSAT/LC09/C02/T1_L2").filterBounds(roi).filterDate(start_date, end_date)

    oli = l8.merge(l9).map(masked).select(common_bands).map(lambda img: img.toFloat())
    if harmonize == "oli_to_etm":
        oli = oli.map(adjust)

    l5 = ee.ImageCollection("LANDSAT/LT05/C02/T1_L2").filterBounds(roi).filterDate(start_date, end_date)
    l7 = ee.ImageCollection("LANDSAT/LE07/C02/T1_L2").filterBounds(roi).filterDate(start_date, end_date)
    
    def rename_etm(image: ee.Image) -> ee.Image:
        etm_bands = ['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7']
        oli_bands = ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7']
        return image.select(etm_bands, oli_bands).toFloat()
    
    etm = l5.merge(l7).map(masked).map(rename_etm)
    if harmonize == "etm_to_oli":
        etm = etm.map(adjust)

    # Merge and sort by time
    return oli.merge(etm).sort('system:time_start')
