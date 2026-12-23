"""The nodata value of an array, for the functions that also take maps of integers."""
from typing import Any

import numpy as np
import xarray as xr


def nodata_of(da: xr.DataArray, encoded: bool = False) -> Any:
    """``da.rio.nodata``, or None for integers whose attributes say NaN.

    A map made from a float cube, such as ``(vv < -14).astype("uint8")``, keeps the cube's NaN in its attributes, and
    rioxarray raises an error when it converts it to the type of the map. No integer is missing in it.
    ``encoded``: the value a file of ``da`` had, if its missing pixels were masked as it was read."""
    if da.dtype.kind in "iub":
        for where in (da.attrs, da.encoding):
            value = where.get("_FillValue", where.get("missing_value", where.get("nodata")))
            if isinstance(value, (float, np.floating)) and np.isnan(value):
                return None
    if encoded and da.rio.encoded_nodata is not None:
        return da.rio.encoded_nodata
    return da.rio.nodata
