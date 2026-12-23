"""A FORCE ``.prm`` of the time series analysis (``++PARAM_TSA_START++``): read, validated and turned into a plan of Zeit calls.

``read_force_prm`` reads the file as FORCE 3.11.00 does (David Frantz, GPL-3.0-or-later, https://github.com/davidfrantz/force:
``parse_param_higher`` of ``higher-level/param-hl.c``, ``parse_parameter`` and the ``check_*_par`` of
``cross-level/param-cl.c``), types every value, and refuses what Zeit cannot do **before anything runs**: every key of the TSA
block of ``param-hl.c`` is in ``PARAMETERS`` with its state (supported, ignored because it changes no product, or unsupported and
refused when it asks for something other than the default), so that no parameter is dropped in silence. ``plan_force_tsa`` turns
the validated file into a ``ForceTsaPlan``: for each index the steps (public Zeit functions with the arguments that reproduce
FORCE's module) that go from the ARD to the products ``zeit.save_force_tsa`` writes. The plan does not run anything; the
executor (``zeit.force_tsa``) walks it tile by tile.

Copyright (C) 2013-2022 David Frantz, FORCE, GPL-3.0-or-later (https://github.com/davidfrantz/force).
"""

import datetime as _dt
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from ._force_ard import FORCE_RADAR, FORCE_SENSORS, _CUM

_FLT_MAX = 3.4028234663852886e38
_INT_MAX = 2147483647
_REQUIRED = object()                       # no default: the file must have the key

SUPPORTED, IGNORED, UNSUPPORTED = "supported", "ignored", "unsupported"

# ---- FORCE's enumerations (cross-level/enum-cl.c) ----------------------------------------------------------------------------
_QAI = ("NODATA", "CLOUD_OPAQUE", "CLOUD_BUFFER", "CLOUD_CIRRUS", "CLOUD_SHADOW", "SNOW", "WATER", "AOD_FILL", "AOD_HIGH",
        "AOD_INT", "SUBZERO", "SATURATION", "SUN_LOW", "ILLUMIN_NONE", "ILLUMIN_POOR", "ILLUMIN_LOW", "SLOPED", "WVP_NONE")
_STA = (("MIN", "MAX", "RNG", "IQR", "AVG", "STD", "SKW", "KRT") + tuple(f"Q{q:02d}" for q in range(1, 100)) + ("NUM",))
_POL = ("DEM", "DLM", "DPS", "DSS", "DMS", "DES", "DEV", "DAV", "DLV", "LTS", "LGS", "LGV", "VEM", "VLM", "VPS", "VSS", "VMS",
        "VES", "VEV", "VAV", "VLV", "VBL", "VGA", "VSA", "VPA", "VGM", "VGV", "DPY", "DPV", "IST", "IBL", "IBT", "IGS", "IRR",
        "IFR", "RAR", "RAF", "RMR", "RMF")
_ENUMS: Dict[str, Tuple[str, ...]] = {
    "STD": ("NONE", "NORMALIZE", "CENTER"),
    "FMT": ("ENVI", "GTiff", "COG", "JPEG", "CUSTOM"),
    "READ_ERR": ("STOP", "SKIP", "YOLO"),
    "QAI": _QAI,
    "INT": ("NONE", "LINEAR", "MOVING", "RBF", "HARMONIC"),
    "STA": _STA,
    "POL": _POL,
    "TAIL": ("LEFT", "TWO", "RIGHT"),
    "UDF": ("PIXEL", "CHUNK"),
}
_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_DEFAULT_QAI = ("NODATA", "CLOUD_OPAQUE", "CLOUD_BUFFER", "CLOUD_CIRRUS", "CLOUD_SHADOW", "SNOW", "SUBZERO", "SATURATION")


class ForcePrmError(ValueError):
    """The ``.prm`` cannot be read or is not valid for FORCE either; ``problems`` lists each one."""

    def __init__(self, message: str, problems: Sequence[str] = ()):
        super().__init__(message)
        self.problems = list(problems)


class ForcePrmUnsupported(ForcePrmError):
    """The ``.prm`` is valid but asks for something Zeit does not do; ``unsupported`` lists ``(key, value, reason)``."""

    def __init__(self, message: str, unsupported: Sequence[Tuple[str, str, str]] = ()):
        super().__init__(message, [f"{k} = {v}: {r}" for k, v, r in unsupported])
        self.unsupported = list(unsupported)


# ---- the table of the TSA block's keys ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Parameter:
    """One key of the TSA block of ``param-hl.c``: its type and range as FORCE registers it, FORCE's template default, and what
    Zeit does with it."""
    name: str
    kind: str                                   # int float bool enum date char intvec floatvec enumvec datevec charvec
    default: Any
    status: str                                 # SUPPORTED, IGNORED or UNSUPPORTED (refused when active and not the default)
    how: str                                    # how it is handled (supported), why it changes nothing (ignored) or what is missing
    lo: Optional[float] = None
    hi: Optional[float] = None
    n: Optional[int] = None                     # exact number of values of a vector (None: one or more)
    enum: Optional[str] = None
    active: Optional[Callable[["ForcePrm"], bool]] = None      # when False the key is not read by FORCE: it changes nothing
    refuse: Optional[Callable[["ForcePrm", Any], Optional[str]]] = None   # a value Zeit cannot do (the reason), else None


PARAMETERS: Dict[str, Parameter] = {}


def _row(name: str, kind: str, default: Any, status: str, how: str, **kw: Any) -> None:
    PARAMETERS[name] = Parameter(name, kind, default, status, how, **kw)


def _on(key: str, value: Any) -> Callable[["ForcePrm"], bool]:
    return lambda p: p[key] == value


def _sma(p: "ForcePrm") -> bool:
    return "SMA" in p["INDEX"]


def _pyp(p: "ForcePrm") -> bool:
    return bool(p["OUTPUT_PYP"]) and p["FILE_PYTHON"] is not None


def _rsp(p: "ForcePrm") -> bool:
    return bool(p["OUTPUT_RSP"]) and p["FILE_RSTATS"] is not None


def _build_table() -> None:
    S, I, U = SUPPORTED, IGNORED, UNSUPPORTED

    # INPUT/OUTPUT DIRECTORIES, MASKING (register_higher)
    _row("DIR_LOWER", "char", _REQUIRED, S, "root of zeit.load_force_ard (the ARD datacube)")
    _row("DIR_HIGHER", "char", _REQUIRED, S, "root of zeit.save_force_tsa (created if needed)")
    _row("DIR_PROVENANCE", "char", None, I, "FORCE writes the list of the input files there; Zeit writes no provenance file")
    _row("DIR_MASK", "char", None, U, "the analysis mask (a binary raster per tile) is not applied")
    _row("BASE_MASK", "char", None, U, "the analysis mask is not applied (only read with DIR_MASK)", active=lambda p: p["DIR_MASK"] is not None)
    _row("READ_ERROR_MASK", "enum", "SKIP", I, "only about the analysis mask (DIR_MASK), which Zeit refuses", enum="READ_ERR")
    # OUTPUT OPTIONS
    _row("OUTPUT_FORMAT", "enum", "GTiff", S, "save_force_tsa writes FORCE's GTiff (ZSTD, predictor 2, BigTIFF, 256 x 256 blocks)",
         enum="FMT", refuse=lambda p, v: None if v == "GTiff" else f"{v} is not written (only GTiff)")
    _row("FILE_OUTPUT_OPTIONS", "char", None, I, "GDAL options file, only read with OUTPUT_FORMAT = CUSTOM, which Zeit refuses")
    _row("OUTPUT_INITIALIZE", "bool", True, I, "FORCE pre-fills sparse outputs; Zeit writes each whole file")
    _row("OUTPUT_EXPLODE", "bool", False, U, "one file per band is not written (save_force_tsa writes the multi-band files)")
    _row("OUTPUT_SUBFOLDERS", "bool", False, S, "save_force_tsa(subfolders=)")
    _row("FAIL_IF_EMPTY", "bool", False, S, "a tile that reads no observation is an error instead of a warning (the executor)")
    # PARALLEL PROCESSING
    _row("NTHREAD_READ", "int", 8, I, "Zeit reads through dask under the threads of n_jobs", lo=1, hi=_INT_MAX)
    _row("NTHREAD_COMPUTE", "int", 22, S, "an upper bound of n_jobs: the executor uses min(n_jobs, NTHREAD_COMPUTE) and Zeit's thread cap applies", lo=1, hi=_INT_MAX)
    _row("NTHREAD_WRITE", "int", 4, I, "save_force_tsa writes tile by tile under n_jobs", lo=1, hi=_INT_MAX)
    _row("STREAMING", "bool", True, I, "FORCE's read/compute/write overlap; the executor schedules its own")
    _row("PRETTY_PROGRESS", "bool", True, I, "how FORCE prints its progress")
    # PROCESSING EXTENT AND RESOLUTION
    _row("X_TILE_RANGE", "intvec", (0, 0), S, "x_tiles= of load_force_ard (with FILE_TILE the tiles must pass both)", lo=-999, hi=9999, n=2)
    _row("Y_TILE_RANGE", "intvec", (0, 0), S, "y_tiles= of load_force_ard", lo=-999, hi=9999, n=2)
    _row("FILE_TILE", "char", None, S, "tiles= of load_force_ard (the .til allow-list)")
    _row("CHUNK_SIZE", "floatvec", None, S, "the executor's block size (only memory: the results do not depend on it)", lo=0, hi=_FLT_MAX, n=2)
    _row("RESOLUTION", "float", 10.0, S, "must be the pixel size of the ARD (checked when it runs); FORCE would resample (nearest)", lo=0, hi=_FLT_MAX)
    _row("REDUCE_PSF", "bool", False, U, "the point-spread-function degradation of finer data to RESOLUTION is not implemented")
    _row("USE_L2_IMPROPHE", "bool", False, U, "the ImproPhe-enhanced Level 2 products are not read")
    # SENSOR ALLOW-LIST
    _row("SENSORS", "charvec", _REQUIRED, S, "sensors= of load_force_ard (sensors of FORCE's sensors.json, optical or radar, not both)")
    _row("TARGET_SENSOR", "char", None, S, "target= of save_force_tsa (the <TARGET> of the file names); derived from SENSORS when missing")
    _row("PRODUCT_TYPE_MAIN", "char", "BOA", S, "product= of load_force_ard (the files with this in their names; radar ARD is SIG)")
    _row("PRODUCT_TYPE_QUALITY", "char", "QAI", S, "quality= of load_force_ard (NULL: no quality file, only the no data of the files)")
    _row("READ_ERROR_PRIMARY", "enum", "SKIP", S, "SKIP: a tile that fails is reported and the batch goes on; STOP: the batch stops",
         enum="READ_ERR", refuse=lambda p, v: "YOLO (go on with a failed read) is not done" if v == "YOLO" else None)
    _row("SPECTRAL_ADJUST", "bool", False, S, "zeit.spectral_adjust after the filters, as FORCE")
    # QAI SCREENING
    _row("SCREEN_QAI", "enumvec", _DEFAULT_QAI, S, "flags= of load_force_ard (zeit.qa_mask(..., 'force', flags=))", enum="QAI")
    _row("ABOVE_NOISE", "float", 0.0, S, "above_noise= of load_force_ard (zeit.screen_noise)", lo=0, hi=_FLT_MAX)
    _row("BELOW_NOISE", "float", 0.0, S, "below_noise= of load_force_ard (zeit.screen_noise)", lo=0, hi=_FLT_MAX)
    # PROCESSING TIMEFRAME
    _row("DATE_RANGE", "datevec", _REQUIRED, S, "start=/end= of load_force_ard; start/end of the TSI grid; the file names", n=2)
    _row("DOY_RANGE", "intvec", (1, 365), S, "doy= of load_force_ard; the file names", lo=1, hi=365, n=2)
    _row("DATE_IGNORE_LANDSAT_7", "date", _dt.date(2099, 12, 31), S, "ignore_landsat7_after= of load_force_ard")
    # SPECTRAL INDEX
    _row("INDEX", "charvec", _REQUIRED, S, "the index of FORCE's indices.json (INDEX_TABLE) or a band of the sensors; one chain per index")
    _row("STANDARDIZE_TSS", "enum", "NONE", S, "zeit.standardize of the written TSS", enum="STD")
    _row("OUTPUT_TSS", "bool", False, S, "TSS of save_force_tsa")
    # SPECTRAL MIXTURE ANALYSIS
    _row("FILE_ENDMEM", "char", None, U, "FORCE's SMA (an endmember file, shade normalization) is not reproduced; INDEX = SMA is refused", active=_sma)
    _row("SMA_SUM_TO_ONE", "bool", True, U, "SMA is not reproduced", active=_sma)
    _row("SMA_NON_NEG", "bool", True, U, "SMA is not reproduced", active=_sma)
    _row("SMA_SHD_NORM", "bool", True, U, "SMA is not reproduced", active=_sma)
    _row("SMA_ENDMEMBER", "int", 1, U, "SMA is not reproduced", lo=0, hi=_INT_MAX, active=_sma)
    _row("OUTPUT_RMS", "bool", False, U, "SMA is not reproduced", active=_sma)
    # INTERPOLATION PARAMETERS
    _row("INTERPOLATE", "enum", "NONE", S, "zeit.interpolate(method=, calendar='force'); NONE: the TSI is the TSS", enum="INT")
    _row("MOVING_MAX", "int", 16, S, "window= of interpolate (INTERPOLATE = MOVING)", lo=1, hi=365)
    _row("RBF_SIGMA", "intvec", (8, 16, 32), S, "sigma= of interpolate (INTERPOLATE = RBF; Zeit needs them increasing)", lo=1, hi=365,
         refuse=lambda p, v: ("the sigmas must increase" if p["INTERPOLATE"] == "RBF" and list(v) != sorted(v) else None))
    _row("RBF_CUTOFF", "float", 0.95, S, "cutoff= of interpolate (Zeit needs it above 0)", lo=0, hi=1,
         refuse=lambda p, v: ("a cutoff of 0 keeps no kernel" if p["INTERPOLATE"] == "RBF" and v <= 0 else None))
    _row("HARMONIC_TREND", "bool", True, S, "trend= of interpolate (INTERPOLATE = HARMONIC)")
    _row("HARMONIC_MODES", "int", 3, S, "modes= of interpolate (INTERPOLATE = HARMONIC)", lo=1, hi=3)
    _row("HARMONIC_FIT_RANGE", "datevec", (_dt.date(2015, 1, 1), _dt.date(2017, 12, 31)), S, "fit= of interpolate; where the NRT starts", n=2)
    _row("OUTPUT_NRT", "bool", False, S, "NRT of save_force_tsa: the TSS minus the harmonic prediction after the fit range")
    _row("INT_DAY", "int", 16, S, "step= of interpolate", lo=1, hi=_INT_MAX)
    _row("STANDARDIZE_TSI", "enum", "NONE", S, "zeit.standardize of the written TSI", enum="STD")
    _row("OUTPUT_TSI", "bool", False, S, "TSI of save_force_tsa")
    # PYTHON AND R UDF PLUG-INS
    _row("FILE_PYTHON", "char", None, U, "Python user-defined functions are not run (refused with OUTPUT_PYP = TRUE; FORCE itself "
         "ignores the file otherwise, with a warning)", active=_pyp)
    _row("PYTHON_TYPE", "enum", "PIXEL", U, "Python user-defined functions are not run", enum="UDF", active=_pyp)
    _row("OUTPUT_PYP", "bool", False, U, "Python user-defined functions are not run",
         refuse=lambda p, v: "the Python UDF is not run" if v and p["FILE_PYTHON"] is not None else None)
    _row("FILE_RSTATS", "char", None, U, "R user-defined functions are not run (refused with OUTPUT_RSP = TRUE; FORCE itself "
         "ignores the file otherwise, with a warning)", active=_rsp)
    _row("RSTATS_TYPE", "enum", "PIXEL", U, "R user-defined functions are not run", enum="UDF", active=_rsp)
    _row("OUTPUT_RSP", "bool", False, U, "R user-defined functions are not run",
         refuse=lambda p, v: "the R UDF is not run" if v and p["FILE_RSTATS"] is not None else None)
    # SPECTRAL TEMPORAL METRICS
    _row("OUTPUT_STM", "bool", False, S, "STM of save_force_tsa")
    _row("STM", "enumvec", ("Q25", "Q50", "Q75", "AVG", "STD"), S, "metrics= of temporal_metrics, in this order", enum="STA")
    # FOLDING PARAMETERS
    _row("FOLD_TYPE", "enum", "AVG", S, "the statistic of temporal_metrics(by=) (trend and change of SKW or KRT folds are refused)", enum="STA")
    _row("STANDARDIZE_FOLD", "enum", "NONE", S, "zeit.standardize of the written folds", enum="STD")
    for code in ("FBY", "FBQ", "FBM", "FBW", "FBD"):
        _row(f"OUTPUT_{code}", "bool", False, S, f"{code} of save_force_tsa (temporal_metrics by period of the TSI)")
    for code in ("TRY", "TRQ", "TRM", "TRW", "TRD"):
        _row(f"OUTPUT_{code}", "bool", False, S, f"{code} of save_force_tsa (zeit.linear_trend of the fold)")
    for code in ("CAY", "CAQ", "CAM", "CAW", "CAD"):
        _row(f"OUTPUT_{code}", "bool", False, S, f"{code} of save_force_tsa (zeit.cat of the fold)")
    # LAND SURFACE PHENOLOGY, POLAR
    _row("POL_START_THRESHOLD", "float", 0.2, S, "start= of polar_metrics", lo=0.01, hi=0.99)
    _row("POL_MID_THRESHOLD", "float", 0.5, S, "mid= of polar_metrics", lo=0.01, hi=0.99)
    _row("POL_END_THRESHOLD", "float", 0.8, S, "end= of polar_metrics", lo=0.01, hi=0.99)
    _row("POL_ADAPTIVE", "bool", True, S, "adaptive= of polar_metrics")
    _row("POL", "enumvec", ("VSS", "VPS", "VES", "VSA", "RMR", "IGS"), S, "metrics= of polar_metrics", enum="POL")
    _row("STANDARDIZE_POL", "enum", "NONE", I, "FORCE 3.11.00 reads it and never uses it (standardize-hl.c standardizes TSS, TSI and "
         "the folds only); Zeit does the same", enum="STD")
    _row("OUTPUT_PCT", "bool", False, S, "PCX and PCY of save_force_tsa (zeit.polar_coordinates)")
    _row("OUTPUT_POL", "bool", False, S, "<METRIC>-POL of save_force_tsa")
    _row("OUTPUT_TRO", "bool", False, S, "<METRIC>-TRO of save_force_tsa (zeit.linear_trend of each polar metric)")
    _row("OUTPUT_CAO", "bool", False, S, "<METRIC>-CAO of save_force_tsa (zeit.cat of each polar metric)")
    # TREND PARAMETERS
    _row("TREND_TAIL", "enum", "TWO", S, "tail= of linear_trend and cat", enum="TAIL")
    _row("TREND_CONF", "float", 0.95, S, "conf= of linear_trend and cat (Zeit needs it between 0 and 1, exclusive)", lo=0, hi=1,
         refuse=lambda p, v: "Zeit's trend needs 0 < conf < 1" if (v <= 0 or v >= 1) and _trend_asked(p) else None)
    _row("CHANGE_PENALTY", "bool", False, S, "penalty= of cat")
    # ADAPTIVE DATE RANGE (register_adr)
    _row("ADAPTIVE_RANGE", "bool", False, U, "the per-pixel adaptive date range is not implemented")
    _row("DIR_ADAPTIVE_RANGE", "char", None, U, "the adaptive date range is not implemented", active=_on("ADAPTIVE_RANGE", True))
    _row("BASE_ADAPTIVE_RANGE", "charvec", (None, None), U, "the adaptive date range is not implemented", n=2,
         active=_on("ADAPTIVE_RANGE", True))
    _row("ADAPTIVE_RANGE_NODATA", "int", -9999, U, "the adaptive date range is not implemented", lo=-32768, hi=32767,
         active=_on("ADAPTIVE_RANGE", True))
    _row("ADAPTIVE_START", "int", 736571, U, "the adaptive date range is not implemented", lo=1, hi=2100 * 365,
         active=_on("ADAPTIVE_RANGE", True))
    _row("READ_ERROR_SECONDARY", "enum", "SKIP", I, "only about the secondary input of the adaptive date range", enum="READ_ERR")


# ---- keys of FORCE versions older than 3.11 ---------------------------------------------------------------------------------

# The 14 keys the TSA block had before 3.11 and the 3.11.00 source does not have (checked against param-hl.c): the SPLITS-based
# land surface phenology (LSP) and the old block size. They are accepted only while no LSP product is asked for.
LEGACY_OUTPUTS = ("OUTPUT_LSP", "OUTPUT_SPL", "OUTPUT_TRP", "OUTPUT_CAP")
LEGACY_KEYS = ("BLOCK_SIZE", "LSP", "LSP_DOY_PREV_YEAR", "LSP_DOY_NEXT_YEAR", "LSP_HEMISPHERE", "LSP_N_SEGMENT",
               "LSP_AMP_THRESHOLD", "LSP_MIN_VALUE", "LSP_MIN_AMPLITUDE", "STANDARDIZE_LSP") + LEGACY_OUTPUTS

_MODULE_NAMES = {
    "LEVEL2": "force-level2 (Level 2 processing)", "LEVEL3": "force-higher-level, Level 3 (BAP composites)",
    "CSO": "force-higher-level, clear-sky observations", "CFIMP": "force-higher-level, continuous field ImproPhe",
    "L2IMP": "force-higher-level, Level 2 ImproPhe", "ML": "force-higher-level, machine learning prediction",
    "SMP": "force-higher-level, sampling", "TXT": "force-higher-level, texture", "LSM": "force-higher-level, landscape metrics",
    "LIB": "force-higher-level, library completeness", "UDF": "force-higher-level, user-defined functions",
    "TRAIN": "force-train (machine learning training)", "SYNTHMIX": "force-synthmix",
}


def _trend_asked(p: "ForcePrm") -> bool:
    return any(p[f"OUTPUT_{c}"] for c in ("TRY", "TRQ", "TRM", "TRW", "TRD", "CAY", "CAQ", "CAM", "CAW", "CAD", "TRO", "CAO"))


# ---- reading ----------------------------------------------------------------------------------------------------------------

def _fmt(v: Any) -> str:
    """A typed value as the ``.prm`` writes it."""
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, _dt.date):
        return v.isoformat()
    if isinstance(v, (tuple, list)):
        return " ".join(_fmt(x) for x in v)
    return str(v)


def _date(token: str) -> _dt.date:
    m = _DATE_RE.match(token)
    if m is None:
        raise ValueError(f"{token!r} is not a date YYYY-MM-DD")
    try:
        d = _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        raise ValueError(f"{token!r} is not a date YYYY-MM-DD") from None
    if not (_dt.date(1900, 1, 1) <= d <= _dt.date(2099, 12, 31)):
        raise ValueError(f"{token!r} is out of bounds [1900-01-01,2099-12-31]")
    return d


def _one(p: Parameter, token: str) -> Any:
    """One token as the type of ``p`` (``ValueError`` with the reason)."""
    k = p.kind.replace("vec", "")
    if k == "int":
        try:
            v: Any = int(token)
        except ValueError:
            raise ValueError(f"{token!r} is not an integer") from None
    elif k == "float":
        try:
            v = float(token)
        except ValueError:
            raise ValueError(f"{token!r} is not a number") from None
    elif k == "bool":
        if token not in ("TRUE", "FALSE"):
            raise ValueError(f"{token!r} is out of bounds {{FALSE,TRUE}}")
        return token == "TRUE"
    elif k == "enum":
        if token not in _ENUMS[p.enum]:
            shown = ",".join(_ENUMS[p.enum]) if len(_ENUMS[p.enum]) <= 40 else f"{p.enum} list"
            raise ValueError(f"{token!r} is out of bounds {{{shown}}}")
        return token
    elif k == "date":
        return _date(token)
    else:                                                  # char
        return None if token == "NULL" else token
    if p.lo is not None and not (p.lo <= v <= p.hi):
        raise ValueError(f"{token} is out of bounds [{p.lo:g},{p.hi:g}]")
    return v


def _typed(p: Parameter, tokens: Sequence[str], notes: List[str]) -> Any:
    vector = p.kind.endswith("vec")
    if not vector:
        if len(tokens) > 1:
            notes.append(f"{p.name} has {len(tokens)} values ({' '.join(tokens)}) and takes one: FORCE reads only the first, {tokens[0]}")
        return _one(p, tokens[0])
    if p.n is not None and len(tokens) != p.n:
        raise ValueError(f"has wrong length (expected {p.n}, got {len(tokens)})")
    return tuple(_one(p, t) for t in tokens)


def _tokens(line: str) -> List[str]:
    """The words of a line as ``parse_parameter`` and ``length_par`` split it: cut at the first ``#``, CR or LF, then the
    separators are the space and ``=`` (not the tab)."""
    cut = len(line)
    for ch in "\r\n#":
        i = line.find(ch)
        if i >= 0:
            cut = min(cut, i)
    return [t for t in re.split(r"[ =]+", line[:cut]) if t]


@dataclass
class ForcePrm:
    """The TSA block of a FORCE parameter file, typed: ``prm["INDEX"]`` is ``("NDVI", "EVI")``, ``prm["DATE_RANGE"]`` a pair of
    ``datetime.date``, ``prm["FILE_TILE"]`` ``None`` for ``NULL``.

    ``values`` has every key of the block: the file's, or FORCE's template default for the ones the file lacks (``defaulted``;
    an older FORCE's files lack the keys of newer versions). ``legacy`` has the keys of FORCE versions before 3.11 the file had.
    """
    values: Dict[str, Any]
    given: Tuple[str, ...]
    defaulted: Tuple[str, ...]
    legacy: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    path: Optional[Path] = None
    module: str = "TSA"
    _checked: bool = field(default=False, repr=False)

    def __getitem__(self, key: str) -> Any:
        return self.values[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)

    def __contains__(self, key: str) -> bool:
        return key in self.values

    # -- what Zeit does not do ---------------------------------------------------------------------------------------------
    def _per_key(self) -> List[Tuple[str, str, str]]:
        out = []
        for name, p in PARAMETERS.items():
            if p.active is not None and not p.active(self):
                continue
            v = self.values[name]
            reason = p.refuse(self, v) if p.refuse is not None else None
            if reason is None and p.status == UNSUPPORTED and p.refuse is None and v != p.default:
                reason = p.how
            if reason is not None:
                out.append((name, _fmt(v), reason))
        return out

    def unsupported(self) -> List[Tuple[str, str, str]]:
        """``(key, value, reason)`` for everything the file asks that Zeit does not do."""
        out = self._per_key()
        out += _cross(self)[0]
        for key in LEGACY_OUTPUTS:
            toks = self.legacy.get(key)
            if toks is not None and toks[:1] == ("TRUE",):
                out.append((key, "TRUE", "the SPLITS land surface phenology (LSP) of FORCE before 3.11 is neither in FORCE 3.11 nor in "
                                         "Zeit; use the polar metrics (OUTPUT_POL)"))
        return out

    def errors(self) -> List[str]:
        """What FORCE 3.11.00 itself refuses (``parse_param_higher``)."""
        return _cross(self)[1]

    def ignored(self) -> List[Tuple[str, str, str]]:
        """The keys of the file with a value other than the template's that change nothing in Zeit's products, with the reason (they
        are listed, not dropped), and the keys of older FORCE versions."""
        out = []
        for name in self.given:
            p = PARAMETERS[name]
            if self.values[name] == p.default:
                continue                                     # what the template says asks for nothing
            if p.status == IGNORED:
                out.append((name, _fmt(self.values[name]), p.how))
            elif p.status == UNSUPPORTED and p.active is not None and not p.active(self):
                out.append((name, _fmt(self.values[name]), "FORCE does not read it here; " + p.how))
        for key, toks in self.legacy.items():
            out.append((key, " ".join(toks), "a key of FORCE before 3.11: it has no effect in 3.11"))
        return out

    def warnings_(self) -> List[str]:
        """What a reader would want to know: the notes of the reading plus the warnings of the validation."""
        return list(self.notes) + _cross(self)[2]

    def validate(self, *, warn: bool = True) -> "ForcePrm":
        """Raises ``ForcePrmError`` for what FORCE refuses and ``ForcePrmUnsupported`` (listing all of it) for what Zeit cannot do;
        otherwise warns (once) of what is worth knowing and returns the object."""
        errors = self.errors()
        if errors:
            raise ForcePrmError(f"{self._where()}: {len(errors)} problem(s) FORCE would refuse too:\n  " + "\n  ".join(errors), errors)
        todo = self.unsupported()
        if todo:
            lines = [f"{k} = {v}: {r}" for k, v, r in todo]
            raise ForcePrmUnsupported(f"{self._where()}: {len(todo)} parameter(s) Zeit cannot run, nothing was started:\n  "
                                      + "\n  ".join(lines), todo)
        if warn and not self._checked:
            for w in self.warnings_():
                warnings.warn(f"{self._where()}: {w}", UserWarning, stacklevel=3)
        self._checked = True
        return self

    def _where(self) -> str:
        return str(self.path) if self.path is not None else "the .prm"

    def __str__(self) -> str:
        rows = [f"{k} = {_fmt(self.values[k])}" for k in self.given]
        return f"++PARAM_TSA_START++ ({self._where()}, {len(self.given)} keys)\n" + "\n".join(rows)


def parse_force_prm(text: str, path: Union[str, Path, None] = None) -> ForcePrm:
    """``read_force_prm`` of the text of a file (see there). Raises ``ForcePrmError`` for what FORCE cannot read."""
    where = str(path) if path is not None else "the .prm"
    text = text.lstrip("\ufeff")
    words = text.split()
    if not words:
        raise ForcePrmError(f"{where}: no valid parameter file (it is empty)")
    first = words[0]
    if first != "++PARAM_TSA_START++":
        m = re.fullmatch(r"\+\+PARAM_([A-Z0-9]+)_START\+\+", first)
        if m is None:
            raise ForcePrmError(f"{where}: no valid parameter file: it must start with ++PARAM_TSA_START++, not {first!r}")
        what = _MODULE_NAMES.get(m.group(1), f"module {m.group(1)}")
        raise ForcePrmError(f"{where}: this is a parameter file of {what} (++PARAM_{m.group(1)}_START++), not of the time series "
                            "analysis (++PARAM_TSA_START++)")
    # FORCE reads the first word with fscanf and the rest of the file line by line with fgets
    body = text.lstrip()[len(first):]
    raw: Dict[str, List[str]] = {}
    legacy: Dict[str, Tuple[str, ...]] = {}
    unknown: List[str] = []
    novalue: List[str] = []
    for line in body.splitlines():
        toks = _tokens(line)
        if not toks:
            continue
        key, rest = toks[0], toks[1:]
        if key.startswith("++PARAM_"):
            continue
        if key in PARAMETERS:
            if key in raw:
                continue                                    # the first one wins (``if (params->par[i].set) continue``)
            if not rest:
                novalue.append(key)                         # FORCE leaves it unset and then fails "was not set"
                continue
            raw[key] = rest
        elif key in LEGACY_KEYS:
            legacy.setdefault(key, tuple(rest))
        else:
            unknown.append(key)
    problems: List[str] = []
    seen_unknown = []
    for key in unknown:
        if key not in seen_unknown:
            seen_unknown.append(key)
            problems.append(f"{key!r}: not a parameter of the TSA module of FORCE 3.11.00 (nor one of the older ones Zeit knows)")
    for key in novalue:
        problems.append(f"{key}: no value")
    notes: List[str] = []
    values: Dict[str, Any] = {}
    given: List[str] = []
    for name, p in PARAMETERS.items():
        if name in raw:
            try:
                values[name] = _typed(p, raw[name], notes)
            except ValueError as e:
                problems.append(f"{name}: {e}" if str(e).startswith(("has ", "is ")) else f"{name} = {' '.join(raw[name])}: {e}")
                continue
            given.append(name)
        elif p.default is _REQUIRED:
            if name not in novalue:
                problems.append(f"{name}: not set (it is required)")
        else:
            values[name] = p.default
    for key in LEGACY_OUTPUTS:
        toks = legacy.get(key)
        if toks is not None and (len(toks) < 1 or toks[0] not in ("TRUE", "FALSE")):
            problems.append(f"{key}: {' '.join(toks) or 'no value'!r} is out of bounds {{FALSE,TRUE}}")
    if problems:
        raise ForcePrmError(f"{where}: {len(problems)} problem(s) reading the TSA parameters:\n  " + "\n  ".join(problems), problems)
    defaulted = tuple(n for n in PARAMETERS if n not in raw)
    if "TARGET_SENSOR" in defaulted:
        values["TARGET_SENSOR"] = None                      # derived by the plan (FORCE's template says LNDLG, whatever the sensors)
    prm = ForcePrm(values=values, given=tuple(given), defaulted=defaulted, legacy=legacy, notes=notes,
                   path=Path(path) if path is not None else None)
    if legacy:
        on_text = ", ".join(sorted(legacy))
        prm.notes.append(f"{len(legacy)} key(s) of a FORCE older than 3.11 ({on_text}) are not in 3.11.00 and have no effect")
    left = [n for n in defaulted if n not in ("DIR_PROVENANCE",)]
    if left:
        prm.notes.append(f"{len(left)} key(s) are not in the file and take FORCE's template default: {', '.join(left)}")
    return prm


def read_force_prm(path: Union[str, Path], *, validate: bool = True) -> ForcePrm:
    """Reads the TSA block of a FORCE ``.prm`` into a ``ForcePrm``.

    The syntax is FORCE's (``parse_parameter`` of ``param-cl.c``): the first word is the module tag, a line is ``KEY = value
    value ...`` with the space and ``=`` as separators (a tab is not one), everything after a ``#`` is a comment, the first
    occurrence of a key wins, ``NULL`` is no value, the booleans are ``TRUE`` and ``FALSE``, the dates ``YYYY-MM-DD``. Types,
    ranges and enumerations are checked as ``check_parameter`` does. A file of another module, a key that is not one of the TSA
    module (3.11.00 or older) or an invalid value is a ``ForcePrmError`` that lists them all.

    Keys the file lacks take FORCE's template default (FORCE 3.11.00 would refuse a file without them; older files lack the keys
    of newer versions) and are listed in ``defaulted``. The keys of FORCE before 3.11 (``BLOCK_SIZE``, ``LSP*``,
    ``STANDARDIZE_LSP``, ``OUTPUT_LSP``, ``OUTPUT_SPL``, ``OUTPUT_TRP``, ``OUTPUT_CAP``) are accepted while no ``OUTPUT_*`` of
    them is ``TRUE``, with a warning.

    With ``validate=True`` (the default) everything Zeit cannot run is refused here, before any work: a ``ForcePrmUnsupported``
    with the parameter, its value and the reason, for all of them. ``validate=False`` returns the object anyway (``unsupported()``,
    ``errors()``, ``ignored()`` and ``warnings_()`` say what there is).
    """
    p = Path(path)
    prm = parse_force_prm(p.read_text(encoding="utf-8-sig", errors="replace"), p)
    return prm.validate() if validate else prm


# ---- the indices of FORCE's indices.json ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class IndexSpec:
    """An index of ``misc/runtime-data/indices.json`` and the function of ``index-compute-hl.c`` that computes it. ``bands`` are
    the ones the JSON lists (they are the ones FORCE loads: SAVI lists BLUE although its formula does not use it)."""
    name: str
    kind: str                                   # band, differenced, resistance, tasseled, ... (the function of FORCE)
    bands: Tuple[str, ...]
    params: Dict[str, Any] = field(default_factory=dict)
    unsupported: Optional[str] = None           # why Zeit does not compute it

    @property
    def formula(self) -> str:
        if self.kind == "differenced":
            a, b = self.bands
            return f"({a} - {b}) / ({a} + {b}) x 10000, no data where the sum is 0 or |value| > 1 (index_differenced)"
        if self.kind == "resistance":
            f = self.params["f"]
            return (f"{f[0]} (NIR - RED) / (NIR + {f[1]} RED - {f[2]} BLUE + {f[3]} x 10000) x 10000 (index_resistance)")
        if self.kind == "tasseled":
            return f"the {self.params['component']} of Crist 1985 on {', '.join(self.bands)} (index_tasseled)"
        return self.kind


def _idx(name: str, kind: str, bands: str, why: Optional[str] = None, **params: Any) -> IndexSpec:
    return IndexSpec(name, kind, tuple(bands.split()), dict(params), why)


_NOT_VALIDATED = "Zeit has no implementation of FORCE's {} that has been compared with it"
INDEX_TABLE: Dict[str, IndexSpec] = {s.name: s for s in (
    _idx("NDVI", "differenced", "NIR RED"),
    _idx("EVI", "resistance", "NIR RED BLUE", f=(2.5, 6.0, 7.5, 1.0), rbc=False),
    _idx("NBR", "differenced", "NIR SWIR2"),
    _idx("NDTI", "differenced", "SWIR1 SWIR2"),
    _idx("ARVI", "resistance", "NIR RED BLUE", _NOT_VALIDATED.format("index_resistance with the red-blue correction"),
         f=(1.0, 1.0, 0.0, 0.0), rbc=True),
    _idx("SAVI", "resistance", "NIR RED BLUE", f=(1.5, 1.0, 0.0, 0.5), rbc=False),
    _idx("SARVI", "resistance", "NIR RED BLUE", _NOT_VALIDATED.format("index_resistance with the red-blue correction"),
         f=(1.5, 1.0, 0.0, 0.5), rbc=True),
    _idx("TC-BRIGHT", "tasseled", "BLUE GREEN RED NIR SWIR1 SWIR2", component="brightness"),
    _idx("TC-GREEN", "tasseled", "BLUE GREEN RED NIR SWIR1 SWIR2", component="greenness"),
    _idx("TC-WET", "tasseled", "BLUE GREEN RED NIR SWIR1 SWIR2", component="wetness"),
    _idx("TC-DI", "tasseled", "BLUE GREEN RED NIR SWIR1 SWIR2", component="disturbance"),
    _idx("NDBI", "differenced", "SWIR1 NIR"),
    _idx("NDWI", "differenced", "GREEN NIR"),
    _idx("MNDWI", "differenced", "GREEN SWIR1"),
    _idx("NDMI", "differenced", "NIR SWIR1"),
    _idx("NDSI", "differenced", "GREEN SWIR1"),
    _idx("kNDVI", "kernelized", "NIR RED", _NOT_VALIDATED.format("index_kernelized")),
    _idx("NDRE1", "differenced", "REDEDGE2 REDEDGE1"),
    _idx("NDRE2", "differenced", "REDEDGE3 REDEDGE1"),
    _idx("CIre", "ratio_minus1", "REDEDGE3 REDEDGE1", _NOT_VALIDATED.format("index_ratio_minus1")),
    _idx("NDVIre1", "differenced", "BROADNIR REDEDGE1"),
    _idx("NDVIre2", "differenced", "BROADNIR REDEDGE2"),
    _idx("NDVIre3", "differenced", "BROADNIR REDEDGE3"),
    _idx("NDVIre1n", "differenced", "NIR REDEDGE1",
         "FORCE 3.11.00 lists it in indices.json but index-compute-hl.c tests for 'NDVIren' and stops with 'no implementation'"),
    _idx("NDVIre2n", "differenced", "NIR REDEDGE2"),
    _idx("NDVIre3n", "differenced", "NIR REDEDGE3"),
    _idx("MSRre", "msrre", "BROADNIR REDEDGE1", _NOT_VALIDATED.format("index_msrre")),
    _idx("MSRren", "msrre", "NIR REDEDGE1", _NOT_VALIDATED.format("index_msrre")),
    _idx("CCI", "differenced", "GREEN RED"),
    _idx("EVI2", "resistance", "NIR RED", _NOT_VALIDATED.format("EVI2 (index_resistance with the red band as blue)"),
         f=(2.4, 1.0, 0.0, 1.0), rbc=False),
    _idx("ContRemSWIR", "cont_remove", "SWIR1 NIR SWIR2", _NOT_VALIDATED.format("index_cont_remove")),
    _idx("DWSI", "sum_ratio", "NIR GREEN SWIR1 RED", _NOT_VALIDATED.format("index_sum_ratio")),
)}
_SMA_WHY = ("FORCE's spectral mixture analysis (an endmember file, sum-to-one and non-negativity constraints, shade "
            "normalization) is not reproduced by zeit.unmix")


# ---- the sensors ------------------------------------------------------------------------------------------------------------

def _working_bands(sensors: Sequence[str], adjust: bool) -> Tuple[str, ...]:
    """The bands FORCE works with: those the sensors have in common, in the order of the first one (``get_band_intersection``)
    or, with ``SPECTRAL_ADJUST``, the union with Sentinel-2A's ten (``get_band_union``)."""
    lists = [FORCE_SENSORS[s][1] for s in sensors if s in FORCE_SENSORS]
    if adjust:
        lists = lists + [FORCE_SENSORS["SEN2A"][1]]
        out: List[str] = []
        for bands in lists:
            out += [b for b in bands if b not in out]
        return tuple(out)
    return tuple(b for b in lists[0] if all(b in other for other in lists[1:]))


def _families(sensors: Sequence[str]) -> set:
    fam = set()
    for s in sensors:
        n = FORCE_SENSORS[s][0] if s in FORCE_SENSORS else s
        fam.add("S2" if n.startswith("SEN2") else "LANDSAT" if n.startswith("LND") else "MODIS" if n.startswith("MOD") else n)
    return fam


def _ce(d: _dt.date) -> int:
    """FORCE's continuous day: ``year * 365 + day of year`` with no 29 February (``date-cl.c``)."""
    return d.year * 365 + int(_CUM[d.month - 1]) + d.day


def _index_bands(prm: ForcePrm) -> Tuple[List[IndexSpec], List[Tuple[str, str, str]], List[str]]:
    """The ``IndexSpec`` of each ``INDEX`` entry (a band name is the kind ``band``), what Zeit cannot do and the errors."""
    sensors = prm["SENSORS"]
    known = [s for s in sensors if s in FORCE_SENSORS]
    bands = _working_bands(known, prm["SPECTRAL_ADJUST"]) if known else ()
    specs: List[IndexSpec] = []
    todo: List[Tuple[str, str, str]] = []
    errors: List[str] = []
    for name in prm["INDEX"]:
        if any(s.name == name for s in specs):
            continue
        if name in bands:
            specs.append(IndexSpec(name, "band", (name,)))
        elif name == "SMA":
            todo.append(("INDEX", "SMA", _SMA_WHY))
        elif name in INDEX_TABLE:
            spec = INDEX_TABLE[name]
            missing = [b for b in spec.bands if b not in bands]
            if missing and known:
                errors.append(f"INDEX {name} needs the bands {', '.join(missing)}, which the sensors {' '.join(sensors)} do not have "
                              f"in common (they have {', '.join(bands)})")
            elif spec.unsupported:
                todo.append(("INDEX", name, spec.unsupported))
            else:
                specs.append(spec)
        else:
            errors.append(f"INDEX {name}: neither an index of FORCE's indices.json nor a band of the sensors "
                          f"({', '.join(bands) or 'no sensor'})")
    return specs, todo, errors


def _cross(prm: ForcePrm) -> Tuple[List[Tuple[str, str, str]], List[str], List[str]]:
    """The checks that look at several keys: ``(unsupported, errors, warnings)``."""
    todo: List[Tuple[str, str, str]] = []
    errors: List[str] = []
    warns: List[str] = []
    v = prm.values
    sensors = list(v["SENSORS"])
    unknown = [s for s in sensors if s not in FORCE_SENSORS]
    if unknown:
        errors.append(f"SENSORS: {' '.join(unknown)} not in FORCE's sensors.json ({', '.join(FORCE_SENSORS)})")
    known = [s for s in sensors if s in FORCE_SENSORS]
    radar = [s for s in known if s in FORCE_RADAR]
    if v["PRODUCT_TYPE_MAIN"] is None:
        errors.append("PRODUCT_TYPE_MAIN cannot be NULL")
    if radar and v["PRODUCT_TYPE_MAIN"] == "BOA":
        warns.append("radar sensors with PRODUCT_TYPE_MAIN = BOA: FORCE looks for BOA files; radar ARD is usually SIG, with "
                     "PRODUCT_TYPE_QUALITY = NULL")
    if v["DIR_MASK"] is not None and v["BASE_MASK"] is None:
        errors.append("BASE_MASK cannot be NULL if DIR_MASK is given")
    d0, d1 = v["DATE_RANGE"]
    if d1 < d0:
        errors.append(f"DATE_RANGE {d0} {d1}: the last date is before the first")
    target = v["TARGET_SENSOR"]
    if target is not None and target not in FORCE_SENSORS:
        errors.append(f"TARGET_SENSOR {target}: not a sensor of FORCE's sensors.json ({', '.join(FORCE_SENSORS)})")
    if known:
        bands = _working_bands(known, v["SPECTRAL_ADJUST"])
        if not bands:
            errors.append(f"SENSORS {' '.join(sensors)} have no band in common")
        elif target in FORCE_SENSORS:
            tb = FORCE_SENSORS[target][1]
            if len(tb) != len(bands) or any(b not in tb for b in bands):
                errors.append(f"TARGET_SENSOR {target} ({len(tb)} bands) is not compatible with the sensors: FORCE needs the bands "
                              f"{' '.join(bands)}")
    # SPECTRAL_ADJUST
    if v["SPECTRAL_ADJUST"] and known:
        bad = [s for s in known if FORCE_SENSORS[s][0] not in ("SEN2A", "SEN2B", "SEN2C", "SEN2D", "LND04", "LND05", "LND07",
                                                                 "LND08", "LND09", "MOD01", "MOD02")]
        if bad:
            errors.append(f"SPECTRAL_ADJUST can only be used with SEN2A, SEN2B, SEN2C, SEN2D, LND04, LND05, LND07, LND08, LND09, "
                          f"MOD01 and MOD02, not {' '.join(bad)}")
        elif len(_families(known)) > 1:
            todo.append(("SPECTRAL_ADJUST", "TRUE", "with Sentinel-2 and Landsat/MODIS together FORCE keeps the union of the bands; "
                                                    "load_force_ard reads the bands the sensors have in common"))
    # INDEX
    specs, itodo, ierr = _index_bands(prm)
    todo += itodo
    errors += ierr
    # outputs
    has_pol = v["OUTPUT_PCT"] or v["OUTPUT_POL"] or v["OUTPUT_TRO"] or v["OUTPUT_CAO"]
    outs = ["OUTPUT_TSS", "OUTPUT_TSI", "OUTPUT_STM", "OUTPUT_NRT"] + [f"OUTPUT_{c}" for c in (
        "FBY", "FBQ", "FBM", "FBW", "FBD", "TRY", "TRQ", "TRM", "TRW", "TRD", "CAY", "CAQ", "CAM", "CAW", "CAD", "PCT", "POL", "TRO", "CAO")]
    if not any(v[o] for o in outs):
        errors.append("no product is asked for: all the OUTPUT_* are FALSE (FORCE stops with 'Unable to compile TSA products')")
    if has_pol:
        if d1.year - d0.year + 1 < 2:
            errors.append("POL cannot be estimated for one year: the time window (DATE_RANGE) is too short")
        if v["INTERPOLATE"] == "NONE":
            errors.append("Polarmetrics require INTERPOLATE != NONE")
    if v["INTERPOLATE"] != "NONE":
        n = (_ce(d1) - _ce(d0) + 1) // v["INT_DAY"]
        if n < 1:
            errors.append(f"INT_DAY {v['INT_DAY']}: DATE_RANGE has no interpolation step")
    if v["INTERPOLATE"] == "HARMONIC":
        f0, f1 = v["HARMONIC_FIT_RANGE"]
        if f1 < f0:
            errors.append(f"HARMONIC_FIT_RANGE {f0} {f1}: the last date is before the first")
    for code, by in (("TRY", "FBY"), ("CAY", "FBY"), ("TRQ", "FBQ"), ("CAQ", "FBQ"), ("TRM", "FBM"), ("CAM", "FBM"), ("TRW", "FBW"),
                     ("CAW", "FBW"), ("TRD", "FBD"), ("CAD", "FBD")):
        if v[f"OUTPUT_{code}"] and v["FOLD_TYPE"] in ("SKW", "KRT"):
            todo.append((f"OUTPUT_{code}", "TRUE", f"FOLD_TYPE = {v['FOLD_TYPE']}: FORCE's trend reads the skewness/kurtosis x 1000 "
                                                   "as stored; that scaling is not reproduced for the trend"))
    # FORCE's own adjustments, which it prints as warnings
    if v["OUTPUT_NRT"] and v["INTERPOLATE"] != "HARMONIC":
        warns.append("OUTPUT_NRT is ignored (as FORCE does): the interpolation method is not HARMONIC")
    elif v["OUTPUT_NRT"] and v["HARMONIC_FIT_RANGE"][0] == v["HARMONIC_FIT_RANGE"][1]:
        warns.append("OUTPUT_NRT is ignored (as FORCE does): HARMONIC_FIT_RANGE has no forecast period")
    if v["OUTPUT_RMS"] and not _sma(prm):
        warns.append("OUTPUT_RMS is ignored (as FORCE does): INDEX does not contain SMA")
    if v["FILE_PYTHON"] is not None and not v["OUTPUT_PYP"]:
        warns.append("FILE_PYTHON is given with OUTPUT_PYP = FALSE: the Python UDF is ignored (as FORCE does)")
    if v["FILE_RSTATS"] is not None and not v["OUTPUT_RSP"]:
        warns.append("FILE_RSTATS is given with OUTPUT_RSP = FALSE: the R UDF is ignored (as FORCE does)")
    if v["OUTPUT_PYP"] and v["FILE_PYTHON"] is None:
        warns.append("OUTPUT_PYP = TRUE without FILE_PYTHON is ignored (as FORCE does)")
    if v["OUTPUT_RSP"] and v["FILE_RSTATS"] is None:
        warns.append("OUTPUT_RSP = TRUE without FILE_RSTATS is ignored (as FORCE does)")
    if v["STANDARDIZE_POL"] != "NONE":
        warns.append(f"STANDARDIZE_POL = {v['STANDARDIZE_POL']} does nothing: FORCE 3.11.00 never uses it (use STANDARDIZE_TSI or "
                     "zeit.standardize on the polar metrics)")
    if v["TARGET_SENSOR"] is None and known:
        warns.append("TARGET_SENSOR is not in the file: the file names get the target Zeit derives from SENSORS")
    names = list(v["INDEX"])
    if len(set(names)) != len(names):
        warns.append("INDEX lists an index twice: it is computed once")
    return todo, errors, warns


_build_table()


def parameter_table() -> List[Tuple[str, str, str, str]]:
    """``(key, status, FORCE's template default, what Zeit does)`` for every key of the TSA block and, last, the old ones: the table
    of the documentation."""
    rows = []
    for name, p in PARAMETERS.items():
        d = "(required)" if p.default is _REQUIRED else _fmt(p.default)
        rows.append((name, p.status, d, p.how))
    for key in LEGACY_KEYS:
        rows.append((key, "legacy", "", "a key of FORCE before 3.11, not in 3.11.00: accepted while no LSP product is asked for"
                     if key not in LEGACY_OUTPUTS else "a key of FORCE before 3.11: FALSE is accepted, TRUE is refused"))
    return rows


# ---- the plan ---------------------------------------------------------------------------------------------------------------

def _py(v: Any) -> str:
    if isinstance(v, _dt.date):
        return repr(v.isoformat())
    if isinstance(v, tuple):
        return "(" + ", ".join(_py(x) for x in v) + ("," if len(v) == 1 else "") + ")"
    if isinstance(v, list):
        return "[" + ", ".join(_py(x) for x in v) + "]"
    return repr(v)


@dataclass
class Step:
    """One call of the chain. ``func`` is a public function (``zeit.interpolate``) or, when it starts with ``force_`` or is ``=``, a
    primitive of the executor with no public function yet (``force_index``: the arithmetic of ``index-compute-hl.c`` in float32 and
    its ``(short)`` cast; ``force_nrt``; ``=``: the result is the input). ``inputs`` name the steps whose results are the
    positional arguments; ``args`` are the literal keywords and ``refs`` keywords that name objects. ``int16`` says the result is
    cast to 16 bits as FORCE stores it (``(short)``, toward zero), kept as float64, so that what is truncated is computed in float64.
    ``each`` makes the call once per ``metric`` of the input (a dict of results). ``product`` is FORCE's product code written from
    the result with ``write`` as extra keywords of ``zeit.save_force_tsa``; ``None``: an intermediate."""
    id: str
    func: str
    inputs: Tuple[str, ...] = ()
    args: Dict[str, Any] = field(default_factory=dict)
    refs: Dict[str, str] = field(default_factory=dict)
    int16: bool = False
    each: bool = False
    product: Optional[str] = None
    write: Dict[str, Any] = field(default_factory=dict)
    note: str = ""

    def call(self) -> str:
        ins = [f"{i}.sel(metric=m)" if self.each else i for i in self.inputs]
        parts = ins + [f"{k}={_py(v)}" for k, v in self.args.items()] + [f"{k}={v}" for k, v in self.refs.items()]
        text = f"{self.func}({', '.join(parts)})" if self.func != "=" else (self.inputs[0] if self.inputs else "")
        if self.each:
            text = "{m: " + text + " for m in " + self.inputs[0] + ".metric.values}"
        return text

    def line(self) -> str:
        text = f"{self.id} = {self.call()}"
        if self.int16:
            text += "   # cast to int16 as FORCE stores it (computed in float64)"
        return text


@dataclass
class IndexPlan:
    """The chain of one ``INDEX`` entry: its steps in order of execution."""
    name: str
    spec: IndexSpec
    steps: List[Step]

    def step(self, id: str) -> Step:
        return next(s for s in self.steps if s.id == id)

    def products(self) -> List[Step]:
        return [s for s in self.steps if s.product is not None]


@dataclass
class ForceTsaPlan:
    """What ``zeit.force_tsa`` does with a validated ``.prm``: ``load`` (and ``adjust``) once per tile, then for each index its chain
    (``indices[i].steps``) and ``save_force_tsa`` of the steps that have a ``product``, with ``write_args`` (the parts of the call
    that are the same for all of them). ``tiles`` is the selection (``tile_names()`` lists the ones that exist). ``options`` has
    the executor's settings (``n_jobs``, ``chunk_size``, ``resolution``, ``on_error``, ``fail_if_empty``), ``warnings`` what is worth
    knowing and ``ignored`` the keys read that change nothing."""
    prm: ForcePrm
    tiles: Dict[str, Any]
    load: Step
    adjust: Optional[Step]
    indices: List[IndexPlan]
    write_args: Dict[str, Any]
    options: Dict[str, Any]
    warnings: List[str]
    ignored: List[Tuple[str, str, str]]

    def tile_names(self) -> List[str]:
        """The tiles of ``DIR_LOWER`` the selection (``FILE_TILE`` and the ranges) keeps, as ``X0069_Y0042``."""
        from ._force_ard import _tile_list

        root = Path(self.load.args["root"])
        found = _tile_list(root, self.tiles["tiles"], self.tiles["x_tiles"], self.tiles["y_tiles"])
        return [f"X{x:04d}_Y{y:04d}" for x, y in found]

    def product_names(self, index: Optional[str] = None) -> List[str]:
        """The product codes written for an index (``TSS``, ``TSI``, ``STM``, ``FBM``, ``DSS-POL``, ``PCX``...), in order; all
        the indices when ``index`` is None."""
        out: List[str] = []
        for plan in self.indices:
            if index is not None and plan.name != index:
                continue
            for s in plan.products():
                if s.product == "PCT":
                    out += ["PCX", "PCY"]
                elif s.product in ("POL", "TRO", "CAO"):
                    out += [f"{m}-{s.product}" for m in self.prm["POL"]]
                else:
                    out.append(s.product)
        return out

    def file_names(self, index: str) -> List[str]:
        """The file names (``<DATE1>-<DATE2>_<DOY1>-<DOY2>_HL_TSA_<TARGET>_<INDEX>_<PRODUCT>.tif``) written per tile for ``index``."""
        d0, d1 = self.write_args["date_range"]
        a, b = d0.replace("-", ""), d1.replace("-", "")
        r0, r1 = self.write_args["doy_range"]
        t = self.write_args["target"]
        return [f"{a}-{b}_{r0:03d}-{r1:03d}_HL_TSA_{t}_{index}_{p}.tif" for p in self.product_names(index)]

    def describe(self) -> str:
        """The plan as text: each step with the Python call that is equivalent."""
        w = self.write_args
        lines = [f"FORCE TSA plan of {self.prm._where()}", ""]
        lines.append(f"  input  {self.load.args['root']}    output  {w['root']}")
        t = self.tiles
        sel = []
        if t["tiles"] is not None:
            sel.append(f"FILE_TILE {t['tiles']}")
        sel.append(f"X_TILE_RANGE {t['x_tiles'][0]} {t['x_tiles'][1]}, Y_TILE_RANGE {t['y_tiles'][0]} {t['y_tiles'][1]}")
        lines.append("  tiles  " + "; ".join(sel))
        o = self.options
        n_jobs_str = o["n_jobs"] if o["n_jobs"] is not None else "(the executor's)"
        lines.append(
            f"  n_jobs {n_jobs_str}   block {o['chunk_size'] or 'whole tile'}   resolution {o['resolution']:g} (checked against the ARD)"
            f"   on error {o['on_error']}"
        )
        lines += ["", "For each tile:", "", "  " + self.load.line()]
        if self.load.note:
            lines.append(f"      # {self.load.note}")
        if self.adjust is not None:
            lines.append("  " + self.adjust.line())
        for plan in self.indices:
            lines += ["", f"  Index {plan.name}: {plan.spec.formula if plan.spec.kind != 'band' else 'the band as it is'}"]
            for s in plan.steps:
                lines.append("    " + s.line())
                if s.note:
                    lines.append(f"        # {s.note}")
                if s.product is not None:
                    extra = "".join(f", {k}={_py(v) if k != 'series' else v}" for k, v in s.write.items())
                    lines.append(f"    zeit.save_force_tsa({s.id}, root={_py(w['root'])}, name={_py(s.product)}, index={_py(plan.name)}, "
                                 f"sensors={_py(w['sensors'])}, target={_py(w['target'])}, date_range={_py(w['date_range'])}, "
                                 f"doy_range={_py(w['doy_range'])}, grid=cube, tiles=[tile]{extra})")
            lines.append(f"    -> {len(self.product_names(plan.name))} files per tile: " + ", ".join(self.product_names(plan.name)[:12])
                         + (", ..." if len(self.product_names(plan.name)) > 12 else ""))
        if self.warnings:
            lines += ["", "Warnings:"] + [f"  - {x}" for x in self.warnings]
        if self.ignored:
            lines += ["", "Read and without effect on Zeit's products:"] + [f"  - {k} = {v}  ({r})" for k, v, r in self.ignored]
        return "\n".join(lines)

    __str__ = describe


_FOLDS = (("FBY", "year", "TRY", "CAY", "y"), ("FBQ", "quarter", "TRQ", "CAQ", "q"), ("FBM", "month", "TRM", "CAM", "m"),
          ("FBW", "week", "TRW", "CAW", "w"), ("FBD", "doy", "TRD", "CAD", "d"))


def _stat(code: str) -> str:
    """FORCE's statistic name as ``zeit.temporal_metrics`` calls it."""
    fixed = {"MIN": "min", "MAX": "max", "RNG": "range", "IQR": "iqr", "AVG": "mean", "STD": "std", "SKW": "skew",
             "KRT": "kurtosis", "NUM": "count", "Q50": "median"}
    if code in fixed:
        return fixed[code]
    return f"p{int(code[1:])}"                                # Q01 .. Q99


def _noise_band(prm: ForcePrm, bands: Optional[List[str]]) -> Optional[str]:
    """The band FORCE's noise filter reads: band 0 of the bands it loaded, the one of the shortest wavelength among the bands the
    indices use (``remove_unused_bands``), or, with SPECTRAL_ADJUST (which keeps them all), the blue."""
    if not (prm["ABOVE_NOISE"] or prm["BELOW_NOISE"]):
        return None
    if prm["SPECTRAL_ADJUST"]:
        return "BLUE"
    return bands[0] if bands else None


def plan_force_tsa(prm: Union[ForcePrm, str, Path], *, n_jobs: Optional[int] = None) -> ForceTsaPlan:
    """The plan of calls that runs a TSA ``.prm`` (a ``ForcePrm`` or the path of a file; validated here: see ``read_force_prm``).

    Per tile: ``zeit.load_force_ard`` with the QAI screening, the noise filter on the band FORCE reads, ``zeit.spectral_adjust`` if
    asked; then per index: the index as FORCE computes it (int16, in float64) -> ``zeit.standardize`` for the written TSS ->
    ``zeit.interpolate(calendar="force")`` -> the folds and the STM -> the polar metrics, the polar coordinates, the trends and the
    changes -> the products to ``zeit.save_force_tsa``. What is truncated to int16 is computed in float64.

    ``n_jobs`` is the executor's thread count; with ``NTHREAD_COMPUTE`` in the file it is the smaller of the two (None: the
    executor's default).
    """
    if not isinstance(prm, ForcePrm):
        prm = read_force_prm(prm)
    else:
        prm.validate()
    v = prm.values
    specs = _index_bands(prm)[0]
    sensors = list(v["SENSORS"])
    adjust = bool(v["SPECTRAL_ADJUST"])
    work = _working_bands(sensors, adjust)
    used = {b for s in specs for b in s.bands}
    bands: Optional[List[str]] = None if adjust else [b for b in work if b in used]
    d0, d1 = v["DATE_RANGE"]
    iso0, iso1 = d0.isoformat(), d1.isoformat()
    filtering = bool(v["ABOVE_NOISE"] or v["BELOW_NOISE"])
    load_args = {
        "root": v["DIR_LOWER"], "sensors": sensors, "start": iso0, "end": iso1, "doy": tuple(v["DOY_RANGE"]), "bands": bands,
        "flags": list(v["SCREEN_QAI"]), "above_noise": float(v["ABOVE_NOISE"]), "below_noise": float(v["BELOW_NOISE"]),
    }
    nb = _noise_band(prm, bands)
    if filtering:
        load_args["noise_band"] = nb
    main, qual = v["PRODUCT_TYPE_MAIN"], v["PRODUCT_TYPE_QUALITY"] or "NULL"
    if any(s in FORCE_RADAR for s in sensors) or (main, qual) != ("BOA", "QAI"):    # not the defaults of load_force_ard
        load_args["product"], load_args["quality"] = main, qual
    if v["DATE_IGNORE_LANDSAT_7"] != _dt.date(2099, 12, 31):
        load_args["ignore_landsat7_after"] = v["DATE_IGNORE_LANDSAT_7"].isoformat()
    note = ""
    if filtering:
        note = (f"the noise filter reads {nb}: FORCE reads the first band it loaded"
                + ("" if adjust else f" (the bands the indices use: {', '.join(bands)})"))
    load = Step("cube", "zeit.load_force_ard", args=load_args, refs={"tiles": "[tile]"}, note=note)
    adj = None
    if adjust:
        adj = Step("cube", "zeit.spectral_adjust", inputs=("cube",),
                   args={"bands": {r: r.upper() for r in ("blue", "green", "red", "nir", "swir1", "swir2")}},
                   refs={"sensor": "cube.sensor.values"},
                   note="the ten bands come back named as Earth Search names them; rename them to FORCE's (blue..swir22 -> BLUE.."
                        "SWIR2, nir -> BROADNIR, nir08 -> NIR)")
    chains = [_chain(prm, s) for s in specs]
    sensors_ = sensors
    target = v["TARGET_SENSOR"]
    if target is None:
        from ._force_tsa_io import target_sensor

        try:
            target = "SEN2L" if adjust else target_sensor(sensors_)
        except ValueError as e:
            raise ForcePrmError(f"{prm._where()}: TARGET_SENSOR is not in the file and cannot be derived: {e}") from None
    write_args = {"root": v["DIR_HIGHER"], "sensors": sensors_, "target": target, "date_range": (iso0, iso1),
                  "doy_range": tuple(v["DOY_RANGE"]), "subfolders": bool(v["OUTPUT_SUBFOLDERS"])}
    chunk = v["CHUNK_SIZE"]
    asked = v["NTHREAD_COMPUTE"] if "NTHREAD_COMPUTE" in prm.given else None
    if n_jobs is None:
        n_jobs = asked
    elif asked is not None:
        n_jobs = min(int(n_jobs), int(asked))
    options = {"n_jobs": n_jobs,
               "chunk_size": tuple(chunk) if chunk is not None else None, "resolution": v["RESOLUTION"],
               "on_error": "stop" if v["READ_ERROR_PRIMARY"] == "STOP" else "skip", "fail_if_empty": bool(v["FAIL_IF_EMPTY"])}
    plan_warnings = list(prm.warnings_())
    if v["OUTPUT_PCT"] and not (v["OUTPUT_POL"] or v["OUTPUT_TRO"] or v["OUTPUT_CAO"]):
        plan_warnings.append("OUTPUT_PCT without OUTPUT_POL, OUTPUT_TRO or OUTPUT_CAO: FORCE 3.11.00 writes PCX and PCY all zero "
                             "(polar_ts returns early, tsa-hl.c:325); Zeit writes the correct values")
    if v["DOY_RANGE"] != (1, 365) or (d1 - d0).days < 364:
        if any(v[f"OUTPUT_{c[0]}"] for c in _FOLDS):
            plan_warnings.append("the folds have all the periods of the year (the empty ones no data); FORCE writes only the periods "
                                 "DOY_RANGE and DATE_RANGE cover")
    return ForceTsaPlan(prm=prm, tiles={"tiles": v["FILE_TILE"], "x_tiles": tuple(sorted(v["X_TILE_RANGE"])),
                                        "y_tiles": tuple(sorted(v["Y_TILE_RANGE"]))},
                        load=load, adjust=adj, indices=[IndexPlan(s.name, s, c) for s, c in zip(specs, chains)],
                        write_args=write_args, options=options, warnings=plan_warnings, ignored=prm.ignored())


def _chain(prm: ForcePrm, spec: IndexSpec) -> List[Step]:
    """The steps of one index, from the cube to the products."""
    v = prm.values
    d0, d1 = v["DATE_RANGE"]
    steps: List[Step] = []
    std_on: Dict[str, str] = {}                              # id -> method of the written standardized version
    method = v["INTERPOLATE"]
    # the TSS: FORCE's index in int16
    index_args: Dict[str, Any] = {"name": spec.name, "kind": spec.kind, "bands": list(spec.bands)}
    index_args.update(spec.params)
    steps.append(Step("tss", "force_index", inputs=("cube",), args=index_args, int16=True,
                      product="TSS" if v["OUTPUT_TSS"] else None))
    if v["OUTPUT_TSS"] and v["STANDARDIZE_TSS"] != "NONE":
        std_on["tss"] = v["STANDARDIZE_TSS"]
        steps[-1].product = None
    # the TSI
    if method == "NONE":
        steps.append(Step("tsi", "=", inputs=("tss",), note="INTERPOLATE = NONE: the TSI is the TSS (its dates and sensors)",
                          product="TSI" if v["OUTPUT_TSI"] else None))
    else:
        args: Dict[str, Any] = {"method": method.lower(), "step": v["INT_DAY"], "start": d0.isoformat(), "end": d1.isoformat(),
                                "calendar": "force", "nodata": None}
        if method == "MOVING":
            args["window"] = float(v["MOVING_MAX"])
        elif method == "RBF":
            args["sigma"] = [float(s) for s in v["RBF_SIGMA"]]
            args["cutoff"] = float(v["RBF_CUTOFF"])
        elif method == "HARMONIC":
            f0, f1 = v["HARMONIC_FIT_RANGE"]
            args["modes"] = v["HARMONIC_MODES"]
            args["trend"] = bool(v["HARMONIC_TREND"])
            args["fit"] = (f0.isoformat(), f1.isoformat()) if f0 != f1 else None
        steps.append(Step("tsi", "zeit.interpolate", inputs=("tss",), args=args, int16=True,
                          product="TSI" if v["OUTPUT_TSI"] else None))
    if v["OUTPUT_TSI"] and v["STANDARDIZE_TSI"] != "NONE":
        std_on["tsi"] = v["STANDARDIZE_TSI"]
        steps[-1].product = None
    # the near-real-time monitoring
    f0, f1 = v["HARMONIC_FIT_RANGE"]
    if v["OUTPUT_NRT"] and method == "HARMONIC" and f0 != f1:
        steps.append(Step("nrt", "force_nrt", inputs=("tss",),
                          args={"modes": v["HARMONIC_MODES"], "trend": bool(v["HARMONIC_TREND"]), "fit": (f0.isoformat(), f1.isoformat()),
                                "calendar": "force", "nodata": None},
                          int16=True, product="NRT",
                          note="TSS minus zeit.interpolate(tss, 'harmonic', times=<the dates of tss after the fit range>) there"))
    # the statistics
    if v["OUTPUT_STM"]:
        steps.append(Step("stm", "zeit.temporal_metrics", inputs=("tsi",),
                          args={"metrics": [_stat(m) for m in v["STM"]], "nodata": None}, product="STM"))
    fold_type = v["FOLD_TYPE"]
    skew_like = fold_type in ("SKW", "KRT")
    for fb, by, tr, ca, _ in _FOLDS:
        want_fb, want_tr, want_ca = v[f"OUTPUT_{fb}"], v[f"OUTPUT_{tr}"], v[f"OUTPUT_{ca}"]
        if not (want_fb or want_tr or want_ca):
            continue
        fid = f"fold_{by}"
        steps.append(Step(fid, "zeit.temporal_metrics", inputs=("tsi",),
                          args={"metrics": [_stat(fold_type)], "by": by, "nodata": None}, int16=not skew_like,
                          product=fb if want_fb else None, write={"metric": _stat(fold_type)} if want_fb else {},
                          note="FORCE keeps the fold as int16 and the trend and the change read that"
                               if (want_tr or want_ca) and not skew_like else ""))
        if want_fb and v["STANDARDIZE_FOLD"] != "NONE":
            std_on[fid] = v["STANDARDIZE_FOLD"]
            steps[-1].product = None
        if want_tr:
            steps.append(Step(f"trend_{by}", "zeit.linear_trend", inputs=(fid,),
                              args={"conf": float(v["TREND_CONF"]), "tail": v["TREND_TAIL"].lower(), "nodata": None}, product=tr))
        if want_ca:
            steps.append(Step(f"change_{by}", "zeit.cat", inputs=(fid,),
                              args={"penalty": bool(v["CHANGE_PENALTY"]), "conf": float(v["TREND_CONF"]),
                                    "tail": v["TREND_TAIL"].lower(), "nodata": None}, product=ca))
    # the polar metrics and coordinates
    if v["OUTPUT_POL"] or v["OUTPUT_TRO"] or v["OUTPUT_CAO"]:
        steps.append(Step("pol", "zeit.polar_metrics", inputs=("tsi",),
                          args={"metrics": list(v["POL"]), "start": float(v["POL_START_THRESHOLD"]), "mid": float(v["POL_MID_THRESHOLD"]),
                                "end": float(v["POL_END_THRESHOLD"]), "adaptive": bool(v["POL_ADAPTIVE"]), "calendar": "force",
                                "nodata": None}, product="POL" if v["OUTPUT_POL"] else None))
    if v["OUTPUT_TRO"]:
        steps.append(Step("tro", "zeit.linear_trend", inputs=("pol",), each=True,
                          args={"conf": float(v["TREND_CONF"]), "tail": v["TREND_TAIL"].lower(), "nodata": None}, product="TRO",
                          write={"series": "pol"}, note="the date metrics (the first nine of POL) are trended in FORCE's continuous "
                                                        "days: save_force_tsa(series=pol) converts them"))
    if v["OUTPUT_CAO"]:
        steps.append(Step("cao", "zeit.cat", inputs=("pol",), each=True,
                          args={"penalty": bool(v["CHANGE_PENALTY"]), "conf": float(v["TREND_CONF"]),
                                "tail": v["TREND_TAIL"].lower(), "nodata": None}, product="CAO"))
    if v["OUTPUT_PCT"]:
        steps.append(Step("pct", "zeit.polar_coordinates", inputs=("tsi",), args={"calendar": "force", "nodata": None}, product="PCT"))
    # FORCE standardizes last, in place, so that nothing above reads a standardized series
    for sid, how in std_on.items():
        code = {"tss": "TSS", "tsi": "TSI"}.get(sid) or next(c for c, b, *_ in _FOLDS if f"fold_{b}" == sid)
        steps.append(Step(f"{sid}_std", "zeit.standardize", inputs=(sid,),
                          args={"method": how.lower(), "nodata": None}, product=code,
                          write={"metric": _stat(fold_type)} if sid.startswith("fold_") else {},
                          note=("NORMALIZE: x 10000" if how == "NORMALIZE" else "CENTER") + ", clipped to the int16 range "
                               "(standardize-hl.c:78-90)"))
    return steps
