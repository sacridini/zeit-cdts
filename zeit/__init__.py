# Windows: on import, rasterio adds every PATH folder holding gdal*.dll to the DLL search
# path (e.g. a standalone C:\Program Files\GDAL). That folder's own libexpat, OpenSSL or
# SQLite then shadow Python's when those standard-library modules are first imported
# afterwards ("DLL load failed while importing pyexpat"). Importing them first keeps Python's.
import sys as _sys

if _sys.platform == "win32":
    for _module in ("pyexpat", "_ssl", "_hashlib", "_sqlite3", "_lzma", "_bz2", "_ctypes"):
        try:
            __import__(_module)
        except ImportError:
            pass
    del _module
del _sys

from ._landtrendr import desawtooth, apply_vertices
from ._lt import landtrendr
from ._ccdc_api import ccdc
from ._sccd import sccd
from ._series_api import bfast_monitor, bfast_lite, bfast, mann_kendall, phenology
from ._tsa import temporal_metrics, standardize, interpolate, linear_trend, cat, clear_observations, polar_metrics, polar_coordinates, screen_noise
from ._parts import ar_trend, parts
from ._recovery import recovery_metrics
from ._ewmacd import ewmacd
from ._monitor import monitor, open_monitor, Monitor
from ._monitor_tiles import start_monitors, update_monitors
from ._confirm import confirm_alerts
from ._alert_events import AlertLog, alert_events
from ._beast import beast
from .metrics import extract_events, agreement
from ._accuracy import sampling_design, stratified_sample, accuracy, transitions
from ._ccdc import predict_synthetic_image
from ._twdtw_api import twdtw

from .spatial import (
    apply_mmu_filter,
    apply_majority_filter,
    desawtooth_classes,
    label_segments,
    mmu_sieve,
    sample_confidence,
    sample_uncertainty,
    segment_variance,
    smooth_probs,
    smooth_segments,
)
from ._aoa import TrainDI, aoa, train_di
from ._folds import SpatialFolds, autocorrelation_range, spatial_folds
from ._profile import ErrorProfile, error_profile
from ._hotspots import emerging_hotspots
from ._eof import eof
from ._imad import imad, imad_table, radcal, radcal_table
from ._cva import cva, cva_table
from ._omnibus import omnibus, estimate_enl
from ._radar import to_db, from_db
from ._speckle import speckle_filter
from ._spatial_normalize import spatial_normalize
from ._correlation import lagged_correlation, fdr
from .segmentation import snic_grid, snic_to_polygons
from ._snic_api import snic
from ._fields import fields, edge_gradient, stochastic_watershed, watershed, fields_to_polygons
from ._fields_tiled import fields_tiled
from ._segacc import segmentation_accuracy
from ._texture_api import texture
from ._som_api import som, clean_samples
from ._smooth import smooth
from .masks import extract_water_mask
from .qc import qc_modis_summary, qc_modis_state, qc_sentinel2_scl, qa_mask, qa_to_fmask

from ._tmask_api import tmask
from ._sma import unmix
from ._coded import coded
from ._bandpass import bandpass_adjust
from ._nbar import nbar
from ._s2angles import sentinel2_angles
from ._specadjust import spectral_adjust
from ._tasseled import tasseled_cap
from ._mnf import mnf, mnf_fit, inverse_mnf, mnf_denoise, MNFTransform
from ._improphe import improphe
from ._resmerge import sentinel2_resmerge
from ._starfm import starfm
from ._fusion import fuse_starfm, fuse_estarfm, fusion_plan
from ._pansharpen import pansharpen
from ._parallax import buffer_mask, cloud_displacement_index, parallax_clouds
from ._level2 import level2
from ._level2_cube import load_level2_series, level2_series
from ._force_ard import load_force_ard
from ._force_tsa_io import save_force_tsa
from ._datacube_grid import datacube_grid, datacube_continents
from ._force_cube import to_force_cube
from ._force_prm import read_force_prm, plan_force_tsa
from ._force_tsa_run import force_tsa, force_index, force_nrt
from ._s2fetch import find_l1c, download_l1c, download_dem
from ._landsat_fetch import find_landsat_l1, download_landsat_l1
from ._landsat_l1 import read_landsat_l1
from ._topocorr import topographic_correction
from ._coreg import coregister, coregister_local

from .regularize import regularize_time_series

from .indices import compute_indices, nd, normalized_difference
from .io import load_raster, save_raster, get_georef
from ._vrt import build_vrt
from .vector import pixel_area, rasterize, polygonize, zonal_stats, zonal_areas, ZonalTables

try:
    import zeit.xarray_api # This registers the xarray accessor automatically
except ImportError:
    pass

# Loaded on first use, so that `import zeit` stays fast: zeit.ai pulls in torch, the STAC cube builders pystac-client and stackstac, the classifiers sklearn.
_LAZY = {
    "build_time_series": ".cube",
    "build_annual_composites": ".cube",
    "build_spectral_temporal_metrics": ".cube",
    "train_classifier": "._classify_api",
    "classify": "._classify_api",
    "plot": "._plot",
    "interpret": "._plot._interpret",
    "load_embeddings": "._embeddings",
    "similarity": "._embedding_tools",
    "embedding_change": "._embedding_tools",
    "run_tiles": "._tiles",
    "run_worker": "._tiles",
    "invite_helpers": "._tiles",
    "tile_urls": "._tiles",
    "stac_tiles": "._tiles",
    "gee_tiles": "._tiles",
    "fetch_tiles": "._tiles",
    "fetch_weights": "._weights",
    "doctor": "._doctor",
}
_LAZY_MODULES = {"ai", "cube"}


def __getattr__(name):
    import importlib

    if name in _LAZY_MODULES:
        return importlib.import_module(f".{name}", __name__)
    if name in _LAZY:
        value = getattr(importlib.import_module(_LAZY[name], __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'zeit' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__) | _LAZY_MODULES)

__all__ = [
    "landtrendr", "desawtooth", "apply_vertices",
    "ccdc", "sccd",
    "bfast_monitor", "bfast_lite", "bfast", "mann_kendall", "phenology",
    "temporal_metrics", "standardize", "interpolate", "linear_trend", "cat",
    "clear_observations", "polar_metrics", "polar_coordinates", "screen_noise",
    "ar_trend", "parts", "recovery_metrics", "ewmacd", "monitor", "open_monitor", "Monitor",
    "start_monitors", "update_monitors", "confirm_alerts", "AlertLog", "alert_events", "beast",
    "twdtw", "smooth", "tmask", "snic", "texture", "som", "clean_samples", "unmix", "coded",
    "extract_events", "agreement", "predict_synthetic_image",
    "sampling_design", "stratified_sample", "accuracy", "transitions",
    "train_classifier", "classify",
    "apply_mmu_filter", "apply_majority_filter", "mmu_sieve", "smooth_probs",
    "smooth_segments", "segment_variance", "label_segments", "desawtooth_classes",
    "sample_uncertainty", "sample_confidence",
    "aoa", "train_di", "TrainDI",
    "spatial_folds", "SpatialFolds", "autocorrelation_range",
    "error_profile", "ErrorProfile",
    "emerging_hotspots",
    "eof", "lagged_correlation", "fdr",
    "snic_grid", "snic_to_polygons",
    "fields", "fields_tiled", "edge_gradient", "stochastic_watershed", "watershed", "fields_to_polygons",
    "segmentation_accuracy",
    "extract_water_mask",
    "qc_modis_summary", "qc_modis_state", "qc_sentinel2_scl", "qa_mask", "qa_to_fmask",
    "build_time_series",
    "nbar",
    "sentinel2_angles",
    "bandpass_adjust",
    "spectral_adjust",
    "tasseled_cap",
    "fuse_starfm",
    "fuse_estarfm",
    "fusion_plan",
    "imad", "imad_table", "radcal", "radcal_table", "cva", "cva_table", "omnibus", "estimate_enl",
    "to_db", "from_db", "speckle_filter", "spatial_normalize",
    "mnf",
    "mnf_fit",
    "inverse_mnf",
    "mnf_denoise",
    "MNFTransform",
    "improphe",
    "sentinel2_resmerge",
    "starfm",
    "pansharpen",
    "cloud_displacement_index",
    "parallax_clouds",
    "buffer_mask",
    "level2",
    "level2_series",
    "load_level2_series",
    "load_force_ard",
    "save_force_tsa",
    "datacube_grid",
    "datacube_continents",
    "to_force_cube",
    "read_force_prm",
    "plan_force_tsa",
    "force_tsa",
    "force_index",
    "force_nrt",
    "find_l1c",
    "download_l1c",
    "download_dem",
    "find_landsat_l1",
    "download_landsat_l1",
    "read_landsat_l1",
    "topographic_correction",
    "coregister",
    "coregister_local",
    "build_annual_composites",
    "build_spectral_temporal_metrics",
    "compute_indices", "nd", "normalized_difference",
    "regularize_time_series",
    "load_raster", "save_raster", "build_vrt", "plot", "interpret",
    "pixel_area", "rasterize", "polygonize", "zonal_stats", "zonal_areas", "ZonalTables",
    "load_embeddings", "similarity", "embedding_change",
    "run_tiles", "run_worker", "invite_helpers", "tile_urls", "stac_tiles", "gee_tiles", "fetch_tiles", "fetch_weights",
    "doctor", "ai"
]
