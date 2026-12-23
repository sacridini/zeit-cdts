"""zeit._force_prm: reading, validating and planning a FORCE TSA .prm (nothing runs)."""
import glob
import json
import os
import re
import warnings
from pathlib import Path

import pytest

from zeit import _force_prm as fp
from zeit._force_prm import (ForcePrmError, ForcePrmUnsupported, parse_force_prm, plan_force_tsa, read_force_prm)

DATA = Path(__file__).parent / "data" / "force_prm"
_SRC_DEFAULT = r"C:\Users\eduar\Documents\dev\force"

BASE = """++PARAM_TSA_START++
DIR_LOWER = /ard
DIR_HIGHER = /out
SENSORS = SEN2A SEN2B
DATE_RANGE = 2018-01-01 2020-12-31
INDEX = NDVI
OUTPUT_TSS = TRUE
"""


def _src():
    for c in (os.environ.get("FORCE_SRC"), _SRC_DEFAULT, str(Path.home() / "dev" / "force")):
        if c and (Path(c) / "src" / "modules" / "higher-level" / "param-hl.c").exists():
            return Path(c)
    return None


def _need_src():
    s = _src()
    if s is None:
        pytest.skip("FORCE source not found (FORCE_SRC)")
    return s


def _compose(extra="", base=BASE):
    """The base with the keys of ``extra`` replaced (the first occurrence of a key wins in a .prm)."""
    for k in re.findall(r"^(\w+) =", extra, re.M):
        base = re.sub(rf"^{k} = .*\n", "", base, flags=re.M)
    return base + extra


def _read(extra="", base=BASE):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return parse_force_prm(_compose(extra, base)).validate(warn=False)


# ---- syntax ------------------------------------------------------------------------------------------------------------------

def test_types_and_syntax():
    p = _read("# a comment\nINT_DAY=8 # trailing\nOUTPUT_TSI = TRUE\nRBF_SIGMA = 4 8\nFILE_TILE = NULL\nINTERPOLATE = LINEAR\n")
    assert p["INT_DAY"] == 8 and p["OUTPUT_TSI"] is True and p["RBF_SIGMA"] == (4, 8)
    assert p["FILE_TILE"] is None and p["INTERPOLATE"] == "LINEAR"
    assert p["SENSORS"] == ("SEN2A", "SEN2B")
    import datetime
    assert p["DATE_RANGE"] == (datetime.date(2018, 1, 1), datetime.date(2020, 12, 31))
    assert "INT_DAY" in p.given and "RESOLUTION" in p.defaulted


def test_first_occurrence_wins_and_tab_is_not_a_separator():
    p = _read("INT_DAY = 8\nINT_DAY = 4\n")
    assert p["INT_DAY"] == 8
    with pytest.raises(ForcePrmError, match="INT_DAY"):
        _read("INT_DAY\t= 8\n")                       # the tab stays in the word: not an integer


def test_scalar_with_extra_tokens_takes_the_first_with_a_note():
    p = _read("INT_DAY = 8 4\n")
    assert p["INT_DAY"] == 8 and any("INT_DAY" in n for n in p.notes)


def test_key_without_value_is_an_error():
    with pytest.raises(ForcePrmError, match="INTERPOLATE: no value"):
        _read("INTERPOLATE =\n")


def test_range_enum_bool_and_vector_length_errors():
    with pytest.raises(ForcePrmError) as e:
        _read("INT_DAY = 0\nINTERPOLATE = SPLINE\nOUTPUT_TSI = true\nDOY_RANGE = 1\nMOVING_MAX = 400\n")
    text = str(e.value)
    for key in ("INT_DAY", "INTERPOLATE", "OUTPUT_TSI", "DOY_RANGE", "MOVING_MAX"):
        assert key in text
    assert len(e.value.problems) == 5


def test_date_format_is_checked():
    with pytest.raises(ForcePrmError, match="DATE_RANGE"):
        _read("DATE_RANGE = 2018-1-1 2020-12-31\n")


def test_missing_required_key():
    with pytest.raises(ForcePrmError, match="INDEX: not set"):
        parse_force_prm(BASE.replace("INDEX = NDVI\n", ""))


def test_unknown_key_is_an_error_with_its_name():
    with pytest.raises(ForcePrmError, match="'NOT_A_KEY'"):
        _read("NOT_A_KEY = 3\n")


@pytest.mark.parametrize("tag,word", [("CSO", "clear-sky"), ("LEVEL3", "Level 3"), ("LEVEL2", "Level 2"), ("TRAIN", "train")])
def test_other_module_is_refused_saying_which(tag, word):
    with pytest.raises(ForcePrmError, match=word):
        parse_force_prm(f"++PARAM_{tag}_START++\nDIR_LOWER = /a\n++PARAM_{tag}_END++\n")


def test_not_a_prm_at_all():
    with pytest.raises(ForcePrmError, match="must start with"):
        parse_force_prm("hello\n")
    with pytest.raises(ForcePrmError, match="empty"):
        parse_force_prm("  \n")


def test_bom_is_accepted():
    assert _read(base="\ufeff" + BASE)["INDEX"] == ("NDVI",)


# ---- the legacy keys ---------------------------------------------------------------------------------------------------------

LEGACY_OFF = ("BLOCK_SIZE = 3000\nLSP = VSS\nLSP_DOY_PREV_YEAR = 273\nLSP_DOY_NEXT_YEAR = 91\nLSP_HEMISPHERE = NORTH\nLSP_N_SEGMENT = 4\n"
              "LSP_AMP_THRESHOLD = 0.2\nLSP_MIN_VALUE = 500\nLSP_MIN_AMPLITUDE = 500\nSTANDARDIZE_LSP = NONE\nOUTPUT_LSP = FALSE\n"
              "OUTPUT_SPL = FALSE\nOUTPUT_TRP = FALSE\nOUTPUT_CAP = FALSE\n")


def test_there_are_14_legacy_keys():
    assert len(fp.LEGACY_KEYS) == 14
    assert not set(fp.LEGACY_KEYS) & set(fp.PARAMETERS)


def test_legacy_keys_disabled_are_accepted_with_a_warning():
    with pytest.warns(UserWarning, match="older than 3.11"):
        p = parse_force_prm(BASE + LEGACY_OFF).validate()
    assert set(p.legacy) == set(fp.LEGACY_KEYS)
    assert {k for k, _, _ in p.ignored()} >= set(fp.LEGACY_KEYS)


@pytest.mark.parametrize("key", fp.LEGACY_OUTPUTS)
def test_legacy_output_enabled_is_refused_by_name(key):
    with pytest.raises(ForcePrmUnsupported, match=key) as e:
        _read(f"{key} = TRUE\n")
    assert [k for k, _, _ in e.value.unsupported] == [key]


# ---- every unsupported parameter is refused by name ---------------------------------------------------------------------------

REFUSED = [
    ("FILE_PYTHON = /p.py\nOUTPUT_PYP = TRUE\n", "OUTPUT_PYP"),
    ("FILE_RSTATS = /r.r\nOUTPUT_RSP = TRUE\n", "OUTPUT_RSP"),
    ("REDUCE_PSF = TRUE\n", "REDUCE_PSF"),
    ("USE_L2_IMPROPHE = TRUE\n", "USE_L2_IMPROPHE"),
    ("DIR_MASK = /m\nBASE_MASK = mask.tif\n", "DIR_MASK"),
    ("OUTPUT_EXPLODE = TRUE\n", "OUTPUT_EXPLODE"),
    ("OUTPUT_FORMAT = ENVI\n", "OUTPUT_FORMAT"),
    ("OUTPUT_FORMAT = COG\n", "OUTPUT_FORMAT"),
    ("ADAPTIVE_RANGE = TRUE\n", "ADAPTIVE_RANGE"),
    ("ADAPTIVE_RANGE = TRUE\nDIR_ADAPTIVE_RANGE = /a\nBASE_ADAPTIVE_RANGE = a.tif b.tif\n", "DIR_ADAPTIVE_RANGE"),
    ("INDEX = SMA\nFILE_ENDMEM = /e.txt\n", "INDEX"),
    ("INDEX = NDVI SMA\nOUTPUT_RMS = TRUE\nFILE_ENDMEM = /e.txt\nSMA_SUM_TO_ONE = FALSE\n", "OUTPUT_RMS"),
    ("READ_ERROR_PRIMARY = YOLO\n", "READ_ERROR_PRIMARY"),
    ("INDEX = kNDVI\n", "INDEX"),
    ("INDEX = NDVIre1n\n", "INDEX"),
    ("INDEX = ARVI\n", "INDEX"),
    ("INTERPOLATE = RBF\nRBF_SIGMA = 32 16 8\n", "RBF_SIGMA"),
    ("INTERPOLATE = RBF\nRBF_CUTOFF = 0\n", "RBF_CUTOFF"),
    ("OUTPUT_TRY = TRUE\nTREND_CONF = 1\n", "TREND_CONF"),
    ("OUTPUT_TRY = TRUE\nFOLD_TYPE = SKW\n", "OUTPUT_TRY"),
    ("SPECTRAL_ADJUST = TRUE\nSENSORS = SEN2A LND08\nTARGET_SENSOR = SEN2A\n", "SPECTRAL_ADJUST"),
]


@pytest.mark.parametrize("extra,key", REFUSED)
def test_unsupported_is_refused_by_name_before_anything_runs(extra, key):
    # the first occurrence of a key wins, so the replaced keys go first
    prm = parse_force_prm(_compose(extra))
    with pytest.raises(ForcePrmUnsupported) as e:
        prm.validate(warn=False)
    assert key in {k for k, _, _ in e.value.unsupported}, e.value.unsupported
    assert key in str(e.value)
    with pytest.raises(ForcePrmUnsupported):
        plan_force_tsa(prm)


def test_unsupported_listed_all_at_once():
    with pytest.raises(ForcePrmUnsupported) as e:
        _read("REDUCE_PSF = TRUE\nOUTPUT_EXPLODE = TRUE\n")
    assert {k for k, _, _ in e.value.unsupported} == {"REDUCE_PSF", "OUTPUT_EXPLODE"}


def test_inactive_unsupported_keys_are_not_refused_but_listed():
    p = _read("ADAPTIVE_START = 700000\nSMA_NON_NEG = FALSE\nFILE_PYTHON = /p.py\nSTANDARDIZE_POL = CENTER\n")
    names = {k for k, _, _ in p.ignored()}
    assert {"ADAPTIVE_START", "SMA_NON_NEG", "FILE_PYTHON", "STANDARDIZE_POL"} <= names
    warns = " ".join(p.warnings_())
    assert "FILE_PYTHON" in warns and "STANDARDIZE_POL" in warns


def test_validate_false_returns_the_object_anyway():
    p = parse_force_prm(BASE + "REDUCE_PSF = TRUE\n")
    assert p.unsupported()[0][0] == "REDUCE_PSF"


# ---- FORCE's own cross checks -------------------------------------------------------------------------------------------------

def test_polar_needs_two_years_and_an_interpolation():
    with pytest.raises(ForcePrmError, match="Polarmetrics require INTERPOLATE"):
        _read("OUTPUT_POL = TRUE\n")
    with pytest.raises(ForcePrmError, match="one year"):
        _read("OUTPUT_POL = TRUE\nINTERPOLATE = RBF\n", base=BASE.replace("2018-01-01 2020-12-31", "2018-01-01 2018-12-31"))


def test_no_product_asked_is_an_error():
    with pytest.raises(ForcePrmError, match="no product"):
        parse_force_prm(BASE.replace("OUTPUT_TSS = TRUE", "OUTPUT_TSS = FALSE")).validate()


def test_dir_mask_needs_a_base_mask():
    with pytest.raises(ForcePrmError, match="BASE_MASK"):
        _read("DIR_MASK = /m\n")


def test_target_sensor_must_have_the_bands():
    with pytest.raises(ForcePrmError, match="TARGET_SENSOR"):
        _read("TARGET_SENSOR = LND08\n")


def test_index_needs_bands_of_the_sensors():
    with pytest.raises(ForcePrmError, match="REDEDGE1"):
        _read("INDEX = NDRE1\nSENSORS = LND08\nTARGET_SENSOR = LND08\n")
    with pytest.raises(ForcePrmError, match="NOTANINDEX"):
        parse_force_prm(BASE.replace("NDVI", "NOTANINDEX")).validate()


def test_missing_keys_take_defaults_and_warn_once():
    with pytest.warns(UserWarning, match="template default"):
        p = parse_force_prm(BASE).validate()
    assert p["RESOLUTION"] == 10 and "ABOVE_NOISE" in p.defaulted


# ---- the plan -----------------------------------------------------------------------------------------------------------------

def _plan(extra="", base=BASE):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return plan_force_tsa(parse_force_prm(_compose(extra, base)))


def test_plan_is_declarative_and_uses_force_calendar():
    pl = _plan("INTERPOLATE = RBF\nOUTPUT_TSI = TRUE\nOUTPUT_POL = TRUE\nOUTPUT_PCT = TRUE\nOUTPUT_STM = TRUE\n")
    steps = {s.id: s for s in pl.indices[0].steps}
    assert steps["tsi"].func == "zeit.interpolate"
    assert steps["tsi"].args["calendar"] == "force" and steps["tsi"].args["nodata"] is None and steps["tsi"].int16
    assert steps["tsi"].args["method"] == "rbf" and steps["tsi"].args["sigma"] == [8.0, 16.0, 32.0]
    assert steps["pol"].args["calendar"] == "force" and steps["pct"].args["calendar"] == "force"
    assert steps["stm"].args["metrics"] == ["p25", "median", "p75", "mean", "std"]
    assert pl.product_names() == ["TSS", "TSI", "STM", "VSS-POL", "VPS-POL", "VES-POL", "VSA-POL", "RMR-POL", "IGS-POL", "PCX", "PCY"]
    assert pl.write_args["target"] == "SEN2L" and pl.write_args["date_range"] == ("2018-01-01", "2020-12-31")
    assert pl.file_names("NDVI")[0] == "20180101-20201231_001-365_HL_TSA_SEN2L_NDVI_TSS.tif"


def test_interpolation_arguments_per_method():
    a = _plan("INTERPOLATE = MOVING\nMOVING_MAX = 24\nOUTPUT_TSI = TRUE\n").indices[0].step("tsi").args
    assert a["method"] == "moving" and a["window"] == 24.0
    a = _plan("INTERPOLATE = HARMONIC\nHARMONIC_MODES = 2\nHARMONIC_TREND = FALSE\nHARMONIC_FIT_RANGE = 2018-01-01 2019-12-31\n"
              "OUTPUT_TSI = TRUE\nOUTPUT_NRT = TRUE\n").indices[0]
    assert a.step("tsi").args["modes"] == 2 and a.step("tsi").args["trend"] is False
    assert a.step("tsi").args["fit"] == ("2018-01-01", "2019-12-31")
    assert a.step("nrt").product == "NRT"


def test_nrt_is_dropped_unless_harmonic():
    pl = _plan("INTERPOLATE = RBF\nOUTPUT_NRT = TRUE\n")
    assert "nrt" not in {s.id for s in pl.indices[0].steps}
    assert any("OUTPUT_NRT" in w for w in pl.warnings)


def test_interpolate_none_makes_the_tsi_the_tss():
    s = _plan("OUTPUT_TSI = TRUE\n").indices[0].step("tsi")
    assert s.func == "=" and s.inputs == ("tss",)


def test_standardization_is_the_last_step_and_replaces_the_written_product():
    ch = _plan("INTERPOLATE = LINEAR\nOUTPUT_TSI = TRUE\nOUTPUT_TRY = TRUE\nOUTPUT_FBY = TRUE\nSTANDARDIZE_TSI = NORMALIZE\n"
               "STANDARDIZE_FOLD = CENTER\n").indices[0]
    ids = [s.id for s in ch.steps]
    assert ids[-2:] == ["tsi_std", "fold_year_std"]
    assert ch.step("tsi").product is None and ch.step("tsi_std").product == "TSI"
    assert ch.step("fold_year_std").args["method"] == "center"
    assert ch.step("trend_year").inputs == ("fold_year",)             # the trend reads the unstandardized fold


def test_fold_without_output_is_still_computed_for_trend_and_change():
    ch = _plan("OUTPUT_CAM = TRUE\nINTERPOLATE = LINEAR\nFOLD_TYPE = Q50\n").indices[0]
    assert ch.step("fold_month").product is None and ch.step("fold_month").args["metrics"] == ["median"]
    assert ch.step("change_month").product == "CAM"


def test_pct_alone_warns_that_force_writes_zeros():
    pl = _plan("OUTPUT_PCT = TRUE\nINTERPOLATE = RBF\n")
    assert any("PCX and PCY all zero" in w for w in pl.warnings)


def test_tro_cao_use_pol_series():
    ch = _plan("OUTPUT_TRO = TRUE\nOUTPUT_CAO = TRUE\nINTERPOLATE = RBF\nPOL = DSS VPS\n").indices[0]
    assert ch.step("tro").write == {"series": "pol"} and ch.step("tro").each
    assert ch.step("pol").product is None


def test_spectral_adjust_loads_all_bands_and_filters_on_blue():
    pl = _plan("SPECTRAL_ADJUST = TRUE\nABOVE_NOISE = 3\nBELOW_NOISE = 1\nINDEX = NDVI\n", base=BASE.replace("SEN2A SEN2B", "SEN2A"))
    assert pl.load.args["bands"] is None and pl.load.args["noise_band"] == "BLUE" and pl.adjust is not None
    assert pl.write_args["target"] == "SEN2A" or pl.write_args["target"] == "SEN2L"


def test_options_and_describe_text():
    pl = _plan("NTHREAD_COMPUTE = 6\nCHUNK_SIZE = 2000 2000\nINTERPOLATE = RBF\nOUTPUT_TSI = TRUE\n")
    assert pl.options["n_jobs"] == 6 and pl.options["chunk_size"] == (2000.0, 2000.0)
    assert plan_force_tsa(pl.prm, n_jobs=3).options["n_jobs"] == 3
    text = str(pl)
    assert "zeit.load_force_ard(" in text and "zeit.interpolate(tss" in text and "zeit.save_force_tsa(" in text
    assert text == pl.describe()


# ---- the five project .prm and real files -----------------------------------------------------------------------------------

def _plan_file(f):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return plan_force_tsa(read_force_prm(f))


def test_project_prm_1_landsat_nir_monthly():
    pl = _plan_file(DATA / "p1_landsat_nir_monthly.prm")
    assert pl.load.args["bands"] == ["NIR"] and pl.load.args["noise_band"] == "NIR"
    assert pl.product_names() == ["FBM"] and pl.indices[0].spec.kind == "band"
    assert pl.indices[0].step("fold_month").args["metrics"] == ["mean"]


def test_project_prm_2_sentinel2_rbf_indices():
    pl = _plan_file(DATA / "p2_sen2_rbf_indices.prm")
    assert [i.name for i in pl.indices] == ["NDVI", "EVI", "NBR", "TC-BRIGHT", "TC-GREEN", "TC-WET"]
    assert pl.load.args["bands"] == ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"] and pl.load.args["noise_band"] == "BLUE"
    assert pl.product_names("TC-WET") == ["TSS", "TSI"]


def test_project_prm_3_savi_loads_blue_for_the_noise_filter():
    pl = _plan_file(DATA / "p3_sen2_savi_ndwi.prm")
    assert [i.name for i in pl.indices] == ["SAVI", "NDWI", "NBR", "NDMI"]
    assert pl.load.args["noise_band"] == "BLUE"


def test_project_prm_4_evi_polar():
    pl = _plan_file(DATA / "p4_evi_polar.prm")
    assert pl.load.args["bands"] == ["BLUE", "RED", "NIR"]
    assert pl.product_names().count("PCX") == 1
    assert len([n for n in pl.product_names() if n.endswith("-CAO")]) == 9
    assert pl.indices[0].spec.params["f"] == (2.5, 6.0, 7.5, 1.0)


def test_project_prm_5_evi_folds():
    pl = _plan_file(DATA / "p5_evi_folds.prm")
    assert pl.product_names() == ["FBY", "FBQ", "FBM"]


def test_ndvi_alone_loads_red_and_nir_and_filters_on_red():
    pl = _plan()
    assert pl.load.args["bands"] == ["RED", "NIR"] and pl.load.args.get("noise_band") is None
    pl = _plan("ABOVE_NOISE = 3\nBELOW_NOISE = 1\n")
    assert pl.load.args["noise_band"] == "RED"


def _real_prms():
    out = []
    for pat in (r"C:\Users\eduar\AppData\Local\Temp\zeit-vs-force_tsa\ref\prm\*.prm",
                r"C:\Users\eduar\AppData\Local\Temp\zeit-vs-force_noise_tsa\*\prm\*.prm"):
        out += sorted(glob.glob(pat))
    return out


def test_real_force_prm_files_are_read():
    files = _real_prms()
    if not files:
        pytest.skip("no reference .prm files of the FORCE comparisons")
    n = 0
    for f in files:
        if not Path(f).read_text(errors="replace").lstrip().startswith("++PARAM_TSA_START++"):
            with pytest.raises(ForcePrmError, match="not of the time series"):
                read_force_prm(f)
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pl = plan_force_tsa(read_force_prm(f))
        assert pl.product_names(), f
        n += 1
    assert n > 0


def test_force_docs_template_and_legacy_tutorial():
    src = _need_src()
    tmpl = src / "docs" / "source" / "_static" / "parameter-files" / "parameter_TSA.prm"
    if tmpl.exists():
        p = read_force_prm(tmpl, validate=False)
        assert p.defaulted == () or set(p.defaulted) <= {"DIR_PROVENANCE"}
        assert not p.legacy
    leg = src / "docs" / "source" / "_static" / "parameter-files" / "tutorials" / "lcf" / "20_lcf_stm_vegetation.prm"
    if leg.exists():
        p = read_force_prm(leg, validate=False)
        assert p.legacy
        assert "CHUNK_SIZE" in p.defaulted
        assert any("older than 3.11" in n for n in p.notes)


# ---- radar -------------------------------------------------------------------------------------------------------------------

RADAR = ("SENSORS = S1AID S1BID\nINDEX = VV VH\nPRODUCT_TYPE_MAIN = SIG\nPRODUCT_TYPE_QUALITY = NULL\n"
         "TARGET_SENSOR = S1AID\n")


def test_radar_plan_reads_sig_without_quality():
    plan = plan_force_tsa(_read(RADAR + "ABOVE_NOISE = 3\n"))
    assert plan.load.args["product"] == "SIG" and plan.load.args["quality"] == "NULL"
    assert plan.load.args["bands"] == ["VV", "VH"] and plan.load.args["noise_band"] == "VV"
    assert [p.name for p in plan.indices] == ["VV", "VH"] and plan.write_args["target"] == "S1AID"
    one = plan_force_tsa(_read(RADAR.replace("VV VH", "VH") + "ABOVE_NOISE = 3\n"))
    assert one.load.args["bands"] == ["VH"] and one.load.args["noise_band"] == "VH"


def test_radar_target_sensor_is_derived_and_checked():
    base = BASE.replace("SENSORS = SEN2A SEN2B\n", "SENSORS = S1AID S1BID\n").replace("INDEX = NDVI", "INDEX = VV")
    assert plan_force_tsa(_read(base=base)).write_args["target"] == "FULLP"
    assert plan_force_tsa(_read("SENSORS = S1AID VVVHP\n", base=base)).write_args["target"] == "VVVHP"
    with pytest.raises(ForcePrmError, match="TARGET_SENSOR"):
        _read(RADAR.replace("= S1AID\n", "= VVVHP\n"))              # 2 bands for sensors that share 4, as FORCE


def test_radar_with_boa_follows_force_and_warns():
    prm = parse_force_prm(_compose("SENSORS = S1AID\nINDEX = VV\n"))
    assert any("PRODUCT_TYPE_MAIN = BOA" in w for w in prm.warnings_())
    args = plan_force_tsa(prm.validate(warn=False)).load.args
    assert args["product"] == "BOA" and args["quality"] == "QAI"


@pytest.mark.parametrize("extra,match", [
    ("INDEX = NDVI\n", "NIR, RED"),                             # an optical index with radar sensors
    ("SENSORS = S1AID SEN2A\n", "no band in common"),
    ("PRODUCT_TYPE_MAIN = NULL\n", "PRODUCT_TYPE_MAIN"),
])
def test_radar_errors_as_force(extra, match):
    with pytest.raises(ForcePrmError, match=match):
        _read(extra, base=_compose(RADAR))


def test_other_products_pass_to_the_reader():
    args = plan_force_tsa(_read("PRODUCT_TYPE_MAIN = BAP\nPRODUCT_TYPE_QUALITY = INF\n")).load.args
    assert args["product"] == "BAP" and args["quality"] == "INF"
    assert "product" not in plan_force_tsa(_read()).load.args


# ---- the tables against the FORCE source -------------------------------------------------------------------------------------

def test_table_covers_every_key_of_the_tsa_block_of_param_hl():
    src = _need_src()
    text = (src / "src" / "modules" / "higher-level" / "param-hl.c").read_text(encoding="utf-8", errors="replace")
    text = re.sub(r"^\s*//.*$", "", text, flags=re.M)               # a commented registration (OUTPUT_OVERWRITE) is not a key
    keys = set()
    for fn in ("register_higher", "register_ard1", "register_ard2", "register_adr", "register_tsa"):
        m = re.search(rf"\bvoid {fn}\s*\([^)]*\)\s*\{{(.*?)\n\}}", text, re.S)
        assert m, fn
        keys |= set(re.findall(r"register_\w+_par\(\s*params\s*,\s*\"([A-Z0-9_]+)\"", m.group(1)))
    assert len(keys) > 90
    assert keys - set(fp.PARAMETERS) == set(), "keys of FORCE the table lacks"
    assert set(fp.PARAMETERS) - keys == set(), "keys of the table FORCE does not have"


def test_every_key_has_a_state_and_a_reason():
    assert {p.status for p in fp.PARAMETERS.values()} <= {fp.SUPPORTED, fp.IGNORED, fp.UNSUPPORTED}
    assert all(p.how for p in fp.PARAMETERS.values())
    rows = fp.parameter_table()
    assert len(rows) == len(fp.PARAMETERS) + 14


def test_enums_match_zeit_and_force():
    from zeit._tsa import POLAR_NAMES

    assert tuple(fp._POL) == tuple(POLAR_NAMES)
    src = _src()
    if src is not None:
        enum = (src / "src" / "modules" / "cross-level" / "enum-cl.c").read_text(encoding="utf-8", errors="replace")
        for name in fp._POL + fp._QAI:
            assert f'"{name}"' in enum, name


def test_index_table_matches_force_indices_json():
    src = _need_src()
    data = json.loads((src / "misc" / "runtime-data" / "indices.json").read_text(encoding="utf-8"))
    force = {k: v["band_names"] for k, v in data.items()}
    assert set(fp.INDEX_TABLE) <= set(force)
    for name, spec in fp.INDEX_TABLE.items():
        assert list(spec.bands) == list(force[name]), name
    assert set(force) - set(fp.INDEX_TABLE) <= {"SMA"}
