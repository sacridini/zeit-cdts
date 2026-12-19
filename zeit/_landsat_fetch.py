# SPDX-License-Identifier: GPL-3.0-or-later
"""Finding and fetching the Landsat Level 1 products that the Level 2 of Landsat reads: ``zeit.find_landsat_l1`` and
``zeit.download_landsat_l1``.

* ``find_landsat_l1`` searches the ``landsat-c2l1`` collection of the STAC of USGS LandsatLook (open, no login) and lists the
  Collection 2 Level 1 products with their tier, correction, cloud cover and the ``s3://usgs-landsat`` address of each file.
* ``download_landsat_l1`` downloads the files that FORCE's ``force-l2ps`` reads (``*_MTL.txt`` and the band files) from the AWS
  bucket ``usgs-landsat`` into ``<dest>/<product>/``, the layout of the USGS package that FORCE takes as a Level 1 folder. The
  bucket is *requester pays*: the AWS account of whoever downloads is charged, so it needs credentials and an explicit
  ``requester_pays=True``. (The ``https`` addresses of the STAC items ask for a USGS login and are not used.) The requests are
  signed with AWS Signature Version 4 here (``hmac`` and ``requests``, no ``boto3``); the credentials come from the usual chain
  (``AWS_ACCESS_KEY_ID`` and ``AWS_SECRET_ACCESS_KEY``, then the ``credentials`` file of ``~/.aws``).
"""

import configparser
import datetime
import hashlib
import hmac
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote

from . import _s2fetch
from ._s2fetch import ChecksumError, _Transient, _n_jobs, _run_all, _with_retry

_COLLECTION = "landsat-c2l1"
_STAC_URL = "https://landsatlook.usgs.gov/stac-server"
_BUCKET = "usgs-landsat"
_REGION = "us-west-2"
_HOST = f"{_BUCKET}.s3.{_REGION}.amazonaws.com"
_S3_ROOT = f"s3://{_BUCKET}/"

# The sensors of the Collection 2 that FORCE reads (no MSS): code of the product, name in FORCE, STAC platform, folder of the bucket.
_SENSORS = {
    "LT04": ("LND04", "LANDSAT_4", "tm"),
    "LT05": ("LND05", "LANDSAT_5", "tm"),
    "LE07": ("LND07", "LANDSAT_7", "etm"),
    "LC08": ("LND08", "LANDSAT_8", "oli-tirs"),
    "LC09": ("LND09", "LANDSAT_9", "oli-tirs"),
}
_FORCE_TO_CODE = {v[0]: k for k, v in _SENSORS.items()}
_CATEGORY_TIER = {"T1": 1, "T2": 2, "RT": 3}

_PRODUCT = re.compile(r"^(L[TEC]\d{2})_(L1[A-Z]{2})_(\d{3})(\d{3})_(\d{8})_\d{8}_02_(T1|T2|RT)$")
#: The files of the reflective bands and the thermal band that FORCE opens (``parse_metadata_landsat``, ``meta-ll.c``), by sensor.
FORCE_BANDS = {
    "OLI": ("B1", "B2", "B3", "B4", "B5", "B9", "B6", "B7", "B10"),
    "TM": ("B1", "B2", "B3", "B4", "B5", "B7", "B6"),
    "ETM": ("B1", "B2", "B3", "B4", "B5", "B7", "B6_VCID_1"),
}
_BAND_SET = {"LT04": "TM", "LT05": "TM", "LE07": "ETM", "LC08": "OLI", "LC09": "OLI"}
_TIER_MESSAGE = "tier must be 1 (L1TP in T1), 2 (also T2) or 3 (also RT), as TIER of FORCE"


def sensor_code(sensor: Any) -> str:
    """The code of the product (``"LC08"``) of a sensor given as ``LC08``, FORCE's ``LND08`` or ``Landsat 8``/``LANDSAT_8``."""
    s = re.sub(r"[\s\-_]+", "", str(sensor).strip().upper())
    if s in _SENSORS:
        return s
    if s in _FORCE_TO_CODE:
        return _FORCE_TO_CODE[s]
    m = re.match(r"^LANDSAT0?(\d)$", s)
    if m:
        for code, (_, platform, _) in _SENSORS.items():
            if platform == f"LANDSAT_{m.group(1)}":
                return code
    raise ValueError(f"unknown Landsat sensor {sensor!r}: use LT04, LT05, LE07, LC08, LC09 (or LND04 ... LND09, as in FORCE)")


def _wrs_of(wrs: Any) -> Tuple[int, int]:
    if isinstance(wrs, (tuple, list)):
        if len(wrs) != 2:
            raise ValueError("wrs must be '193023' or (path, row)")
        path, row = int(wrs[0]), int(wrs[1])
    else:
        text = str(wrs).strip()
        if not re.match(r"^\d{6}$", text):
            raise ValueError(f"{wrs!r} is not a WRS-2 path and row such as '193023' or (193, 23)")
        path, row = int(text[:3]), int(text[3:])
    if not (1 <= path <= 233 and 1 <= row <= 248):
        raise ValueError(f"WRS-2 path {path} / row {row} is outside 1-233 / 1-248")
    return path, row


def tier_of(category: Optional[str], correction: Optional[str]) -> int:
    """The tier of a product: 1 for L1TP in T1, 2 for T2 (or a correction other than L1TP), 3 for RT (``meta-ll.c``)."""
    tier = 1 if correction is not None and "L1T" in str(correction).upper() else 2
    if category is not None:
        c = str(category).upper()
        if "RT" in c:
            tier = 3
        elif "T2" in c:
            tier = max(tier, 2)
    return tier


# --- the layout of the bucket --------------------------------------------------------------------------------------------------


def product_name(product: Any) -> str:
    """The name of a product (``LC08_L1TP_221071_20230725_20230803_02_T1``) from a name, a path or a row of ``find_landsat_l1``."""
    if hasattr(product, "to_dict") and not isinstance(product, str):
        product = product["product"]
    name = str(product).strip().replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    if not _PRODUCT.match(name):
        raise ValueError(f"{name!r} is not the name of a Landsat Collection 2 Level 1 product "
                         "(such as LC08_L1TP_221071_20230725_20230803_02_T1)")
    return name


def s3_prefix(name: str) -> str:
    """The key prefix of a product in the bucket, built from its name (``collection02/level-1/standard/...``)."""
    m = _PRODUCT.match(name)
    code, _, path, row, date, _ = m.groups()
    return f"collection02/level-1/standard/{_SENSORS[code][2]}/{date[:4]}/{path}/{row}/{name}/"


def wanted_files(name: str, bands: Optional[Sequence[str]] = None) -> List[str]:
    """The file names to download: ``<product>_MTL.txt`` and, for ``bands`` (``"B1"``... or ``"QA_PIXEL"``, ``"ANG"``), the TIFs.
    ``bands=None`` is what FORCE reads: the six reflective bands (OLI: also B1 and the cirrus B9) and the thermal band."""
    code = _PRODUCT.match(name).group(1)
    if bands is None:
        bands = FORCE_BANDS[_BAND_SET[code]]
    out = [f"{name}_MTL.txt"]
    for b in bands:
        b = str(b).strip().upper()
        if b in ("MTL", "MTL.TXT"):
            continue
        out.append(f"{name}_ANG.txt" if b in ("ANG", "ANG.TXT") else f"{name}_{b[:-4] if b.endswith('.TIF') else b}.TIF")
    seen: List[str] = []
    for f in out:
        if f not in seen:
            seen.append(f)
    return seen


# --- find_landsat_l1 -----------------------------------------------------------------------------------------------------------


def find_landsat_l1(wrs: Any = None, bbox: Optional[Sequence[float]] = None, start: Any = None, end: Any = None, *,
                    sensors: Optional[Sequence[str]] = None, tier: int = 1, max_cloud: float = 100.0,
                    limit: Optional[int] = None):
    """Search Landsat 4-9 Collection 2 Level 1 products in the ``landsat-c2l1`` collection of USGS LandsatLook (STAC, open).

    ``wrs`` is a WRS-2 path and row (``"193023"`` or ``(193, 23)``) and ``bbox`` a box (``(lon_min, lat_min, lon_max, lat_max)``,
    degrees); at least one is needed, both together are both required. ``start`` and ``end`` are dates (a bare ``end`` date
    includes its whole day). ``sensors`` is a list of ``"LT04"``, ``"LT05"``, ``"LE07"``, ``"LC08"``, ``"LC09"`` (FORCE's
    ``"LND04"`` to ``"LND09"`` also work; default: all five). ``tier`` is FORCE's ``TIER``: 1 keeps L1TP in T1, 2 adds T2, 3 adds
    RT. ``max_cloud`` is the largest cloud cover (percent) and ``limit`` the largest number of products (the most recent).

    Returns a ``pandas.DataFrame`` sorted by date with the columns ``product``, ``datetime`` (UTC), ``sensor`` (FORCE's name,
    ``"LND08"``), ``wrs`` (``"221071"``), ``path``, ``row``, ``tier``, ``category`` (``"T1"``), ``correction`` (``"L1TP"``),
    ``cloud_cover``, ``cloud_cover_land`` (percent), ``sun_elevation`` (degrees), ``s3`` (the folder of the product in the
    bucket) and ``files`` (a dict of file name to ``{"href": s3 address, "sha512": hex}``). ``download_landsat_l1`` takes a row.
    """
    import pandas as pd

    if wrs is None and bbox is None:
        raise ValueError("find_landsat_l1: give wrs= (such as '193023') or bbox=")
    if int(tier) not in (1, 2, 3):
        raise ValueError(f"find_landsat_l1: {_TIER_MESSAGE}")
    kw: Dict[str, Any] = dict(collections=[_COLLECTION])
    query: Dict[str, Any] = {}
    if wrs is not None:
        path, row = _wrs_of(wrs)
        query["landsat:wrs_path"] = {"eq": f"{path:03d}"}
        query["landsat:wrs_row"] = {"eq": f"{row:03d}"}
    if bbox is not None:
        b = [float(v) for v in bbox]
        if len(b) != 4 or not (b[0] < b[2] and b[1] < b[3]):
            raise ValueError("find_landsat_l1: bbox must be (lon_min, lat_min, lon_max, lat_max) with min < max")
        kw["bbox"] = b
    codes = [sensor_code(s) for s in (sensors if sensors is not None else _SENSORS)]
    query["platform"] = {"in": sorted({_SENSORS[c][1] for c in codes})}
    query["landsat:collection_category"] = {"in": [c for c, t in _CATEGORY_TIER.items() if t <= int(tier)]}
    if max_cloud < 100:
        query["eo:cloud_cover"] = {"lte": float(max_cloud)}
    kw["query"] = query
    t0, t1 = _s2fetch._stamp(start, False), _s2fetch._stamp(end, True)
    if t0 or t1:
        kw["datetime"] = f"{t0 or '..'}/{t1 or '..'}"
    kw["sortby"] = "-properties.datetime"
    if limit is not None:
        if int(limit) < 1:
            raise ValueError("find_landsat_l1: limit must be at least 1")
    kw["limit"] = min(int(limit), 100) if limit is not None else 100
    search = _s2fetch._stac_client(_STAC_URL).search(**kw)
    rows: List[Dict[str, Any]] = []
    for item in search.items():
        row_ = _row_of(item, codes, int(tier))
        if row_ is None:
            continue
        rows.append(row_)
        if limit is not None and len(rows) >= int(limit):
            break
    cols = ["product", "datetime", "sensor", "wrs", "path", "row", "tier", "category", "correction", "cloud_cover",
            "cloud_cover_land", "sun_elevation", "s3", "files"]
    df = pd.DataFrame(rows, columns=cols)
    if len(df):
        df = df.sort_values("datetime", kind="stable").reset_index(drop=True)
    return df


def _row_of(item: Any, codes: Sequence[str], tier: int) -> Optional[Dict[str, Any]]:
    """The row of one STAC item, or None when its sensor or tier is not wanted."""
    import pandas as pd

    p = item.properties
    name = str(item.id)
    m = _PRODUCT.match(name)
    if not m or m.group(1) not in codes:
        return None
    category, correction = p.get("landsat:collection_category") or m.group(6), p.get("landsat:correction") or m.group(2)
    t = tier_of(category, correction)
    if t > tier:
        return None
    files: Dict[str, Dict[str, Any]] = {}
    for asset in item.assets.values():
        s3 = ((asset.extra_fields.get("alternate") or {}).get("s3") or {}).get("href")
        if not s3 or not s3.startswith(_S3_ROOT):
            continue
        fname = s3.rsplit("/", 1)[-1]
        checksum = str(asset.extra_fields.get("file:checksum") or "")
        files[fname] = dict(href=s3, sha512=checksum[4:] if checksum.startswith("1340") and len(checksum) == 132 else None)
    path, row = int(m.group(3)), int(m.group(4))
    return dict(product=name, datetime=pd.Timestamp(item.datetime or p.get("datetime")), sensor=_SENSORS[m.group(1)][0],
                wrs=f"{path:03d}{row:03d}", path=path, row=row, tier=t, category=category, correction=correction,
                cloud_cover=p.get("eo:cloud_cover"), cloud_cover_land=p.get("landsat:cloud_cover_land"),
                sun_elevation=p.get("view:sun_elevation"), s3=_S3_ROOT + s3_prefix(name), files=files)


# --- AWS: credentials and signature ----------------------------------------------------------------------------------------


def _aws_credentials() -> Dict[str, Optional[str]]:
    """The AWS credentials from the environment, else the ``credentials`` file (``AWS_SHARED_CREDENTIALS_FILE`` or
    ``~/.aws/credentials``, the profile ``AWS_PROFILE`` or ``default``). Raises ``RuntimeError`` naming what is missing."""
    key, secret = os.environ.get("AWS_ACCESS_KEY_ID"), os.environ.get("AWS_SECRET_ACCESS_KEY")
    if key and secret:
        return dict(key=key, secret=secret, token=os.environ.get("AWS_SESSION_TOKEN"))
    path = Path(os.path.expanduser(os.environ.get("AWS_SHARED_CREDENTIALS_FILE") or "~/.aws/credentials"))
    profile = os.environ.get("AWS_PROFILE") or os.environ.get("AWS_DEFAULT_PROFILE") or "default"
    if path.is_file():
        parser = configparser.RawConfigParser()
        try:
            parser.read(path, encoding="utf-8")
        except configparser.Error:
            pass
        if parser.has_section(profile) and parser.has_option(profile, "aws_access_key_id") and parser.has_option(profile, "aws_secret_access_key"):
            return dict(key=parser.get(profile, "aws_access_key_id").strip(), secret=parser.get(profile, "aws_secret_access_key").strip(),
                        token=(parser.get(profile, "aws_session_token").strip() if parser.has_option(profile, "aws_session_token") else None))
    raise RuntimeError(
        "no AWS credentials found. The bucket usgs-landsat is requester pays: an AWS account is needed, and it is charged for "
        "the download. Set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY (and AWS_SESSION_TOKEN for temporary keys), or put the "
        f"profile {profile!r} in {path} (AWS_PROFILE picks another profile). SSO and role profiles are not read; export their keys.")


def _signing_key(secret: str, date: str, region: str) -> bytes:
    k = hmac.new(("AWS4" + secret).encode(), date.encode(), hashlib.sha256).digest()
    for part in (region, "s3", "aws4_request"):
        k = hmac.new(k, part.encode(), hashlib.sha256).digest()
    return k


def sign_request(creds: Dict[str, Optional[str]], key: str, now: Optional[datetime.datetime] = None) -> Dict[str, str]:
    """The headers of a signed ``GET`` of ``s3://usgs-landsat/<key>`` that pays as the requester (AWS Signature Version 4)."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    stamp, date = now.strftime("%Y%m%dT%H%M%SZ"), now.strftime("%Y%m%d")
    empty = hashlib.sha256(b"").hexdigest()
    headers = {"host": _HOST, "x-amz-content-sha256": empty, "x-amz-date": stamp, "x-amz-request-payer": "requester"}
    if creds.get("token"):
        headers["x-amz-security-token"] = str(creds["token"])
    names = sorted(headers)
    canonical = "\n".join(["GET", "/" + quote(key, safe="/-_.~"), "", "".join(f"{n}:{headers[n].strip()}\n" for n in names),
                           ";".join(names), empty])
    scope = f"{date}/{_REGION}/s3/aws4_request"
    to_sign = "\n".join(["AWS4-HMAC-SHA256", stamp, scope, hashlib.sha256(canonical.encode()).hexdigest()])
    sig = hmac.new(_signing_key(str(creds["secret"]), date, _REGION), to_sign.encode(), hashlib.sha256).hexdigest()
    headers["Authorization"] = (f"AWS4-HMAC-SHA256 Credential={creds['key']}/{scope}, SignedHeaders={';'.join(names)}, "
                                f"Signature={sig}")
    del headers["host"]
    return headers


def _send_s3(url: str, headers: Dict[str, str]):
    """The streamed GET (the tests replace it)."""
    import requests

    return requests.get(url, headers={**headers, "User-Agent": _s2fetch.USER_AGENT}, stream=True, timeout=60)


# --- download_landsat_l1 -----------------------------------------------------------------------------------------------------


def _fetch_s3(key: str, dest: Path, creds: Dict[str, Optional[str]], sha512: Optional[str]) -> bool:
    """Download ``s3://usgs-landsat/<key>`` to ``dest`` through ``dest.part``; the length is checked against the answer and the
    SHA-512 against the one of the STAC item when it is known. False when ``dest`` is already there (right checksum if known)."""
    if dest.is_file() and dest.stat().st_size > 0 and (sha512 is None or _sha512(dest) == sha512):
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    url = f"https://{_HOST}/{quote(key, safe='/-_.~')}"

    def go():
        r = _send_s3(url, sign_request(creds, key))
        code = r.status_code
        if code in _s2fetch._TRANSIENT_STATUS:
            r.close()
            raise _Transient(f"HTTP {code}")
        if code in (401, 403):
            r.close()
            raise PermissionError(f"{key}: HTTP {code}. AWS refused the request: check the credentials, that the account may read "
                                  f"s3://{_BUCKET} (requester pays) and that the keys are not expired")
        if code == 404:
            r.close()
            raise FileNotFoundError(f"{key}: not in the bucket {_BUCKET} (HTTP 404)")
        if code >= 400:
            r.close()
            raise RuntimeError(f"{url}: HTTP {code}")
        h = hashlib.sha512()
        n = 0
        try:
            with open(part, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
                    h.update(chunk)
                    n += len(chunk)
        finally:
            r.close()
        want = r.headers.get("Content-Length") if getattr(r, "headers", None) else None
        if n == 0 or (want is not None and int(want) != n):
            raise ChecksumError(f"{key}: downloaded {n} bytes, the server announced {want}")
        if sha512 is not None and h.hexdigest() != sha512:
            raise ChecksumError(f"{key}: SHA-512 {h.hexdigest()[:16]}... is not the {sha512[:16]}... of the STAC item")

    try:
        _with_retry(go, url)
        os.replace(part, dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return True


def _sha512(path: Path) -> str:
    h = hashlib.sha512()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_product(row: Any, dest: Path, bands: Optional[Sequence[str]], requester_pays: bool, n_jobs: int) -> Path:
    name = product_name(row)
    files = row["files"] if hasattr(row, "to_dict") and not isinstance(row, str) and "files" in row else None
    root = dest / name
    todo = []
    for fname in wanted_files(name, bands):
        info = (files or {}).get(fname) or {}
        href = info.get("href")
        key = href[len(_S3_ROOT):] if href else s3_prefix(name) + fname
        target = root / fname
        if target.is_file() and target.stat().st_size > 0 and (info.get("sha512") is None or _sha512(target) == info["sha512"]):
            continue
        todo.append((key, target, info.get("sha512")))
    if todo:
        if not requester_pays:
            raise ValueError(
                "download_landsat_l1: the bucket usgs-landsat (the Landsat Collection 2 on AWS) is requester pays: the AWS account "
                "that downloads is charged for the transfer, and credentials are needed. Pass requester_pays=True to accept "
                "that, with AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY set (or a profile in ~/.aws/credentials).")
        creds = _aws_credentials()
        root.mkdir(parents=True, exist_ok=True)
        _run_all([(lambda k=k, t=t, s=s: _fetch_s3(k, t, creds, s)) for k, t, s in todo], n_jobs)
    return root


def download_landsat_l1(product: Any, dest: Any = None, *, requester_pays: bool = False, bands: Optional[Sequence[str]] = None,
                        n_jobs: int = 4):
    """Download a Landsat Collection 2 Level 1 product to a folder that FORCE (and ``zeit.read_landsat_l1``) reads.

    ``product`` is the name of the product (``"LC08_L1TP_221071_20230725_20230803_02_T1"``), or a row or a ``DataFrame`` of
    ``find_landsat_l1`` (a ``DataFrame`` downloads all and returns the list). The files come from the AWS bucket ``usgs-landsat``,
    which is *requester pays*: the AWS account that downloads is charged, so ``requester_pays=True`` must be given and AWS
    credentials must exist (``AWS_ACCESS_KEY_ID`` and ``AWS_SECRET_ACCESS_KEY``, or ``~/.aws/credentials``). ``bands`` lists the
    band files (``"B1"``... ``"B10"``, ``"QA_PIXEL"``, ``"ANG"``); the default is what FORCE reads, the ``MTL.txt`` and the
    reflective and thermal bands. Each file goes to ``<name>.part`` and is renamed once its length (and the SHA-512 of the
    STAC item, for a row of ``find_landsat_l1``) match; a file already there is not downloaded again. ``dest`` is the folder
    that gets ``<product>/`` (default: the ``landsat-l1`` cache); ``n_jobs`` is the number of simultaneous downloads (at most 8).

    Returns the ``pathlib.Path`` of the product folder.
    """
    from ._cache import cache_dir

    _n_jobs(n_jobs)
    target = Path(os.path.expanduser(os.fspath(dest))) if dest is not None else cache_dir("landsat-l1")
    if hasattr(product, "iterrows"):
        return [_download_product(r, target, bands, requester_pays, n_jobs) for _, r in product.iterrows()]
    return _download_product(product, target, bands, requester_pays, n_jobs)
