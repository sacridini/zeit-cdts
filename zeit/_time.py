"""Dates of a cube: parsed from band names and file names, and converted to the
time units each algorithm works in (years, ordinal days, fractional years)."""

import itertools
import math
import re
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Band descriptions and file names, most specific first. Each pattern captures the
# date in a group named "date", parsed with the format next to it.
_DATE_PATTERNS = [
    (re.compile(r"(?<!\d)(?P<date>\d{4}-\d{2}-\d{2})(?!\d)"), "%Y-%m-%d"),
    (re.compile(r"(?<!\d)(?P<date>\d{4}_\d{2}_\d{2})(?!\d)"), "%Y_%m_%d"),
    (re.compile(r"(?<!\d)(?P<date>\d{4}\.\d{2}\.\d{2})(?!\d)"), "%Y.%m.%d"),
    (re.compile(r"(?<!\d)(?P<date>\d{8})(?!\d)"), "%Y%m%d"),
    (re.compile(r"(?<!\d)(?P<date>\d{7})(?!\d)"), "%Y%j"),
    # A year and a month (monthly files): the first day of the month. After the day
    # layouts, so that a full date keeps winning; a date that is not valid (2001-02-30)
    # is not read as a month, hence the lookahead for a further number.
    (re.compile(r"(?<!\d)(?P<date>\d{4}-\d{2})(?!\d|-\d)"), "%Y-%m"),
    (re.compile(r"(?<!\d)(?P<date>\d{4}_\d{2})(?!\d|_\d)"), "%Y_%m"),
    (re.compile(r"(?<!\d)(?P<date>\d{4}\.\d{2})(?!\d|\.\d)"), "%Y.%m"),
    # compact: only years 1800-2100 and months 01-12, so that a Landsat path/row (218012)
    # is not December 2180
    (re.compile(r"(?<!\d)(?P<date>(?:1[89]\d\d|20\d\d|2100)(?:0[1-9]|1[0-2]))(?!\d)"), "%Y%m"),
]
_YEAR = re.compile(r"(?<!\d)(?P<date>(?:1[89]|2[01])\d{2})(?!\d)")
# A band description that is only a year: "1985", "yr1985", "year_1985", "y1985".
_YEAR_LABEL = re.compile(r"^(?:yr|year|y)?[_\- ]?(?P<date>\d{4})$", re.I)


def _strptime(text: str, fmt: str) -> Optional[pd.Timestamp]:
    try:
        stamp = datetime.strptime(text, fmt)
    except ValueError:
        return None
    if not 1800 <= stamp.year <= 2199:
        return None
    return pd.Timestamp(stamp)


def find_date(text: str, date_format: Optional[str] = None) -> Optional[Tuple[pd.Timestamp, str]]:
    """The first date in a file name or band description, and the text left once
    the date and its separator are removed (``"2020-01-15_red"`` -> ``"red"``).

    ``date_format`` (strptime) parses the whole text or the first run of characters
    that matches it; without it the usual layouts are tried, most specific first:
    ``YYYY-MM-DD`` (also ``_`` and ``.``), ``YYYYMMDD``, ``YYYYDOY``, then a year and
    a month (``2001-02``, ``2001_02``, ``2001.02``, ``200102``; the first day of the
    month), then a lone year. A six-digit run is a month only when it reads as year
    (1800-2100) and month (01-12), so a path/row such as ``221071`` or ``218012`` is
    not a date.
    """
    text = str(text).strip()
    if date_format is not None:
        stamp = _strptime(text, date_format)
        if stamp is not None:
            return stamp, ""
        pattern = re.escape(date_format)
        for code, regex in (("%Y", r"\d{4}"), ("%m", r"\d{2}"), ("%d", r"\d{2}"), ("%j", r"\d{3}"),
                            ("%y", r"\d{2}"), ("%H", r"\d{2}"), ("%M", r"\d{2}"), ("%S", r"\d{2}")):
            pattern = pattern.replace(re.escape(code), regex)
        match = re.search(pattern, text)
        if match is None:
            return None
        stamp = _strptime(match.group(0), date_format)
        return (stamp, _rest(text, match)) if stamp is not None else None

    match = _YEAR_LABEL.match(text)
    if match:
        return pd.Timestamp(int(match.group("date")), 1, 1), ""
    for regex, fmt in _DATE_PATTERNS:
        for match in regex.finditer(text):
            stamp = _strptime(match.group("date"), fmt)
            if stamp is not None:
                return stamp, _rest(text, match)
    match = _YEAR.search(text)
    if match:
        return pd.Timestamp(int(match.group("date")), 1, 1), _rest(text, match)
    return None


def _rest(text: str, match: "re.Match") -> str:
    rest = text[:match.start()] + text[match.end():]
    return rest.strip("_- .")


def dates_from_labels(labels: Sequence[Any]) -> Optional[Tuple[pd.DatetimeIndex, Optional[List[str]]]]:
    """Dates of band descriptions, when every one holds a date.

    Returns ``(dates, band_names)``: ``band_names`` is ``None`` when the labels are
    dates only (``yr1985``, ``2020-01-15``), or the spectral band of each label
    when they are ``date_band`` pairs (``2020-01-15_red``).
    """
    if len(labels) == 0 or any(lab is None or str(lab).strip() == "" for lab in labels):
        return None
    found = [find_date(str(lab)) for lab in labels]
    if any(f is None for f in found):
        return None
    dates = pd.DatetimeIndex([f[0] for f in found])
    rests = [f[1] for f in found]
    if all(r == "" for r in rests):
        return (dates, None) if dates.is_unique else None
    if any(r == "" for r in rests):
        return None
    return dates, _without_scene_ids(dates, rests, [str(lab) for lab in labels])


def _without_scene_ids(dates: pd.DatetimeIndex, names: List[str], labels: Sequence[str]) -> List[str]:
    """The band names of a stack whose labels also carry the id of each image's scene.

    Earth Engine's ``toBands`` names a band ``<scene id>_<band>`` and the id changes with the image, so the
    bands of an image would share no name with those of the others. When every image has the same number of
    bands, one image after the other, the name of a band is the ending its labels have in common, without
    the parts of the id (with a digit) that all the bands share. A date can have more than one image
    (Landsat 7 and 9, or HLS L30 and S30, on the same day): its band names then repeat. Names that already
    repeat stay as they are.
    """
    by_date: Dict[Any, set] = {}
    for date, name in zip(dates, names):
        by_date.setdefault(date, set()).add(name)
    if len(by_date) < 2 or all(v == by_date[dates[0]] for v in by_date.values()):
        return names
    runs = [len(list(group)) for _, group in itertools.groupby(dates)]
    longest = math.gcd(*runs)
    # the most bands an image can have first: fewer would take a common ending (mean_ndvi, std_ndvi) for a band
    for size in range(longest, 0, -1):
        if longest % size == 0:
            found = _bands_of_images(dates, names, labels, size)
            if found is not None:
                return found * (len(names) // size)
    return names


def _bands_of_images(dates: pd.DatetimeIndex, names: List[str], labels: Sequence[str],
                     size: int) -> Optional[List[str]]:
    """The names of the ``size`` bands of each image, or None when the labels are not those of such images."""
    parts = [str(label).strip().split("_") for label in labels]
    found: List[List[str]] = []
    for k in range(size):
        ending: List[str] = []
        for column in zip(*(reversed(p) for p in parts[k::size])):
            if len(set(column)) != 1:
                break
            ending.insert(0, column[0])
        if not ending:
            return None
        found.append(ending)
    # what is left of a label is the id of its image: one for all its bands, another for the next image
    ids = [tuple(p[:len(p) - len(found[b % size])]) for b, p in enumerate(parts)]
    images = ids[::size]
    if any(ids[b] != images[b // size] for b in range(len(ids))) or len(set(images)) != len(images):
        return None
    for n in range(1, len(images)):
        if dates[n * size] != dates[(n - 1) * size]:
            continue
        # a second image of a date: the labels are not "<date>_<band>", and the two ids differ in a number
        if any(re.fullmatch(r"[\d\-_.]+[_\-. ]" + re.escape(names[b]), str(labels[b]).strip())
               for b in (n * size, (n - 1) * size)):
            return None
        if not any(c.isdigit() for part in set(images[n]) ^ set(images[n - 1]) for c in part):
            return None
    # the parts of the id that every image has (a tile) are not of the band's name
    while (all(len(e) > 1 for e in found) and len({e[0] for e in found}) == 1
           and (not found[0][0] or any(c.isdigit() for c in found[0][0]))):
        found = [e[1:] for e in found]
    joined = ["_".join(e) for e in found]
    return joined if len(set(joined)) == size else None


def images_of_dates(dates: pd.DatetimeIndex, names: Sequence[Any]) -> np.ndarray:
    """The number (0, 1, ...) of each band's image among those of its date: 0 everywhere when no date has
    the same band twice."""
    table = pd.DataFrame({"date": dates, "name": list(names)})
    number = table.groupby(["date", "name"]).cumcount().to_numpy()
    counts = table.groupby(["date", "name"]).size().groupby("date").nunique()
    if number.max(initial=0) == 0 or (counts == 1).all():
        return number
    # an image without some of the bands: a new one starts where a name repeats
    current: Dict[Any, Tuple[int, set]] = {}
    for b, (date, name) in enumerate(zip(dates, names)):
        image, seen = current.get(date, (0, set()))
        if name in seen:
            image, seen = image + 1, set()
        seen.add(name)
        current[date] = (image, seen)
        number[b] = image
    return number


def to_datetime_index(dates: Iterable[Any]) -> pd.DatetimeIndex:
    """Dates given by the user, as a DatetimeIndex.

    Integers up to 9999 are years (``1985`` -> 1985-01-01), other numbers fractional
    years (``2020.5``); anything else goes through ``pandas.to_datetime``.
    """
    values = list(np.asarray(dates).ravel()) if not isinstance(dates, pd.Index) else list(dates)
    if values and all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
                      for v in values):
        nums = np.asarray(values, dtype=float)
        if np.all(nums == np.round(nums)) and np.all(nums <= 9999):
            return pd.DatetimeIndex([pd.Timestamp(int(y), 1, 1) for y in nums])
        return pd.DatetimeIndex([_from_fractional_year(v) for v in nums])
    return pd.DatetimeIndex(pd.to_datetime(values))


def _from_fractional_year(value: float) -> pd.Timestamp:
    year = int(np.floor(value))
    start = pd.Timestamp(year, 1, 1)
    days = (pd.Timestamp(year + 1, 1, 1) - start).days
    return start + pd.Timedelta(np.timedelta64(int(round((value - year) * days * 86400)), "s"))


def years(time: Any) -> np.ndarray:
    """Calendar year of each date."""
    return pd.DatetimeIndex(np.asarray(time)).year.to_numpy().astype(np.int64)


def ordinal_days(time: Any) -> np.ndarray:
    """Proleptic Gregorian ordinal of each date (``datetime.toordinal``), the time
    unit of CCDC/COLD."""
    return np.array([d.toordinal() for d in pd.DatetimeIndex(np.asarray(time))], dtype=np.int64)


def fractional_years(time: Any) -> np.ndarray:
    """Each date as a decimal year (2020-07-02 -> ~2020.5)."""
    idx = pd.DatetimeIndex(np.asarray(time))
    days_in_year = np.where(idx.is_leap_year, 366.0, 365.0)
    return idx.year.to_numpy() + (idx.dayofyear.to_numpy() - 1) / days_in_year
