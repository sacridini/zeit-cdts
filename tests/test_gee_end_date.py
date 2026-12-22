"""The last day of an Earth Engine download is included, although ``filterDate`` leaves its end out."""
import pytest

import zeit.gee.harmonization as hz


@pytest.mark.parametrize("given, end", [
    ("2023-12-31", "2024-01-01"), ("2024-02-28", "2024-02-29"), ("2023-02-28", "2023-03-01"),
    ("2023-12-31T12:00:00", "2023-12-31T12:00:00"),  # an instant
])
def test_through(given, end):
    assert hz._through(given) == end


def test_through_leaves_other_objects_alone():
    date = object()
    assert hz._through(date) is date


@pytest.mark.parametrize("sensor, collections", [("landsat", 4), ("sentinel2", 1), ("hls", 2)])
def test_every_collection_has_the_last_day(monkeypatch, sensor, collections):
    seen = []

    class Collection:
        def filterDate(self, start, end):
            seen.append((start, end))
            return self

        def __getattr__(self, name):
            return lambda *a, **k: self

    class EE:
        def __getattr__(self, name):
            return lambda *a, **k: Collection()

    monkeypatch.setattr(hz, "ee", EE())
    monkeypatch.setattr(hz, "deduplicate_by_date_orbit", lambda col: col)
    hz.get_sensor_collection("roi", "2023-01-01", "2023-12-31", sensor=sensor)
    assert seen == [("2023-01-01", "2024-01-01")] * collections
