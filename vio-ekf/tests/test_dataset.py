import pytest

pytestmark = pytest.mark.skip(reason="TODO: vio.dataset not implemented")


def test_write_read_roundtrip(tmp_path):
    """Writing then reading an ASL sequence returns identical data (int64 ns timestamps)."""


def test_read_euroc_headers():
    """EuRoC column headers parse (see docs/dataset_format.md)."""


def test_landmark_files_roundtrip(tmp_path):
    """landmarks0/map.csv and landmarks0/data.csv roundtrip."""
