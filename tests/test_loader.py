"""Tests for healthcare_analysis.loader."""

import json

import pytest

from healthcare_analysis.loader import load_data


def test_load_valid_csv(tmp_path, valid_df):
    path = tmp_path / "data.csv"
    valid_df.to_csv(path, index=False)
    loaded = load_data(path)
    assert len(loaded) == 6
    assert "diagnosis" in loaded.columns


def test_load_valid_json(tmp_path, valid_df):
    path = tmp_path / "data.json"
    path.write_text(json.dumps(valid_df.to_dict(orient="records")))
    assert len(load_data(path)) == 6


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "nope.csv")


def test_unsupported_format_raises(tmp_path):
    path = tmp_path / "data.xlsx"
    path.write_text("x")
    with pytest.raises(ValueError, match="Unsupported"):
        load_data(path)


def test_empty_file_raises(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(ValueError):
        load_data(path)
