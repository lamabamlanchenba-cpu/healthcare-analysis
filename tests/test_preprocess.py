"""Tests for healthcare_analysis.preprocess."""

import numpy as np
import pandas as pd
import pytest

from healthcare_analysis.preprocess import clean_data
from tests.conftest import make_row


def test_valid_input_is_standardised(valid_df):
    valid_df.loc[0, "gender"] = " m "
    valid_df.loc[1, "diagnosis"] = "HYPERTENSION"
    clean, report = clean_data(valid_df)
    assert report["clean_records"] == 6
    assert set(clean["gender"]) == {"Male"}
    assert (clean["diagnosis"] == "Hypertension").sum() == 2
    assert pd.api.types.is_datetime64_any_dtype(clean["admission_date"])


def test_missing_values_are_filled(valid_df):
    valid_df.loc[0, "age"] = np.nan
    valid_df.loc[1, "region"] = np.nan
    clean, report = clean_data(valid_df)
    assert clean["age"].notna().all()
    assert clean.loc[clean["patient_id"] == "P00001", "region"].iloc[0] \
        == "Unknown"
    assert report["missing_values_filled"]["age"] == 1


def test_duplicates_are_removed(valid_df):
    doubled = pd.concat([valid_df, valid_df.iloc[:2]], ignore_index=True)
    clean, report = clean_data(doubled)
    assert report["duplicates_removed"] == 2
    assert len(clean) == 6


def test_invalid_dates_are_dropped(valid_df):
    valid_df.loc[0, "admission_date"] = "not a date"
    valid_df.loc[1, "admission_date"] = "31/02/2023"
    clean, report = clean_data(valid_df)
    assert report["invalid_dates_removed"] == 2
    assert len(clean) == 4


def test_day_first_dates_are_parsed():
    df = pd.DataFrame([make_row(admission_date="25/12/2023")])
    clean, _ = clean_data(df)
    assert clean.loc[0, "admission_date"] == pd.Timestamp("2023-12-25")


def test_impossible_and_text_numbers(valid_df):
    valid_df.loc[0, "age"] = "250"
    valid_df.loc[1, "age"] = "52 yrs"
    valid_df.loc[2, "length_of_stay"] = "-2"
    clean, report = clean_data(valid_df)
    assert report["impossible_values_set_missing"]["age"] == 1
    assert report["impossible_values_set_missing"]["length_of_stay"] == 1
    assert clean["age"].max() < 110
    assert 52 in clean["age"].values


def test_missing_required_column_raises(valid_df):
    with pytest.raises(ValueError, match="Missing required column"):
        clean_data(valid_df.drop(columns=["diagnosis"]))
