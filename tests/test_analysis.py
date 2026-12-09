"""Tests for healthcare_analysis.analysis."""

import pytest

from healthcare_analysis import analysis
from healthcare_analysis.preprocess import clean_data


@pytest.fixture
def clean_df(valid_df):
    return clean_data(valid_df)[0]


def test_summary_statistics_columns(clean_df):
    stats = analysis.summary_statistics(clean_df)
    assert list(stats.columns) == ["mean", "median", "std", "min", "max"]
    assert stats.loc["age", "min"] == 30


def test_frequency_percentages_sum_to_100(clean_df):
    freq = analysis.frequency_distribution(clean_df, "diagnosis")
    assert freq["percent"].sum() == pytest.approx(100, abs=0.1)
    assert freq["count"].sum() == len(clean_df)


def test_frequency_invalid_column_raises(clean_df):
    with pytest.raises(KeyError):
        analysis.frequency_distribution(clean_df, "not_a_column")


def test_readmission_rate_values(clean_df):
    rate = analysis.readmission_rate_by(clean_df)
    assert rate["Heart Disease"] == 100.0
    assert rate["Dengue"] == 0.0
    assert rate["Hypertension"] == 50.0


def test_monthly_admissions_sorted(clean_df):
    monthly = analysis.monthly_admissions(clean_df)
    assert list(monthly.index) == sorted(monthly.index)
    assert monthly.sum() == len(clean_df)


def test_correlation_in_range(clean_df):
    value = analysis.correlation(clean_df, "age", "age")
    assert value == 1.0
