"""Shared pytest fixtures."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from healthcare_analysis.preprocess import REQUIRED_COLUMNS  # noqa: E402


def make_row(**overrides):
    """Return one valid raw record, with optional field overrides."""
    row = {
        "patient_id": "P00001", "admission_date": "2023-05-10", "age": "45",
        "gender": "Male", "region": "Urban", "diagnosis": "Hypertension",
        "bmi": "26.5", "systolic_bp": "130", "smoker": "No",
        "length_of_stay": "4", "treatment_cost": "20000",
        "readmitted_30d": "No",
    }
    row.update(overrides)
    return row


@pytest.fixture
def valid_df():
    """Six clean, distinct raw records."""
    rows = [make_row(patient_id=f"P{i:05d}", age=str(30 + i * 5),
                     diagnosis=d, readmitted_30d=r,
                     admission_date=f"2023-0{i + 1}-10")
            for i, (d, r) in enumerate([
                ("Hypertension", "Yes"), ("Hypertension", "No"),
                ("Dengue", "No"), ("Dengue", "No"),
                ("Heart Disease", "Yes"), ("Heart Disease", "Yes")])]
    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)
