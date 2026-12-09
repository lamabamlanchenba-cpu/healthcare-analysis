"""Clean raw admissions data: duplicates, types, text and missing values."""

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "patient_id", "admission_date", "age", "gender", "region", "diagnosis",
    "bmi", "systolic_bp", "smoker", "length_of_stay", "treatment_cost",
    "readmitted_30d",
]
NUMERIC_COLUMNS = ["age", "bmi", "systolic_bp", "length_of_stay",
                   "treatment_cost"]
CATEGORY_COLUMNS = ["gender", "region", "diagnosis", "smoker"]

# Values outside these ranges are impossible and are treated as missing.
VALID_RANGES = {
    "age": (0, 110),
    "bmi": (10, 70),
    "systolic_bp": (60, 260),
    "length_of_stay": (0, 365),
    "treatment_cost": (0, float("inf")),
}
GENDER_MAP = {"m": "Male", "male": "Male", "f": "Female",
              "female": "Female", "other": "Other"}
MISSING_TEXT = {"", "unknown", "n/a", "na", "nan", "none", "null", "?", "??"}
AGE_BINS = [-1, 17, 35, 50, 65, 200]
AGE_LABELS = ["0-17", "18-35", "36-50", "51-65", "65+"]


def validate_columns(df):
    """Check that every required column is present.

    Parameters:
        df (pandas.DataFrame): Data to check.

    Raises:
        ValueError: If one or more required columns are missing.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")


def _to_number(series):
    """Convert text to numbers, extracting digits from entries like '45 yrs'.

    Parameters:
        series (pandas.Series): Values as text or numbers.

    Returns:
        pandas.Series: Float values; unparseable entries become NaN.
    """
    text = series.astype("string").str.strip()
    found = text.str.extract(r"(-?\d+\.?\d*)", expand=False)
    return pd.to_numeric(found, errors="coerce").astype(float)


def _standardise_text(series):
    """Trim spaces, apply title case and turn placeholder text into NaN.

    Parameters:
        series (pandas.Series): Text values.

    Returns:
        pandas.Series: Cleaned text (object dtype) with NaN for missing.
    """
    text = series.astype("string").str.strip()
    text = text.mask(text.str.lower().isin(MISSING_TEXT))
    return text.str.title().astype(object)


def _parse_dates(series):
    """Parse dates written as YYYY-MM-DD or DD/MM/YYYY.

    Parameters:
        series (pandas.Series): Date strings.

    Returns:
        pandas.Series: datetime64 values; invalid dates become NaT.
    """
    text = series.astype("string").str.strip()
    iso = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    day_first = pd.to_datetime(text, format="%d/%m/%Y", errors="coerce")
    return iso.fillna(day_first)


def clean_data(df):
    """Clean the raw dataset and report what was changed.

    Steps: validate columns, remove exact duplicates, standardise text,
    convert numeric columns, set impossible values to missing, drop rows with
    an invalid admission date or unknown outcome, fill remaining gaps
    (median for numbers, 'Unknown' for categories) and add derived columns.

    Parameters:
        df (pandas.DataFrame): Raw data from ``load_data``.

    Returns:
        tuple: ``(clean_df, report)`` where ``report`` is a dict of counts.

    Raises:
        ValueError: If a required column is missing.
    """
    validate_columns(df)
    report = {"raw_records": len(df)}
    data = df[REQUIRED_COLUMNS].copy()

    before = len(data)
    data = data.drop_duplicates().reset_index(drop=True)
    report["duplicates_removed"] = before - len(data)

    for col in CATEGORY_COLUMNS:
        data[col] = _standardise_text(data[col])
    data["gender"] = data["gender"].map(
        lambda v: GENDER_MAP.get(str(v).lower(), v) if pd.notna(v) else v)
    data["readmitted_30d"] = _standardise_text(data["readmitted_30d"])

    invalid = {}
    for col in NUMERIC_COLUMNS:
        data[col] = _to_number(data[col])
        low, high = VALID_RANGES[col]
        bad = data[col].notna() & ~data[col].between(low, high)
        invalid[col] = int(bad.sum())
        data.loc[bad, col] = np.nan
    report["impossible_values_set_missing"] = invalid

    data["admission_date"] = _parse_dates(data["admission_date"])
    before = len(data)
    data = data.dropna(subset=["admission_date"])
    report["invalid_dates_removed"] = before - len(data)

    outcome_ok = data["readmitted_30d"].isin(["Yes", "No"])
    report["unknown_outcome_removed"] = int((~outcome_ok).sum())
    data = data[outcome_ok].copy()

    filled = {}
    for col in NUMERIC_COLUMNS:
        count = int(data[col].isna().sum())
        if count:
            filled[col] = count
            data[col] = data[col].fillna(data[col].median())
    for col in ["region", "diagnosis", "gender", "smoker"]:
        count = int(data[col].isna().sum())
        if count:
            filled[col] = count
            data[col] = data[col].fillna("Unknown")
    report["missing_values_filled"] = filled

    data["readmitted"] = (data["readmitted_30d"] == "Yes").astype(int)
    data["age_group"] = pd.cut(data["age"], bins=AGE_BINS,
                               labels=AGE_LABELS).astype(object)
    data["month"] = data["admission_date"].dt.to_period("M").astype(str)
    data = data.sort_values("admission_date").reset_index(drop=True)
    report["clean_records"] = len(data)
    return data, report
