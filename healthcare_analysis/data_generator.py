"""Generate a simulated hospital-admissions dataset.

The data is entirely synthetic (no real patients).  A fixed random seed makes
every run identical.  Realistic relationships are built in (for example older
patients have higher blood pressure, heart disease patients stay longer, and
dengue peaks in the monsoon months) so that the analysis has something
meaningful to find.  Data-quality problems are injected on purpose so the
preprocessing step can be demonstrated.
"""

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = [
    "patient_id", "admission_date", "age", "gender", "region", "diagnosis",
    "bmi", "systolic_bp", "smoker", "length_of_stay", "treatment_cost",
    "readmitted_30d",
]

# name: (share, mean age, age sd, mean stay, readmit prob, base cost, per day)
DIAGNOSES = {
    "Hypertension": (0.18, 58, 12, 4.0, 0.14, 6000, 3500),
    "Type 2 Diabetes": (0.16, 55, 13, 5.0, 0.18, 7000, 3800),
    "Respiratory Infection": (0.15, 38, 22, 4.0, 0.12, 5000, 3600),
    "Heart Disease": (0.10, 63, 11, 7.0, 0.22, 25000, 9000),
    "Dengue": (0.09, 28, 14, 4.0, 0.05, 6000, 4000),
    "Fracture / Injury": (0.10, 34, 17, 5.0, 0.07, 18000, 6500),
    "Gastroenteritis": (0.12, 27, 20, 3.0, 0.06, 3500, 2800),
    "Kidney Disease": (0.10, 56, 13, 8.0, 0.25, 22000, 8000),
}


def _month_weights(month):
    """Return diagnosis sampling weights adjusted for the calendar month.

    Parameters:
        month (int): Calendar month, 1 to 12.

    Returns:
        numpy.ndarray: Probabilities (summing to 1) in DIAGNOSES order.
    """
    weights = np.array([v[0] for v in DIAGNOSES.values()], dtype=float)
    names = list(DIAGNOSES)
    if month in (12, 1, 2):  # winter respiratory season
        weights[names.index("Respiratory Infection")] *= 1.8
    if month in (7, 8, 9, 10):  # monsoon dengue season
        weights[names.index("Dengue")] *= 3.5
    return weights / weights.sum()


def _clean_records(n_records, rng):
    """Create ``n_records`` defect-free simulated admissions.

    Parameters:
        n_records (int): Number of rows to generate.
        rng (numpy.random.Generator): Seeded random generator.

    Returns:
        pandas.DataFrame: Clean data with the columns in COLUMNS.
    """
    start = pd.Timestamp("2023-01-01")
    days = rng.integers(0, 731, size=n_records)  # 2023-01-01 .. 2024-12-31
    dates = start + pd.to_timedelta(days, unit="D")
    names = list(DIAGNOSES)
    rows = []
    for i in range(n_records):
        diag = rng.choice(names, p=_month_weights(dates[i].month))
        _, mean_age, sd_age, mean_los, p_readm, base, per_day = DIAGNOSES[diag]
        age = int(np.clip(rng.normal(mean_age, sd_age), 1, 95))
        gender = rng.choice(["Male", "Female", "Other"], p=[0.48, 0.50, 0.02])
        region = rng.choice(["Urban", "Semi-Urban", "Rural"],
                            p=[0.55, 0.25, 0.20])
        p_smoke = 0.22 if gender == "Male" else 0.05
        smoker = "Yes" if (age >= 18 and rng.random() < p_smoke) else "No"
        bmi_shift = 2.0 if diag in ("Hypertension", "Type 2 Diabetes") else 0
        bmi = float(np.clip(rng.normal(24 + 0.03 * (age - 40) + bmi_shift, 4),
                            14, 50))
        bp_shift = {"Hypertension": 22, "Heart Disease": 15}.get(diag, 0)
        bp = float(np.clip(
            105 + 0.5 * (age - 30) + 0.8 * (bmi - 24) + bp_shift
            + rng.normal(0, 8), 80, 230))
        lam = max(mean_los * (1 + 0.01 * (age - 50)) - 1, 0.5)
        los = int(1 + rng.poisson(lam))
        cost = (base + per_day * los) * rng.lognormal(0, 0.15)
        p_re = np.clip(p_readm + 0.001 * (age - 50) + 0.01 * (los > 7), 0, 1)
        readmitted = "Yes" if rng.random() < p_re else "No"
        rows.append([f"P{i + 1:05d}", dates[i].strftime("%Y-%m-%d"), age,
                     gender, region, diag, round(bmi, 1), round(bp),
                     smoker, los, round(cost, 2), readmitted])
    return pd.DataFrame(rows, columns=COLUMNS)


def _inject_defects(df, rng):
    """Inject realistic data-quality problems into a clean dataset.

    Parameters:
        df (pandas.DataFrame): Clean records.
        rng (numpy.random.Generator): Seeded random generator.

    Returns:
        pandas.DataFrame: A copy of ``df`` (as text) with defects added.
    """
    df = df.astype(object).copy()
    n = len(df)

    def pick(count):
        return rng.choice(n, size=min(count, n), replace=False)

    for col, frac in [("age", 0.04), ("bmi", 0.03), ("systolic_bp", 0.03),
                      ("region", 0.02), ("diagnosis", 0.02)]:
        df.loc[pick(int(n * frac)), col] = np.nan
    df.loc[pick(int(n * 0.03)), "smoker"] = "unknown"
    df.loc[pick(10), "treatment_cost"] = "N/A"

    # Numbers typed as text and impossible values.
    for idx in pick(10):
        if pd.notna(df.loc[idx, "age"]):
            df.loc[idx, "age"] = f"{df.loc[idx, 'age']} yrs"
    for idx, bad in zip(pick(8), [250, -3, 250, 199, -1, 300, 150, 180]):
        df.loc[idx, "age"] = bad
    for idx in pick(6):
        df.loc[idx, "bmi"] = 0
    for idx in pick(5):
        df.loc[idx, "length_of_stay"] = -2

    # Inconsistent capitalisation, spacing and gender codes.
    for idx in pick(60):
        if pd.notna(df.loc[idx, "diagnosis"]):
            df.loc[idx, "diagnosis"] = df.loc[idx, "diagnosis"].upper()
    for idx in pick(50):
        if pd.notna(df.loc[idx, "region"]):
            df.loc[idx, "region"] = f"  {df.loc[idx, 'region'].lower()} "
    gender_map = {"Male": ["M", "male", "MALE"], "Female": ["F", "female"]}
    for idx in pick(120):
        old = df.loc[idx, "gender"]
        if old in gender_map:
            df.loc[idx, "gender"] = rng.choice(gender_map[old])

    # Mixed date formats and invalid dates.
    for idx in pick(100):
        stamp = pd.Timestamp(df.loc[idx, "admission_date"])
        df.loc[idx, "admission_date"] = stamp.strftime("%d/%m/%Y")
    for idx, bad in zip(pick(15), ["unknown", "31/02/2023", "not recorded",
                                   "2023-13-45", "??"] * 3):
        df.loc[idx, "admission_date"] = bad

    # Exact duplicate rows, then shuffle so duplicates are not adjacent.
    dupes = df.iloc[pick(25)]
    df = pd.concat([df, dupes], ignore_index=True)
    order = rng.permutation(len(df))
    return df.iloc[order].reset_index(drop=True)


def generate_health_data(n_records=1200, seed=42):
    """Generate a raw (dirty) simulated hospital-admissions dataset.

    Parameters:
        n_records (int): Number of distinct admissions before duplicates are
            added.
        seed (int): Random seed; the same seed always gives the same data.

    Returns:
        pandas.DataFrame: Raw data including injected quality problems.
    """
    rng = np.random.default_rng(seed)
    return _inject_defects(_clean_records(n_records, rng), rng)


def save_dataset(df, path):
    """Write a dataset to CSV, creating parent folders if needed.

    Parameters:
        df (pandas.DataFrame): Data to save.
        path (str or pathlib.Path): Destination CSV file.

    Returns:
        pathlib.Path: The path that was written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    out = save_dataset(generate_health_data(), "data/health_data.csv")
    print(f"Saved simulated dataset to {out}")
