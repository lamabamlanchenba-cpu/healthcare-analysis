"""Statistics and summary tables for the cleaned admissions data."""

import numpy as np
import pandas as pd

NUMERIC_SUMMARY_COLUMNS = ["age", "bmi", "systolic_bp", "length_of_stay",
                           "treatment_cost"]


def summary_statistics(df, columns=None):
    """Compute mean, median, standard deviation, minimum and maximum.

    Parameters:
        df (pandas.DataFrame): Cleaned data.
        columns (list of str, optional): Numeric columns to summarise.

    Returns:
        pandas.DataFrame: One row per column, with the statistics as columns.
    """
    columns = columns or NUMERIC_SUMMARY_COLUMNS
    stats = df[columns].agg(["mean", "median", "std", "min", "max"]).T
    return stats.round(2)


def frequency_distribution(df, column):
    """Count how often each category occurs, with percentages.

    Parameters:
        df (pandas.DataFrame): Cleaned data.
        column (str): Name of a categorical column.

    Returns:
        pandas.DataFrame: Columns ``count`` and ``percent`` (sums to 100),
        sorted from most to least frequent.

    Raises:
        KeyError: If ``column`` is not in the data.
    """
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found in the data.")
    counts = df[column].value_counts()
    percent = (counts / counts.sum() * 100).round(2)
    return pd.DataFrame({"count": counts, "percent": percent})


def readmission_rate_by(df, column="diagnosis"):
    """Compute the 30-day readmission rate (%) for each group.

    Parameters:
        df (pandas.DataFrame): Cleaned data with a 0/1 ``readmitted`` column.
        column (str): Grouping column.

    Returns:
        pandas.Series: Readmission rate in percent, highest first.
    """
    rate = df.groupby(column)["readmitted"].mean() * 100
    return rate.round(2).sort_values(ascending=False)


def average_stay_by_diagnosis(df):
    """Compute the mean length of stay (days) for each diagnosis.

    Parameters:
        df (pandas.DataFrame): Cleaned data.

    Returns:
        pandas.Series: Mean stay in days, longest first.
    """
    return (df.groupby("diagnosis")["length_of_stay"].mean()
            .round(2).sort_values(ascending=False))


def monthly_admissions(df):
    """Count admissions per calendar month.

    Parameters:
        df (pandas.DataFrame): Cleaned data with a ``month`` column.

    Returns:
        pandas.Series: Admissions per month in date order.
    """
    return df.groupby("month").size().sort_index()


def age_group_diagnosis_matrix(df):
    """Cross-tabulate age group against diagnosis.

    Parameters:
        df (pandas.DataFrame): Cleaned data with an ``age_group`` column.

    Returns:
        pandas.DataFrame: Admission counts, age groups as rows.
    """
    table = pd.crosstab(df["age_group"], df["diagnosis"])
    order = [g for g in ["0-17", "18-35", "36-50", "51-65", "65+"]
             if g in table.index]
    return table.loc[order]


def correlation(df, col_x, col_y):
    """Compute the Pearson correlation coefficient between two columns.

    Parameters:
        df (pandas.DataFrame): Cleaned data.
        col_x (str): First numeric column.
        col_y (str): Second numeric column.

    Returns:
        float: Correlation between -1 and 1, rounded to 3 places.
    """
    return round(float(np.corrcoef(df[col_x], df[col_y])[0, 1]), 3)


def key_findings(df):
    """Collect the headline results used in the report.

    Parameters:
        df (pandas.DataFrame): Cleaned data.

    Returns:
        dict: Most common diagnosis, highest readmission diagnosis, longest
        stay, peak month and two correlations.
    """
    known = df[df["diagnosis"] != "Unknown"]
    freq = frequency_distribution(known, "diagnosis")
    readmit = readmission_rate_by(known)
    stay = average_stay_by_diagnosis(known)
    monthly = monthly_admissions(df)
    return {
        "most_common_diagnosis": (freq.index[0], int(freq["count"].iloc[0])),
        "highest_readmission": (readmit.index[0], float(readmit.iloc[0])),
        "longest_stay": (stay.index[0], float(stay.iloc[0])),
        "peak_month": (monthly.idxmax(), int(monthly.max())),
        "overall_readmission_rate": round(df["readmitted"].mean() * 100, 2),
        "corr_stay_cost": correlation(df, "length_of_stay",
                                      "treatment_cost"),
        "corr_age_bp": correlation(df, "age", "systolic_bp"),
        "corr_bmi_bp": correlation(df, "bmi", "systolic_bp"),
    }
