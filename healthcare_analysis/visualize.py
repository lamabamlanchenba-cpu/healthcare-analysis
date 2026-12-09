"""Matplotlib charts for the healthcare analysis (saved as PNG files)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from healthcare_analysis import analysis  # noqa: E402

DPI = 150


def _save(fig, path):
    """Save and close a figure.

    Parameters:
        fig (matplotlib.figure.Figure): Figure to save.
        path (pathlib.Path): Destination PNG file.

    Returns:
        pathlib.Path: The saved file.
    """
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_diagnosis_counts(df, out_dir):
    """Bar chart of admissions per diagnosis."""
    freq = analysis.frequency_distribution(df, "diagnosis")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(freq.index, freq["count"], color="#2f6ea8")
    ax.set_title("Admissions by Diagnosis")
    ax.set_xlabel("Diagnosis")
    ax.set_ylabel("Admissions")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    return _save(fig, Path(out_dir) / "diagnosis_counts.png")


def plot_monthly_trend(df, out_dir):
    """Line chart of admissions per month, with a dengue overlay."""
    monthly = analysis.monthly_admissions(df)
    dengue = (df[df["diagnosis"] == "Dengue"].groupby("month").size()
              .reindex(monthly.index, fill_value=0))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(monthly.index, monthly.values, marker="o", color="#b5392e",
            label="All admissions")
    ax.plot(dengue.index, dengue.values, marker="s", color="#e08a1e",
            label="Dengue")
    ax.set_title("Monthly Admissions Trend")
    ax.set_xlabel("Month")
    ax.set_ylabel("Admissions")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=90, fontsize=8)
    return _save(fig, Path(out_dir) / "monthly_trend.png")


def plot_age_histogram(df, out_dir):
    """Histogram of patient ages with the mean marked."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(df["age"], bins=range(0, 100, 5), color="#2e8b57",
            edgecolor="white")
    ax.axvline(df["age"].mean(), color="black", linestyle="--",
               label=f"Mean = {df['age'].mean():.1f}")
    ax.set_title("Patient Age Distribution")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Patients")
    ax.legend()
    return _save(fig, Path(out_dir) / "age_distribution.png")


def plot_readmission_rate(df, out_dir):
    """Horizontal bar chart of 30-day readmission rate by diagnosis."""
    known = df[df["diagnosis"] != "Unknown"]
    rate = analysis.readmission_rate_by(known).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(rate.index, rate.values, color="#8e44ad")
    ax.axvline(known["readmitted"].mean() * 100, color="black",
               linestyle="--", label="Overall rate")
    ax.set_title("30-Day Readmission Rate by Diagnosis")
    ax.set_xlabel("Readmission rate (%)")
    ax.legend()
    return _save(fig, Path(out_dir) / "readmission_rate.png")


def plot_stay_boxplot(df, out_dir):
    """Box plot of length of stay for each diagnosis."""
    known = df[df["diagnosis"] != "Unknown"]
    order = analysis.average_stay_by_diagnosis(known).index
    data = [known.loc[known["diagnosis"] == d, "length_of_stay"]
            for d in order]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.boxplot(data, tick_labels=list(order))
    ax.set_title("Length of Stay by Diagnosis")
    ax.set_xlabel("Diagnosis")
    ax.set_ylabel("Length of stay (days)")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    return _save(fig, Path(out_dir) / "stay_boxplot.png")


def plot_bmi_bp_scatter(df, out_dir):
    """Scatter plot of BMI against systolic blood pressure with a fit line."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(df["bmi"], df["systolic_bp"], s=10, alpha=0.4,
               color="#34495e")
    slope, intercept = np.polyfit(df["bmi"], df["systolic_bp"], 1)
    xs = np.linspace(df["bmi"].min(), df["bmi"].max(), 50)
    r = analysis.correlation(df, "bmi", "systolic_bp")
    ax.plot(xs, slope * xs + intercept, color="red",
            label=f"Trend line (r = {r})")
    ax.set_title("BMI vs Systolic Blood Pressure")
    ax.set_xlabel("BMI")
    ax.set_ylabel("Systolic BP (mmHg)")
    ax.legend()
    return _save(fig, Path(out_dir) / "bmi_vs_bp.png")


def plot_age_diagnosis_heatmap(df, out_dir):
    """Heatmap of admissions by age group and diagnosis."""
    known = df[df["diagnosis"] != "Unknown"]
    table = analysis.age_group_diagnosis_matrix(known)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    image = ax.imshow(table.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(table.columns)))
    ax.set_xticklabels(table.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(table.index)))
    ax.set_yticklabels(table.index)
    ax.set_title("Admissions: Age Group vs Diagnosis")
    fig.colorbar(image, ax=ax, label="Admissions")
    return _save(fig, Path(out_dir) / "age_diagnosis_heatmap.png")


def generate_all_charts(df, out_dir):
    """Create every chart and save it in ``out_dir``.

    Parameters:
        df (pandas.DataFrame): Cleaned data.
        out_dir (str or pathlib.Path): Output folder (created if needed).

    Returns:
        list of pathlib.Path: The saved PNG files.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plotters = [plot_diagnosis_counts, plot_monthly_trend,
                plot_age_histogram, plot_readmission_rate,
                plot_stay_boxplot, plot_bmi_bp_scatter,
                plot_age_diagnosis_heatmap]
    return [plot(df, out_dir) for plot in plotters]
