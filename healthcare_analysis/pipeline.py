"""Run the full workflow: load, clean, analyse, visualise and report."""

import logging
from pathlib import Path

from healthcare_analysis import analysis, visualize
from healthcare_analysis.data_generator import (generate_health_data,
                                                save_dataset)
from healthcare_analysis.loader import load_data
from healthcare_analysis.preprocess import clean_data

LOGGER = logging.getLogger(__name__)


def build_report(df, report):
    """Create the plain-text summary report.

    Parameters:
        df (pandas.DataFrame): Cleaned data.
        report (dict): Cleaning report from ``clean_data``.

    Returns:
        str: The report text.
    """
    findings = analysis.key_findings(df)
    known = df[df["diagnosis"] != "Unknown"]
    lines = [
        "HEALTHCARE AND PUBLIC HEALTH DATA ANALYSIS - SUMMARY REPORT",
        "=" * 60,
        f"Records before cleaning : {report['raw_records']}",
        f"Records after cleaning  : {report['clean_records']}",
        f"Duplicates removed      : {report['duplicates_removed']}",
        f"Invalid dates removed   : {report['invalid_dates_removed']}",
        f"Impossible values reset : {report['impossible_values_set_missing']}",
        f"Missing values filled   : {report['missing_values_filled']}",
        "",
        "Summary statistics:",
        analysis.summary_statistics(df).to_string(),
        "",
        "Diagnosis distribution:",
        analysis.frequency_distribution(df, "diagnosis").to_string(),
        "",
        "Gender distribution:",
        analysis.frequency_distribution(df, "gender").to_string(),
        "",
        "Region distribution:",
        analysis.frequency_distribution(df, "region").to_string(),
        "",
        "30-day readmission rate by diagnosis (%):",
        analysis.readmission_rate_by(known).to_string(),
        "",
        "Average length of stay by diagnosis (days):",
        analysis.average_stay_by_diagnosis(known).to_string(),
        "",
        "Key findings:",
        "  Most common diagnosis    : {} ({} admissions)".format(
            *findings["most_common_diagnosis"]),
        "  Highest readmission rate : {} ({}%)".format(
            *findings["highest_readmission"]),
        "  Longest average stay     : {} ({} days)".format(
            *findings["longest_stay"]),
        "  Peak month               : {} ({} admissions)".format(
            *findings["peak_month"]),
        "  Overall readmission rate : {}%".format(
            findings["overall_readmission_rate"]),
        "  Correlation stay vs cost : {}".format(findings["corr_stay_cost"]),
        "  Correlation age vs BP    : {}".format(findings["corr_age_bp"]),
        "  Correlation BMI vs BP    : {}".format(findings["corr_bmi_bp"]),
    ]
    return "\n".join(lines) + "\n"


def run_pipeline(input_path, output_dir, seed=42, generate=False):
    """Run every step and save the outputs.

    Parameters:
        input_path (str or pathlib.Path): CSV or JSON dataset.
        output_dir (str or pathlib.Path): Folder for all outputs.
        seed (int): Seed used when ``generate`` is True.
        generate (bool): Create a fresh simulated dataset at ``input_path``
            before loading it.

    Returns:
        dict: Paths and the cleaning report, useful for tests and notebooks.
    """
    input_path, output_dir = Path(input_path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if generate:
        save_dataset(generate_health_data(seed=seed), input_path)
        LOGGER.info("Generated dataset : %s", input_path)

    raw = load_data(input_path)
    clean, cleaning_report = clean_data(raw)

    processed = output_dir / "processed_data.csv"
    clean.to_csv(processed, index=False)
    charts = visualize.generate_all_charts(clean, output_dir)
    report_path = output_dir / "summary_report.txt"
    report_text = build_report(clean, cleaning_report)
    report_path.write_text(report_text, encoding="utf-8")

    LOGGER.info("Processed data    : %s", processed)
    LOGGER.info("Report            : %s", report_path)
    for chart in charts:
        LOGGER.info("Chart             : %s", chart)
    return {"processed": processed, "report": report_path, "charts": charts,
            "cleaning_report": cleaning_report, "report_text": report_text,
            "data": clean}
