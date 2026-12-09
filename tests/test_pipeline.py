"""End-to-end and reproducibility tests."""

from healthcare_analysis.data_generator import generate_health_data
from healthcare_analysis.pipeline import run_pipeline
from main import main


def test_generator_is_reproducible():
    first = generate_health_data(n_records=100, seed=7)
    second = generate_health_data(n_records=100, seed=7)
    assert first.equals(second)


def test_generator_meets_dataset_requirements():
    df = generate_health_data(n_records=250, seed=1)
    assert len(df) >= 200
    assert df.shape[1] >= 5


def test_pipeline_creates_all_outputs(tmp_path):
    result = run_pipeline(tmp_path / "in.csv", tmp_path / "out", seed=3,
                          generate=True)
    assert result["processed"].exists()
    assert result["report"].stat().st_size > 0
    assert len(result["charts"]) >= 3
    assert all(chart.stat().st_size > 0 for chart in result["charts"])
    report = result["cleaning_report"]
    assert report["clean_records"] < report["raw_records"]


def test_cli_reports_error_for_missing_file(tmp_path):
    code = main(["--input", str(tmp_path / "missing.json"),
                 "--output", str(tmp_path / "o")])
    assert code == 1
