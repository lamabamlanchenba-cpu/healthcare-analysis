# Healthcare and Public Health Data Analysis

A Python command-line application that loads a hospital-admissions dataset,
cleans it, computes statistics, draws charts with Matplotlib and writes a
summary report. Built for the practical assignment *Design and Development of a
Reproducible Data Science Application* (Software Development for Data Science).

## Objectives
* Apply software-engineering practice (modular code, tests, version control,
  documentation) to a small data-science task.
* Make every result reproducible from this repository alone.

## Features
* Reads **CSV or JSON** with clear errors for missing, unsupported or empty files.
* **Preprocessing:** duplicates, missing values, mixed date formats, text such
  as `52 yrs`, inconsistent capitalisation, impossible values (e.g. age 250).
* **Analysis:** mean, median, standard deviation, minimum, maximum, frequency
  distributions, readmission rate and stay by diagnosis, monthly trend,
  correlations.
* **Seven Matplotlib charts**, a cleaned CSV and a text report in `outputs/`.
* **22 pytest tests**, a Jupyter notebook and a seeded simulated dataset.

## Project structure
```
healthcare-analysis/
|-- main.py                    command-line entry point
|-- healthcare_analysis/
|   |-- data_generator.py      seeded simulated dataset (with injected defects)
|   |-- loader.py              read CSV/JSON
|   |-- preprocess.py          validate and clean
|   |-- analysis.py            statistics and tables
|   |-- visualize.py           Matplotlib charts
|   `-- pipeline.py            runs every step, builds the report
|-- tests/                     pytest unit and end-to-end tests
|-- notebooks/analysis.ipynb   step-by-step analysis and interpretation
|-- data/health_data.csv       simulated dataset (1,225 raw rows, 12 columns)
|-- outputs/                   sample results
|-- docs/                      design document and data-ethics notes
|-- requirements.txt
`-- pytest.ini
```

## Installation (virtual environment)
Requires Python 3.10 or newer.
```bash
git clone <your-repository-url>
cd healthcare-analysis
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Running the application
```bash
python main.py                                  # default dataset, outputs/ folder
python main.py --input my_data.json --output results
python main.py --generate --seed 7              # create a new simulated dataset
```
The input needs these columns: `patient_id, admission_date, age, gender, region,
diagnosis, bmi, systolic_bp, smoker, length_of_stay, treatment_cost,
readmitted_30d`.

## Reproducing the results
The dataset is generated with a fixed seed (42), so the statistics and charts
are identical on every run:
```bash
python healthcare_analysis/data_generator.py    # recreates data/health_data.csv
python main.py
pytest -v                                       # 22 tests
jupyter notebook notebooks/analysis.ipynb
```

## Dataset and data ethics
The data is **synthetic**: no real patient is represented, so there is no privacy
risk and no licence restriction. Relationships (for example dengue in the
monsoon months) were built in on purpose, so findings demonstrate the method and
must not be quoted as real health statistics. If real data is used it must be
anonymised, used under its licence, cited, and interpreted carefully; see
`docs/data_ethics.md`.

## Author
Lanchenba, Roll No. 19. Course: Software Development for Data Science.
