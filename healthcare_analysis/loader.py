"""Load a dataset from a CSV or JSON file with clear error messages."""

import json
from pathlib import Path

import pandas as pd

SUPPORTED_FORMATS = (".csv", ".json")


def load_data(path):
    """Read a CSV or JSON file into a DataFrame (all values kept as text).

    Reading everything as text means type problems are handled in one place,
    the preprocessing step, rather than being guessed by the reader.

    Parameters:
        path (str or pathlib.Path): Location of the input file.

    Returns:
        pandas.DataFrame: The raw records.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file type is unsupported, unreadable or empty.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported file type '{suffix}'. "
                         f"Use one of {SUPPORTED_FORMATS}.")
    try:
        if suffix == ".csv":
            df = pd.read_csv(path, dtype=str)
        else:
            with open(path, encoding="utf-8") as handle:
                df = pd.DataFrame(json.load(handle)).astype("object")
    except (pd.errors.EmptyDataError, json.JSONDecodeError) as exc:
        raise ValueError(f"File is empty or unreadable: {path} ({exc})")
    if df.empty:
        raise ValueError(f"The dataset in {path} contains no records.")
    return df
