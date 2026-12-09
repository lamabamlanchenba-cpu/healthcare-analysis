"""Command-line entry point for the healthcare data analysis tool."""

import argparse
import logging
import sys
from pathlib import Path

from healthcare_analysis.pipeline import run_pipeline

DEFAULT_INPUT = "data/health_data.csv"


def parse_args(argv=None):
    """Read command-line options.

    Parameters:
        argv (list of str, optional): Arguments; defaults to sys.argv.

    Returns:
        argparse.Namespace: Parsed options.
    """
    parser = argparse.ArgumentParser(
        description="Clean, analyse and visualise hospital admissions data.")
    parser.add_argument("--input", default=DEFAULT_INPUT,
                        help="CSV or JSON dataset (default: %(default)s)")
    parser.add_argument("--output", default="outputs",
                        help="output folder (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=42,
                        help="seed used with --generate (default: 42)")
    parser.add_argument("--generate", action="store_true",
                        help="create a fresh simulated dataset first")
    return parser.parse_args(argv)


def main(argv=None):
    """Run the pipeline and print the summary report.

    Parameters:
        argv (list of str, optional): Command-line arguments.

    Returns:
        int: Exit code (0 on success, 1 on error).
    """
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s: %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    input_path = Path(args.input)
    # Only the default dataset is auto-created; a missing custom file is an
    # error the user should see.
    generate = args.generate or (
        args.input == DEFAULT_INPUT and not input_path.exists())
    try:
        result = run_pipeline(input_path, args.output, args.seed, generate)
    except (FileNotFoundError, ValueError) as error:
        logging.error("%s", error)
        return 1
    print(result["report_text"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
