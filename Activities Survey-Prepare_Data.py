#!/usr/bin/env python3
"""Prepare a research dataset and create basic data-quality summaries.

Run this first. This script preserves the input rows, while optionally standardizing selected variables into new *_z columns.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import argparse
import sys

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# USER CONFIGURATION
# ---------------------------------------------------------------------------
INPUT_FILE = Path("path/to/analysis_data.csv")
OUTPUT_DIR = Path("path/to/python_analysis_output")

# Set up participant identifier column.
ID_COLUMN: str | None = "Subject"


# Add columns to standardize (z-score). New columns named <column>_z are added; the original columns are retained.
STANDARDIZE_COLUMNS: list[str] = [
    "Age",
    "Parent_Ed",
    "Outside_Freq",
    "Inside_Freq",
    "M_Toys",
    "F_Toys",
    "N_Toys",
]

# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT_FILE, help="Input CSV file")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory")
    return parser.parse_args()


def require_columns(data: pd.DataFrame, columns: list[str], label: str) -> list[str]:
    present = [column for column in columns if column in data.columns]
    missing = [column for column in columns if column not in data.columns]
    if missing:
        print(f"Warning: {label} not found and skipped: {', '.join(missing)}")
    return present


def main() -> int:
    args = parse_args()
    if not args.input.exists():
        print(f"Error: input file does not exist: {args.input}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)

    try:
        data = pd.read_csv(args.input, low_memory=False)
    except Exception as exc:  # noqa: BLE001 - report the file-reading error clearly
        print(f"Error reading {args.input}: {exc}", file=sys.stderr)
        return 1

    if data.empty:
        print("Error: the input CSV contains no rows.", file=sys.stderr)
        return 1

    original_rows = len(data)
    data.columns = data.columns.astype(str).str.strip()
    if data.columns.duplicated().any():
        duplicates = data.columns[data.columns.duplicated()].tolist()
        print(f"Error: duplicate column names after trimming whitespace: {duplicates}", file=sys.stderr)
        return 1

    # Trim leading/trailing spaces from text cells without changing numeric values (Occassional REDCap issue in early participants).
    text_columns = data.select_dtypes(include=["object", "string"]).columns
    for column in text_columns:
        data[column] = data[column].map(lambda value: value.strip() if isinstance(value, str) else value)

    # Standardize into additional columns, preserving each original variable.
    standardize_columns = require_columns(data, STANDARDIZE_COLUMNS, "Standardization columns")
    for column in standardize_columns:
        numeric = pd.to_numeric(data[column], errors="coerce")
        mean = numeric.mean()
        standard_deviation = numeric.std(ddof=0)
        if pd.isna(standard_deviation) or np.isclose(standard_deviation, 0):
            print(f"Warning: {column!r} has zero/undefined variance; no z-score column was created.")
            continue
        data[f"{column}_z"] = (numeric - mean) / standard_deviation

    # Duplicate checks are reported; observations are not automatically removed.
    duplicate_rows = data.loc[data.duplicated(keep=False)].copy()
    duplicate_rows.to_csv(args.output_dir / "duplicate_rows_review.csv", index=False)

    duplicate_ids = pd.DataFrame()
    if ID_COLUMN and ID_COLUMN in data.columns:
        duplicate_ids = data.loc[data[ID_COLUMN].notna() & data[ID_COLUMN].duplicated(keep=False)].copy()
        duplicate_ids.to_csv(args.output_dir / "duplicate_subject_ids_review.csv", index=False)
    elif ID_COLUMN:
        print(f"Warning: ID column {ID_COLUMN!r} not found; participant-level duplicate check skipped.")

    # Descriptive summaries for numeric variables.
    numeric_data = data.select_dtypes(include=[np.number])
    if not numeric_data.empty:
        numeric_summary = numeric_data.describe().T
        numeric_summary.index.name = "variable"
        numeric_summary.to_csv(args.output_dir / "numeric_descriptives.csv")

    # Frequency tables for text/category variables, excluding the ID field.
    categorical_columns = data.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
    if ID_COLUMN in categorical_columns:
        categorical_columns.remove(ID_COLUMN)
    frequency_rows: list[dict[str, Any]] = []
    for column in categorical_columns:
        counts = data[column].value_counts(dropna=False)
        for level, count in counts.items():
            frequency_rows.append(
                {
                    "variable": column,
                    "level": "[blank]" if pd.isna(level) else str(level),
                    "count": int(count),
                    "percent": float(count / len(data) * 100),
                }
            )
    pd.DataFrame(frequency_rows, columns=["variable", "level", "count", "percent"]).to_csv(
        args.output_dir / "categorical_frequencies.csv", index=False
    )

    pd.DataFrame(conversion_log, columns=[
        "column", "values_converted_to_numeric", "non_numeric_values_coerced"
    ]).to_csv(args.output_dir / "numeric_conversion_log.csv", index=False)

    quality_summary = pd.DataFrame(
        [
            {"check": "rows_in_input", "value": original_rows},
            {"check": "rows_in_output", "value": len(data)},
            {"check": "columns_in_output", "value": len(data.columns)},
            {"check": "exact_duplicate_rows_included_in_review_file", "value": int(data.duplicated(keep=False).sum())},
            {"check": "rows_with_duplicate_nonblank_ID", "value": int(len(duplicate_ids))},
        ]
    )
    quality_summary.to_csv(args.output_dir / "data_quality_summary.csv", index=False)

    output_file = args.output_dir / "prepared_analysis_data.csv"
    data.to_csv(output_file, index=False)

    print(f"Prepared dataset saved to: {output_file}")
    print(f"Quality summaries saved in: {args.output_dir}")
    print("No observations were automatically removed and no missing values were imputed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
