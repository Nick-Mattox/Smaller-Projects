#!/usr/bin/env python3
"""Create model diagnostics and compare ordinal probit model fit.

Run after 02_fit_ordinal_probit.py. Produces model-specific VIF tables, predictor
correlations, and AIC/BIC rankings. Model-fit comparisons are most defensible
when models for the same outcome use the same observations (same N and sample).
"""

from __future__ import annotations

from pathlib import Path
import argparse
import sys
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor


# ---------------------------------------------------------------------------
# USER CONFIGURATION
# ---------------------------------------------------------------------------
DATA_FILE = Path("path/to/prepared_analysis_data.csv")
MODEL_DIR = Path("path/to/ordinal_models")
OUTPUT_DIR = Path("path/to/model_diagnostics")

# Numeric variables to include in the pairwise correlation report. Edit to match
# your actual column names. Missing names are skipped. These are expected to be
# numeric continuous variables (not strategy outcome codes).
CORRELATION_COLUMNS = [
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
    parser.add_argument("--data", type=Path, default=DATA_FILE, help="Prepared analysis CSV")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR, help="Output folder from model script")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Diagnostics output folder")
    return parser.parse_args()


def correlation_report(data: pd.DataFrame, columns: list[str], method: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for first_index, first in enumerate(columns):
        for second in columns[first_index + 1:]:
            pair = data[[first, second]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(pair) < 3:
                continue
            correlation = pair[first].corr(pair[second], method=method)
            rows.append(
                {
                    "variable_1": first,
                    "variable_2": second,
                    "method": method,
                    "n": int(len(pair)),
                    "correlation": float(correlation) if pd.notna(correlation) else np.nan,
                }
            )
    return pd.DataFrame(rows, columns=["variable_1", "variable_2", "method", "n", "correlation"])


def calculate_vif(design_file: Path, model_id: str) -> pd.DataFrame:
    design = pd.read_csv(design_file)
    if design.empty or design.shape[1] < 2:
        return pd.DataFrame(
            [{"model_id": model_id, "predictor": "", "vif": np.nan, "note": "Fewer than two predictors."}]
        )

    design = design.apply(pd.to_numeric, errors="coerce")
    design = design.dropna(axis=0, how="any")
    design = design.loc[:, design.nunique(dropna=False) > 1]
    if design.shape[1] < 2 or len(design) <= design.shape[1] + 1:
        return pd.DataFrame(
            [{"model_id": model_id, "predictor": "", "vif": np.nan, "note": "Insufficient observations or varying predictors."}]
        )

    # Add a constant for conventional centered VIF calculations. The constant is
    # used only for VIF and is not part of the OrderedModel specification.
    vif_design = sm.add_constant(design, has_constant="add")
    rows: list[dict[str, Any]] = []
    for column_index, column in enumerate(vif_design.columns):
        if column == "const":
            continue
        try:
            vif_value = float(variance_inflation_factor(vif_design.to_numpy(dtype=float), column_index))
            note = ""
        except Exception as exc:  # noqa: BLE001
            vif_value = np.nan
            note = f"VIF calculation failed: {exc}"
        rows.append({"model_id": model_id, "predictor": column, "vif": vif_value, "note": note})
    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    if not args.data.exists():
        print(f"Error: prepared dataset not found: {args.data}", file=sys.stderr)
        return 1
    fit_file = args.model_dir / "model_fit_summary.csv"
    design_dir = args.model_dir / "model_design_matrices"
    if not fit_file.exists():
        print(f"Error: model fit summary not found: {fit_file}. Run ordinal model script first.", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.data, low_memory=False)
    fit_summary = pd.read_csv(fit_file)
    if fit_summary.empty:
        print("Error: model_fit_summary.csv contains no fitted models.", file=sys.stderr)
        return 2

    # Model comparison table, ranked within outcome by AIC.
    fit_summary = fit_summary.sort_values(["outcome_label", "aic"], ascending=[True, True])
    fit_summary["aic_rank_within_outcome"] = fit_summary.groupby("outcome_label")["aic"].rank(
        method="min", ascending=True
    ).astype(int)
    sample_sizes = fit_summary.groupby("outcome_label")["n"].nunique()
    fit_summary["same_n_within_outcome"] = fit_summary["outcome_label"].map(sample_sizes).eq(1)
    fit_summary.to_csv(args.output_dir / "model_fit_comparison.csv", index=False)

    # Model-specific VIFs from the exact design matrices saved by script 02.
    vif_frames: list[pd.DataFrame] = []
    if design_dir.exists():
        for _, model_row in fit_summary.iterrows():
            model_id = str(model_row["model_id"])
            design_file = design_dir / f"{model_id}_design.csv"
            if design_file.exists():
                vif_frames.append(calculate_vif(design_file, model_id))
    if vif_frames:
        vif_results = pd.concat(vif_frames, ignore_index=True)
    else:
        vif_results = pd.DataFrame(columns=["model_id", "predictor", "vif", "note"])
    vif_results.to_csv(args.output_dir / "model_vif.csv", index=False)

    # Pairwise Pearson and Spearman correlations among selected numeric variables.
    selected_columns = [column for column in CORRELATION_COLUMNS if column in data.columns]
    missing_columns = [column for column in CORRELATION_COLUMNS if column not in data.columns]
    if missing_columns:
        print(f"Note: correlation columns not found and skipped: {missing_columns}")
    if len(selected_columns) >= 2:
        pearson = correlation_report(data, selected_columns, "pearson")
        spearman = correlation_report(data, selected_columns, "spearman")
        pd.concat([pearson, spearman], ignore_index=True).to_csv(
            args.output_dir / "predictor_correlations.csv", index=False
        )
        numeric_for_corr = data[selected_columns].apply(pd.to_numeric, errors="coerce")
        numeric_for_corr.corr(method="pearson").to_csv(args.output_dir / "predictor_correlation_matrix_pearson.csv")
        numeric_for_corr.corr(method="spearman").to_csv(args.output_dir / "predictor_correlation_matrix_spearman.csv")
    else:
        pd.DataFrame(columns=["variable_1", "variable_2", "method", "n", "correlation"]).to_csv(
            args.output_dir / "predictor_correlations.csv", index=False
        )
        print("Note: fewer than two configured correlation columns were found; correlation output is empty.")

    # Plain-text review notes make the limitations of fit comparisons explicit.
    report_lines = [
        "Files created:",
        "- model_fit_comparison.csv",
        "- model_vif.csv",
        "- predictor_correlations.csv",
        "- predictor_correlation_matrix_pearson.csv",
        "- predictor_correlation_matrix_spearman.csv",
    ]
    (args.output_dir / "diagnostics_readme.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(f"Diagnostics saved in: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
