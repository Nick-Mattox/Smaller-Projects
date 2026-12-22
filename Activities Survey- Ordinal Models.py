#!/usr/bin/env python3
"""Fit ordinal probit regression models for strategy outcomes.

Run after Prepare_Data.py. By default, the script fits a separate
model for each available predictor and outcome, adjusting for the listed
covariates. Edit the configuration block to match the exact column names and
outcome category order in your dataset.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import re
import sys
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.miscmodels.ordinal_model import OrderedModel


# ---------------------------------------------------------------------------
# USER CONFIGURATION
# ---------------------------------------------------------------------------
DATA_FILE = Path("path/to/prepared_analysis_data.csv")
OUTPUT_DIR = Path("path/to/ordinal_models")

# Update these names if the columns in your CSV differ. The combined-corner
# names below are explicit placeholders based on the outcome names discussed;
# change them to the exact column names in your analysis dataset.
OUTCOMES = {
    "geometric": "Geometric_Strategy_Four_Levels",
    "featural": "Featural_Strategy_Five_Levels",
    "combined": "Combined_Corner_Six_Levels",
}

# These lists represent the activity and toy predictors. Each predictor 
# is entered in its own model rather than putting all at once.
ACTIVITY_PREDICTORS = {
    "Outside": "Outside_Freq",
    "Inside": "Inside_Freq",
}
TOY_PREDICTORS = {
    "Male": "M_Toys",
    "Female": "F_Toys",
    "Neutral": "N_Toys",
}

# Specify covariates
NUMERIC_COVARIATES = ["Age", "Parent_Ed"]
CATEGORICAL_COVARIATES = ["Child_Gender"] # Original had high-medium-low SES but reviewer prefered education

# Explicit outcome ordering. Based on distributions of original data
OUTCOME_LEVELS: dict[str, list[Any]] = {
    "Geometric_Strategy_Four_Levels": [5, 6, 7, 8],
    "Featural_Strategy_Five_Levels": [4, 5, 6, 7, 8],
    "Combined_Corner_Six_Levels": [3, 4, 5, 6, 7, 8],
}

# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA_FILE, help="Prepared CSV file")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Model output directory")
    parser.add_argument("--maxiter", type=int, default=1000, help="Maximum optimizer iterations")
    return parser.parse_args()


def safe_name(value: str) -> str:
    """Return a filesystem-safe model identifier."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")[:120]


def sorted_levels(values: pd.Series) -> list[Any]:
    """Sort observed outcome levels numerically when possible, otherwise as text."""
    observed = list(pd.unique(values.dropna()))
    try:
        return sorted(observed, key=lambda value: float(value))
    except (TypeError, ValueError):
        return sorted(observed, key=lambda value: str(value))


def make_design_matrix(
    frame: pd.DataFrame,
    numeric_predictors: list[str],
    categorical_predictors: list[str],
) -> pd.DataFrame:
    """Build numeric predictors and reference-coded categorical covariates.

    The first sorted category for each categorical covariate is the reference
    category. No intercept is added because OrderedModel estimates outcome
    thresholds separately.
    """
    pieces: list[pd.DataFrame] = []

    for column in numeric_predictors:
        values = pd.to_numeric(frame[column], errors="coerce")
        pieces.append(values.astype(float).rename(column).to_frame())

    for column in categorical_predictors:
        categories = frame[column].astype("category")
        dummies = pd.get_dummies(
            categories,
            prefix=column,
            drop_first=True,
            dtype=float,
        )
        if not dummies.empty:
            pieces.append(dummies)

    if not pieces:
        raise ValueError("No predictors were available for this model.")

    design = pd.concat(pieces, axis=1)
    design = design.loc[:, ~design.columns.duplicated()]

    # Remove predictors with no variation in this model's complete-case sample.
    constant_columns = [
        column for column in design.columns
        if design[column].nunique(dropna=False) <= 1
    ]
    if constant_columns:
        design = design.drop(columns=constant_columns)

    if design.empty:
        raise ValueError("All predictors were constant; there are no estimable predictors.")
    if design.isna().any().any():
        raise ValueError("Missing or nonnumeric values remain in the predictor matrix.")

    return design


def prepare_model_data(
    data: pd.DataFrame,
    outcome_column: str,
    predictor_column: str,
    numeric_covariates: list[str],
    categorical_covariates: list[str],
    configured_levels: list[Any] | None,
) -> tuple[pd.DataFrame, list[Any]]:
    """Select, coerce, and complete-case filter variables for one model."""
    required_columns = [
        outcome_column,
        predictor_column,
        *numeric_covariates,
        *categorical_covariates,
    ]
    model_data = data[required_columns].copy()

    # Outcomes and numeric predictors/covariates in this configuration are
    # numeric. Coercion also handles numeric values stored as CSV text.
    model_data[outcome_column] = pd.to_numeric(model_data[outcome_column], errors="coerce")
    for column in [predictor_column, *numeric_covariates]:
        model_data[column] = pd.to_numeric(model_data[column], errors="coerce")

    # Treat whitespace-only categorical values as missing before filtering.
    for column in categorical_covariates:
        model_data[column] = model_data[column].replace(r"^\s*$", np.nan, regex=True)

    model_data = model_data.dropna(subset=required_columns)
    if model_data.empty:
        raise ValueError("No complete observations for the outcome, predictor, and covariates.")

    observed_levels = sorted_levels(model_data[outcome_column])
    if configured_levels is None:
        levels = observed_levels
    else:
        unexpected = [value for value in observed_levels if value not in configured_levels]
        if unexpected:
            raise ValueError(
                f"Observed outcome values {unexpected} are not included in the configured "
                f"outcome order {configured_levels}. Update OUTCOME_LEVELS."
            )
        # Keep the requested order but remove configured levels absent from this
        # model's complete-case sample, which avoids estimating empty categories.
        observed_set = set(observed_levels)
        levels = [value for value in configured_levels if value in observed_set]

    if len(levels) < 3:
        raise ValueError(
            f"Only {len(levels)} outcome levels are represented in the complete-case sample; "
            "at least three are required by this script."
        )

    return model_data, levels


def main() -> int:
    args = parse_args()
    if not args.input.exists():
        print(f"Error: input file does not exist: {args.input}", file=sys.stderr)
        return 1
    if args.maxiter < 1:
        print("Error: --maxiter must be at least 1.", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    design_dir = args.output_dir / "model_design_matrices"
    design_dir.mkdir(parents=True, exist_ok=True)

    try:
        data = pd.read_csv(args.input, low_memory=False)
    except Exception as exc:  # noqa: BLE001
        print(f"Error reading {args.input}: {exc}", file=sys.stderr)
        return 1

    fit_rows: list[dict[str, Any]] = []
    coefficient_frames: list[pd.DataFrame] = []
    failure_rows: list[dict[str, str]] = []

    predictor_families = {
        "activity": ACTIVITY_PREDICTORS,
        "toy": TOY_PREDICTORS,
    }
    configured_covariates = NUMERIC_COVARIATES + CATEGORICAL_COVARIATES
    available_numeric_covariates = [column for column in NUMERIC_COVARIATES if column in data.columns]
    available_categorical_covariates = [column for column in CATEGORICAL_COVARIATES if column in data.columns]
    absent_covariates = [column for column in configured_covariates if column not in data.columns]

    if absent_covariates:
        print(
            "Warning: these configured covariates are absent from the input and will be omitted "
            f"from all models: {absent_covariates}"
        )
    if not available_numeric_covariates and not available_categorical_covariates:
        print("Warning: none of the configured covariates were found; models will be unadjusted.")

    for outcome_label, outcome_column in OUTCOMES.items():
        if outcome_column not in data.columns:
            print(f"Skipping outcome {outcome_label}: column not found ({outcome_column}).")
            continue

        for family_name, predictors in predictor_families.items():
            for predictor_label, predictor_column in predictors.items():
                model_id = safe_name(f"{outcome_label}_{family_name}_{predictor_label}")

                if predictor_column not in data.columns:
                    print(
                        f"Skipping {model_id}: predictor column not found ({predictor_column})."
                    )
                    continue

                try:
                    model_data, levels = prepare_model_data(
                        data=data,
                        outcome_column=outcome_column,
                        predictor_column=predictor_column,
                        numeric_covariates=available_numeric_covariates,
                        categorical_covariates=available_categorical_covariates,
                        configured_levels=OUTCOME_LEVELS.get(outcome_column),
                    )

                    y = pd.Series(
                        pd.Categorical(
                            model_data[outcome_column],
                            categories=levels,
                            ordered=True,
                        ),
                        index=model_data.index,
                        name=outcome_column,
                    )
                    design = make_design_matrix(
                        model_data,
                        numeric_predictors=[predictor_column, *available_numeric_covariates],
                        categorical_predictors=available_categorical_covariates,
                    )
                    if len(design) != len(y):
                        raise ValueError(
                            "Outcome and predictor rows did not align after design-matrix construction."
                        )

                    # OrderedModel must not include an intercept; category thresholds
                    # are estimated separately by the model.
                    model = OrderedModel(y, design, distr="probit")
                    result = model.fit(method="bfgs", maxiter=args.maxiter, disp=False)

                    conf_int = result.conf_int()
                    model_coefficients = pd.DataFrame(
                        {
                            "model_id": model_id,
                            "outcome_label": outcome_label,
                            "outcome_column": outcome_column,
                            "predictor_family": family_name,
                            "predictor_label": predictor_label,
                            "predictor_column": predictor_column,
                            "parameter": result.params.index,
                            "estimate": result.params.to_numpy(),
                            "std_error": result.bse.to_numpy(),
                            "z_value": result.tvalues.to_numpy(),
                            "p_value": result.pvalues.to_numpy(),
                            "ci_lower": conf_int.iloc[:, 0].to_numpy(),
                            "ci_upper": conf_int.iloc[:, 1].to_numpy(),
                        }
                    )
                    coefficient_frames.append(model_coefficients)

                    mle_retvals = result.mle_retvals or {}
                    converged = bool(mle_retvals.get("converged", False))
                    fit_rows.append(
                        {
                            "model_id": model_id,
                            "outcome_label": outcome_label,
                            "outcome_column": outcome_column,
                            "predictor_family": family_name,
                            "predictor_label": predictor_label,
                            "predictor_column": predictor_column,
                            "n": int(result.nobs),
                            "n_outcome_levels": len(levels),
                            "outcome_levels": ";".join(map(str, levels)),
                            "log_likelihood": float(result.llf),
                            "aic": float(result.aic),
                            "bic": float(result.bic),
                            "converged": converged,
                            "iterations": mle_retvals.get("iterations", np.nan),
                        }
                    )

                    # Save the exact predictor matrix for the diagnostics script.
                    design.to_csv(design_dir / f"{model_id}_design.csv", index=False)
                    with open(
                        args.output_dir / f"{model_id}_summary.txt",
                        "w",
                        encoding="utf-8",
                    ) as summary_file:
                        summary_file.write(str(result.summary()))

                    status = "converged" if converged else "did not converge"
                    print(
                        f"Fitted {model_id}: n={int(result.nobs)}, "
                        f"AIC={result.aic:.2f}, BIC={result.bic:.2f} ({status})"
                    )

                except Exception as exc:  # noqa: BLE001 - continue fitting other models
                    failure_rows.append({"model_id": model_id, "reason": str(exc)})
                    print(f"Model failed ({model_id}): {exc}")

    fit_summary = pd.DataFrame(fit_rows)
    if not fit_summary.empty:
        fit_summary.to_csv(args.output_dir / "model_fit_summary.csv", index=False)
    else:
        print("No models were fitted. Check the configured outcome and predictor column names.")

    coefficient_columns = [
        "model_id",
        "outcome_label",
        "outcome_column",
        "predictor_family",
        "predictor_label",
        "predictor_column",
        "parameter",
        "estimate",
        "std_error",
        "z_value",
        "p_value",
        "ci_lower",
        "ci_upper",
    ]
    if coefficient_frames:
        pd.concat(coefficient_frames, ignore_index=True).to_csv(
            args.output_dir / "model_coefficients.csv",
            index=False,
        )
    else:
        pd.DataFrame(columns=coefficient_columns).to_csv(
            args.output_dir / "model_coefficients.csv",
            index=False,
        )

    pd.DataFrame(failure_rows, columns=["model_id", "reason"]).to_csv(
        args.output_dir / "models_skipped_or_failed.csv",
        index=False,
    )

    print(f"Model outputs saved in: {args.output_dir}")
    return 0 if fit_rows else 2


if __name__ == "__main__":
    raise SystemExit(main())