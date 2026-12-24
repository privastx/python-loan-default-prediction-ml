"""Data validation module for credit risk dataset."""

import pandas as pd
import numpy as np


EXPECTED_COLUMNS = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_status",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
]

VALID_TARGET_CLASSES = [0, 1]

VALID_HOME_OWNERSHIP = ["RENT", "OWN", "MORTGAGE", "OTHER", "UNKNOWN"]
VALID_LOAN_INTENT = [
    "DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT",
    "MEDICAL", "PERSONAL", "VENTURE", "UNKNOWN",
]
VALID_LOAN_GRADE = ["A", "B", "C", "D", "E", "F", "G", "UNKNOWN"]
VALID_DEFAULT_FILE = ["Y", "N", "UNKNOWN"]


def validate_dataset(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Validate a loaded dataset for common issues.

    Args:
        df: Loaded DataFrame to validate.

    Returns:
        Tuple of (critical_errors, warnings).
        critical_errors: List of critical error messages that should stop training.
        warnings: List of non-critical warnings.
    """
    critical_errors = []
    warnings = []

    if list(df.columns) != EXPECTED_COLUMNS:
        missing = set(EXPECTED_COLUMNS) - set(df.columns)
        extra = set(df.columns) - set(EXPECTED_COLUMNS)
        if missing:
            critical_errors.append(f"Missing columns: {missing}")
        if extra:
            warnings.append(f"Unexpected columns: {extra}")

    if df["loan_status"].isna().any():
        critical_errors.append("Target column 'loan_status' contains missing values")

    valid_targets = df["loan_status"].dropna().unique()
    invalid_targets = set(valid_targets) - set(VALID_TARGET_CLASSES)
    if invalid_targets:
        critical_errors.append(f"Invalid target classes: {invalid_targets}")

    if df.duplicated().any():
        n_dup = df.duplicated().sum()
        warnings.append(f"Found {n_dup} duplicate rows")

    for col, valid_vals in [
        ("person_home_ownership", VALID_HOME_OWNERSHIP),
        ("loan_intent", VALID_LOAN_INTENT),
        ("loan_grade", VALID_LOAN_GRADE),
        ("cb_person_default_on_file", VALID_DEFAULT_FILE),
    ]:
        if col in df.columns:
            invalid = set(df[col].dropna().unique()) - set(valid_vals)
            if invalid:
                warnings.append(f"Non-standard values in {col}: {invalid}")

    if "person_age" in df.columns:
        n_invalid_age = ((df["person_age"] < 18) | (df["person_age"] > 100)).sum()
        if n_invalid_age > 0:
            warnings.append(f"Found {n_invalid_age} ages outside 18-100 range")

    if "person_income" in df.columns:
        n_invalid_income = (df["person_income"] <= 0).sum()
        if n_invalid_income > 0:
            warnings.append(f"Found {n_invalid_income} non-positive incomes")

    if "loan_amnt" in df.columns:
        n_invalid_amnt = (df["loan_amnt"] <= 0).sum()
        if n_invalid_amnt > 0:
            warnings.append(f"Found {n_invalid_amnt} non-positive loan amounts")

    return critical_errors, warnings


def load_dataset_with_validation(filepath: str | None = None) -> pd.DataFrame:
    """Load and validate dataset, raising on critical errors.

    Args:
        filepath: Path to the dataset file. If None, uses default path.

    Returns:
        DataFrame with the loaded dataset.

    Raises:
        ValueError: If validation finds critical issues.
    """
    from src.data.load_data import load_arff_dataset, DATASET_PATH

    df = load_arff_dataset(filepath or DATASET_PATH)
    critical_errors, warnings = validate_dataset(df)

    if warnings:
        for warning in warnings:
            print(f"Validation warning: {warning}")

    if critical_errors:
        raise ValueError(
            "Dataset validation failed:\n" + "\n".join(f"  - {e}" for e in critical_errors)
        )

    return df