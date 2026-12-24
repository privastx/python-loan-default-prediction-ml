"""Data loading module for the Credit Risk dataset.

Features:
    - person_age: Age of the applicant
    - person_income: Annual income of the applicant
    - person_home_ownership: Home ownership status (RENT, OWN, MORTGAGE, OTHER, UNKNOWN)
    - person_emp_length: Employment length in years
    - loan_intent: Intent of the loan (DEBTCONSOLIDATION, EDUCATION, HOMEIMPROVEMENT,
                   MEDICAL, PERSONAL, VENTURE, UNKNOWN)
    - loan_grade: Loan grade (A-G)
    - loan_amnt: Loan amount requested
    - loan_int_rate: Interest rate of the loan
    - loan_status: Loan status (0=Non-Default, 1=Default) - TARGET
    - loan_percent_income: Derived feature - loan amount as percentage of income
                          (loan_amnt / person_income)
    - cb_person_default_on_file: Whether the person has a default on file (Y/N)
    - cb_person_cred_hist_length: Length of credit history
"""

import pandas as pd
import numpy as np
from pathlib import Path

from src.data.validation import validate_dataset

DATASET_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "dataset"

COLUMNS = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_status",
    "loan_percent_income",  # Derived: loan_amnt / person_income
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
]

CATEGORICAL_COLS = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]

NUMERICAL_COLS = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

TARGET_COL = "loan_status"


def load_arff_dataset(filepath: str | Path = DATASET_PATH) -> pd.DataFrame:
    """Load the Credit Risk dataset from ARFF format.

    The dataset uses a simplified ARFF format with:
    - Lines starting with '%' as comments
    - '@RELATION' and '@DATA' tags
    - Comma-separated values after @DATA

    Args:
        filepath: Path to the ARFF dataset file.

    Returns:
        DataFrame with the dataset loaded into named columns.
    """
    filepath = Path(filepath)

    data_lines = []
    with open(filepath, "r") as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("%") or stripped.startswith("@") or not stripped:
                continue
            data_lines.append(stripped)

    records = []
    for line in data_lines:
        fields = [field.strip() if field.strip() != "?" else "" for field in line.split(",")]
        records.append(fields)

    df = pd.DataFrame(records, columns=COLUMNS)

    # Convert numerical columns
    for col in NUMERICAL_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Convert target to integer
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    # Convert categorical columns
    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype(str)

    # Convert cb_person_default_on_file to Y/N format
    df["cb_person_default_on_file"] = df["cb_person_default_on_file"].str.upper()

    return df


def load_dataset(filepath: str | Path = DATASET_PATH) -> pd.DataFrame:
    """Load the dataset with validation.

    Args:
        filepath: Path to the dataset file.

    Returns:
        DataFrame with the loaded dataset.

    Raises:
        ValueError: If validation finds critical issues.
    """
    df = load_arff_dataset(filepath)
    critical_errors, warnings = validate_dataset(df)

    if warnings:
        for warning in warnings:
            print(f"Validation warning: {warning}")

    if critical_errors:
        raise ValueError(
            "Dataset validation failed:\n" + "\n".join(f"  - {e}" for e in critical_errors)
        )

    return df


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    train_size: float | None = None,
    random_state: int = 42,
    stratify_col: str = TARGET_COL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataset into train and test sets.

    Args:
        df: Input DataFrame.
        test_size: Proportion of data for testing.
        train_size: Proportion of data for training. If None, computed as 1 - test_size.
        random_state: Random seed for reproducibility.
        stratify_col: Column to use for stratified splitting.

    Returns:
        Tuple of (train_df, test_df).
    """
    from sklearn.model_selection import train_test_split

    if train_size is None:
        train_size = 1.0 - test_size

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        train_size=train_size,
        random_state=random_state,
        stratify=df[stratify_col] if stratify_col else None,
    )

    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)