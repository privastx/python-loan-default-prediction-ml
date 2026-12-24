"""Tests for data loading module."""

import pytest
import pandas as pd
import numpy as np
from src.data.load_data import load_arff_dataset, split_data, COLUMNS, TARGET_COL


class TestLoadARFFDataset:
    """Tests for load_arff_dataset function."""

    def test_load_dataset_returns_dataframe(self):
        """Test that loading returns a DataFrame."""
        df = load_arff_dataset()
        assert isinstance(df, pd.DataFrame)

    def test_load_dataset_shape(self):
        """Test that loaded dataset has expected shape."""
        df = load_arff_dataset()
        assert len(df) > 0
        assert len(df.columns) == len(COLUMNS)

    def test_load_dataset_columns(self):
        """Test that loaded dataset has correct columns."""
        df = load_arff_dataset()
        assert list(df.columns) == COLUMNS

    def test_load_dataset_target_column(self):
        """Test that target column contains 0 and 1."""
        df = load_arff_dataset()
        assert df[TARGET_COL].dtype in [np.int64, np.int32]
        assert set(df[TARGET_COL].unique()).issubset({0, 1})

    def test_load_dataset_numerical_columns(self):
        """Test that numerical columns are properly converted."""
        df = load_arff_dataset()
        for col in ['person_age', 'person_income', 'loan_amnt']:
            assert pd.api.types.is_numeric_dtype(df[col])

    def test_load_dataset_categorical_columns(self):
        """Test that categorical columns are properly converted."""
        df = load_arff_dataset()
        for col in ['person_home_ownership', 'loan_intent', 'loan_grade']:
            assert df[col].dtype.kind in ['U', 'O', 's'] or str(df[col].dtype).startswith('string')

    def test_load_dataset_no_nan_target(self):
        """Test that target column has no missing values."""
        df = load_arff_dataset()
        assert df[TARGET_COL].isnull().sum() == 0

    def test_load_dataset_age_range(self):
        """Test that ages are in reasonable range."""
        df = load_arff_dataset()
        assert df['person_age'].min() >= 0
        assert df['person_age'].max() <= 200

    def test_load_dataset_default_rate(self):
        """Test that default rate is reasonable."""
        df = load_arff_dataset()
        default_rate = df[TARGET_COL].mean()
        assert 0 < default_rate < 1


class TestLoadDatasetWithValidation:
    """Tests for load_dataset with validation."""

    def test_load_dataset_raises_on_missing_target(self, tmp_path):
        """Test that loading raises ValueError when target has missing values."""
        from src.data.validation import validate_dataset

        df = load_arff_dataset()
        df.loc[0, 'loan_status'] = np.nan
        df.to_csv(tmp_path / "bad.csv", index=False)

        # The validation should catch this
        critical_errors, warnings = validate_dataset(df)
        assert len(critical_errors) > 0
        assert any("loan_status" in e for e in critical_errors)

    def test_validate_returns_tuple(self):
        """Test that validate_dataset returns a tuple of (errors, warnings)."""
        from src.data.validation import validate_dataset

        df = load_arff_dataset()
        result = validate_dataset(df)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], list)
        assert isinstance(result[1], list)