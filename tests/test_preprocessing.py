"""Tests for preprocessing module."""

import pytest
import numpy as np
import pandas as pd
from src.data.load_data import load_arff_dataset, TARGET_COL
from src.features.preprocessing import (
    build_preprocessing_pipeline, fit_transform_data,
)


class TestPreprocessingPipeline:
    """Tests for preprocessing pipeline."""

    def test_build_pipeline_returns_column_transformer(self):
        """Test that build_preprocessing_pipeline returns a ColumnTransformer."""
        from sklearn.compose import ColumnTransformer
        pipeline = build_preprocessing_pipeline()
        assert isinstance(pipeline, ColumnTransformer)

    def test_fit_transform_data_returns_array_and_pipeline(self):
        """Test that fit_transform_data returns correct types."""
        df = load_arff_dataset()
        X, preprocessor = fit_transform_data(df)
        assert isinstance(X, np.ndarray)
        assert X.shape[0] == len(df)

    def test_fit_transform_data_no_nan(self):
        """Test that transformed data has no NaN values."""
        df = load_arff_dataset()
        X, _ = fit_transform_data(df)
        assert not np.isnan(X).any()

    def test_fit_transform_data_no_inf(self):
        """Test that transformed data has no Inf values."""
        df = load_arff_dataset()
        X, _ = fit_transform_data(df)
        assert not np.isinf(X).any()

    def test_pipeline_consistency(self):
        """Test that fitting and transforming separately gives same result."""
        df = load_arff_dataset()
        X1, preprocessor1 = fit_transform_data(df)

        preprocessor2 = build_preprocessing_pipeline()
        X2 = preprocessor2.fit_transform(df.drop(TARGET_COL, axis=1))

        assert X1.shape == X2.shape
        assert np.allclose(X1, X2)

    def test_feature_names_length(self):
        """Test that feature names match transformed shape."""
        df = load_arff_dataset()
        X, preprocessor = fit_transform_data(df)
        feature_names = preprocessor.get_feature_names_out()
        assert len(feature_names) == X.shape[1]

    def test_transform_single_row(self):
        """Test that a single row can be transformed."""
        df = load_arff_dataset()
        X, preprocessor = fit_transform_data(df)

        # Transform first row
        single_row = df.drop(TARGET_COL, axis=1).iloc[:1]
        X_single = preprocessor.transform(single_row)
        assert X_single.shape == (1, X.shape[1])
        assert not np.isnan(X_single).any()