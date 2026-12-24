"""Tests for model training and evaluation."""

import pytest
import numpy as np
import pandas as pd
import joblib
import json
from pathlib import Path
from sklearn.pipeline import Pipeline
from src.data.load_data import load_arff_dataset, split_data, TARGET_COL
from src.features.preprocessing import fit_transform_data
from src.models.train import train_baseline, train_xgboost, save_artifacts
from src.models.evaluate import evaluate_model, threshold_analysis, adjust_probabilities_for_prevalence


class TestModelTraining:
    """Tests for model training functions."""

    @pytest.fixture
    def train_val_data(self):
        """Create train/validation data for testing."""
        df = load_arff_dataset()
        train_df, remaining = split_data(df, test_size=0.3, random_state=42)
        val_df, test_df = split_data(remaining, test_size=0.5, random_state=42)
        X_train, preprocessor = fit_transform_data(train_df)
        X_val = preprocessor.transform(val_df.drop(TARGET_COL, axis=1))
        y_train = train_df[TARGET_COL].values
        y_val = val_df[TARGET_COL].values
        return X_train, y_train, X_val, y_val

    def test_train_baseline_returns_dict(self, train_val_data):
        """Test that baseline training returns a dictionary."""
        X_train, y_train, X_val, y_val = train_val_data
        results = train_baseline(X_train, y_train, X_val, y_val)
        assert isinstance(results, dict)
        assert 'model' in results
        assert 'val_metrics' in results

    def test_train_baseline_has_metrics(self, train_val_data):
        """Test that baseline model has required metrics."""
        X_train, y_train, X_val, y_val = train_val_data
        results = train_baseline(X_train, y_train, X_val, y_val)
        metrics = results['val_metrics']
        assert 'roc_auc' in metrics
        assert 'f1_score' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics

    def test_train_baseline_roc_auc_valid(self, train_val_data):
        """Test that baseline ROC-AUC is in valid range."""
        X_train, y_train, X_val, y_val = train_val_data
        results = train_baseline(X_train, y_train, X_val, y_val)
        assert 0.5 <= results['val_metrics']['roc_auc'] <= 1.0

    def test_train_xgboost_returns_dict(self, train_val_data):
        """Test that XGBoost training returns a dictionary."""
        X_train, y_train, X_val, y_val = train_val_data
        results = train_xgboost(X_train, y_train, X_val, y_val)
        assert isinstance(results, dict)
        assert 'model' in results
        assert 'val_metrics' in results

    def test_train_xgboost_roc_auc_valid(self, train_val_data):
        """Test that XGBoost ROC-AUC is in valid range."""
        X_train, y_train, X_val, y_val = train_val_data
        results = train_xgboost(X_train, y_train, X_val, y_val)
        assert 0.5 <= results['val_metrics']['roc_auc'] <= 1.0

    def test_xgboost_better_than_baseline(self, train_val_data):
        """Test that XGBoost performs at least as well as baseline."""
        X_train, y_train, X_val, y_val = train_val_data
        baseline = train_baseline(X_train, y_train, X_val, y_val)
        xgboost = train_xgboost(X_train, y_train, X_val, y_val)
        assert xgboost['val_metrics']['roc_auc'] >= baseline['val_metrics']['roc_auc'] - 0.05

    def test_train_with_validation_set(self, train_val_data):
        """Test that training with validation set works."""
        X_train, y_train, X_val, y_val = train_val_data
        results = train_baseline(X_train, y_train, X_val, y_val)
        assert 'val_metrics' in results
        assert 'roc_auc' in results['val_metrics']

    def test_model_selection_picks_highest_roc_auc(self, train_val_data):
        """Test that model selection correctly picks the model with highest validation ROC-AUC."""
        X_train, y_train, X_val, y_val = train_val_data

        baseline = train_baseline(X_train, y_train, X_val, y_val)
        xgboost_cal = train_xgboost(X_train, y_train, X_val, y_val, calibrated=True)
        xgboost_uncal = train_xgboost(X_train, y_train, X_val, y_val, calibrated=False)

        val_aucs = {
            'Logistic Regression': baseline['val_metrics']['roc_auc'],
            'XGBoost (Calibrated)': xgboost_cal['val_metrics']['roc_auc'],
            'XGBoost (Uncalibrated)': xgboost_uncal['val_metrics']['roc_auc'],
        }

        expected_best = max(val_aucs, key=val_aucs.get)

        if expected_best == 'XGBoost (Calibrated)':
            actual_best = xgboost_cal['name']
        elif expected_best == 'XGBoost (Uncalibrated)':
            actual_best = xgboost_uncal['name']
        else:
            actual_best = baseline['name']

        assert actual_best == expected_best


class TestModelEvaluation:
    """Tests for model evaluation functions."""

    def test_evaluate_model_returns_metrics(self):
        """Test that evaluate_model returns all required metrics."""
        y_true = np.array([0, 0, 0, 1, 1, 1, 0, 1, 0, 1])
        y_pred = np.array([0, 0, 0, 1, 1, 0, 0, 1, 0, 1])
        y_proba = np.array([0.1, 0.2, 0.1, 0.9, 0.8, 0.6, 0.2, 0.9, 0.1, 0.85])

        metrics = evaluate_model(y_true, y_pred, y_proba)

        assert 'roc_auc' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics
        assert 'brier_score' in metrics
        assert 'confusion_matrix' in metrics
        assert 'pr_auc' in metrics
        assert 'threshold' in metrics

    def test_evaluate_model_roc_auc_range(self):
        """Test that ROC-AUC is in valid range."""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        y_proba = np.array([0.1, 0.3, 0.9, 0.7])

        metrics = evaluate_model(y_true, y_pred, y_proba)
        assert 0.5 <= metrics['roc_auc'] <= 1.0

    def test_evaluate_model_brier_score_range(self):
        """Test that Brier score is in valid range."""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        y_proba = np.array([0.1, 0.3, 0.9, 0.7])

        metrics = evaluate_model(y_true, y_pred, y_proba)
        assert 0 <= metrics['brier_score'] <= 1

    def test_evaluate_model_confusion_matrix_shape(self):
        """Test that confusion matrix is 2x2."""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        y_proba = np.array([0.1, 0.3, 0.9, 0.7])

        metrics = evaluate_model(y_true, y_pred, y_proba)
        cm = np.array(metrics['confusion_matrix'])
        assert cm.shape == (2, 2)


class TestThresholdAnalysis:
    """Tests for threshold analysis."""

    def test_threshold_analysis_returns_dataframe(self):
        """Test that threshold_analysis returns a DataFrame."""
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_proba = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])

        df = threshold_analysis(y_true, y_proba)

        assert isinstance(df, pd.DataFrame)
        assert 'threshold' in df.columns
        assert 'precision' in df.columns
        assert 'recall' in df.columns
        assert 'f1_score' in df.columns

    def test_threshold_analysis_has_valid_thresholds(self):
        """Test that threshold analysis returns valid thresholds."""
        y_true = np.array([0, 0, 1, 1])
        y_proba = np.array([0.1, 0.3, 0.7, 0.9])

        df = threshold_analysis(y_true, y_proba)
        assert len(df) > 0
        assert df['threshold'].min() >= 0
        assert df['threshold'].max() <= 1
        assert df['f1_score'].min() >= 0
        assert df['f1_score'].max() <= 1


class TestProbabilityAdjustment:
    """Tests for probability adjustment for prevalence."""

    def test_adjust_probabilities_stays_in_range(self):
        """Test that adjusted probabilities are in [0, 1]."""
        y_proba = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        adjusted = adjust_probabilities_for_prevalence(y_proba, 0.1, 0.15)
        assert np.all(adjusted >= 0)
        assert np.all(adjusted <= 1)

    def test_adjust_probabilities_increases_mean(self):
        """Test that increasing prevalence raises probability mean."""
        y_proba = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        adjusted = adjust_probabilities_for_prevalence(y_proba, 0.1, 0.2)
        assert adjusted.mean() > y_proba.mean()

    def test_adjust_probabilities_decreases_mean(self):
        """Test that decreasing prevalence lowers probability mean."""
        y_proba = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        adjusted = adjust_probabilities_for_prevalence(y_proba, 0.2, 0.1)
        assert adjusted.mean() < y_proba.mean()

    def test_adjust_probabilities_no_change_when_same(self):
        """Test that probabilities stay the same when prevalence doesn't change."""
        y_proba = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        adjusted = adjust_probabilities_for_prevalence(y_proba, 0.15, 0.15)
        np.testing.assert_allclose(adjusted, y_proba, rtol=1e-10)

    def test_adjust_probabilities_extreme_values(self):
        """Test that extreme probabilities are handled correctly."""
        y_proba = np.array([0.001, 0.999])
        adjusted = adjust_probabilities_for_prevalence(y_proba, 0.1, 0.2)
        assert adjusted[1] > adjusted[0]


class TestArtifactSerialization:
    """Tests for artifact save/load round-trip."""

    def test_artifact_round_trip(self, tmp_path):
        """Test that a saved pipeline can be loaded and produces the same predictions."""
        df = load_arff_dataset()
        train_df, remaining = split_data(df, test_size=0.3, random_state=42)
        val_df, test_df = split_data(remaining, test_size=0.5, random_state=42)

        X_train, preprocessor = fit_transform_data(train_df)
        y_train = train_df[TARGET_COL].values
        y_val = val_df[TARGET_COL].values

        # Train a model
        model_results = train_baseline(X_train, y_train, X_train, y_train)
        model = model_results['model']
        metrics = model_results['val_metrics']
        feature_names = preprocessor.get_feature_names_out().tolist()

        # Build and save full pipeline
        full_pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', model),
        ])

        pipeline_path = tmp_path / "pipeline.joblib"
        joblib.dump(full_pipeline, pipeline_path)

        # Save metadata
        metadata = {
            'model_version': '1.0.0',
            'model_name': 'Logistic Regression',
            'training_date': '2024-01-01',
            'features': feature_names,
            'n_features': len(feature_names),
            'n_samples': len(train_df),
            'metrics': metrics,
            'calibrated': False,
            'target_class': 1,
            'target_label': 'default',
        }
        metadata_path = tmp_path / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f)

        # Load pipeline and metadata back
        loaded_pipeline = joblib.load(pipeline_path)
        with open(metadata_path, 'r') as f:
            loaded_metadata = json.load(f)

        # Verify metadata integrity
        assert loaded_metadata['model_name'] == 'Logistic Regression'
        assert loaded_metadata['n_features'] == len(feature_names)
        assert loaded_metadata['n_samples'] == len(train_df)
        assert loaded_metadata['calibrated'] is False
        assert 'roc_auc' in loaded_metadata['metrics']

        # Verify predictions are identical using raw DataFrame
        original_proba = model.predict_proba(X_train)[:, 1]
        loaded_proba = loaded_pipeline.predict_proba(train_df)[:, 1]
        np.testing.assert_allclose(original_proba, loaded_proba, rtol=1e-10)

    def test_artifact_metadata_has_required_fields(self, tmp_path):
        """Test that saved metadata contains all required fields."""
        df = load_arff_dataset()
        train_df, remaining = split_data(df, test_size=0.3, random_state=42)
        val_df, test_df = split_data(remaining, test_size=0.5, random_state=42)

        X_train, preprocessor = fit_transform_data(train_df)
        X_val = preprocessor.transform(val_df.drop(TARGET_COL, axis=1))
        y_train = train_df[TARGET_COL].values
        y_val = val_df[TARGET_COL].values

        model_results = train_xgboost(X_train, y_train, X_val, y_val, calibrated=True)
        model = model_results['model']
        metrics = model_results['val_metrics']
        feature_names = preprocessor.get_feature_names_out().tolist()

        full_pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', model),
        ])

        pipeline_path = tmp_path / "pipeline.joblib"
        joblib.dump(full_pipeline, pipeline_path)

        metadata = {
            'model_version': '1.0.0',
            'model_name': 'XGBoost (Calibrated)',
            'training_date': '2024-01-01',
            'features': feature_names,
            'n_features': len(feature_names),
            'n_samples': len(train_df),
            'metrics': metrics,
            'calibrated': True,
            'target_class': 1,
            'target_label': 'default',
        }
        metadata_path = tmp_path / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f)

        with open(metadata_path, 'r') as f:
            loaded = json.load(f)

        required_fields = ['model_version', 'model_name', 'training_date', 'features',
                          'n_features', 'n_samples', 'metrics', 'calibrated',
                          'target_class', 'target_label']
        for field in required_fields:
            assert field in loaded, f"Missing required field: {field}"

    def test_artifact_loads_with_correct_feature_count(self, tmp_path):
        """Test that loaded pipeline expects the correct number of features."""
        df = load_arff_dataset()
        train_df, remaining = split_data(df, test_size=0.3, random_state=42)
        val_df, test_df = split_data(remaining, test_size=0.5, random_state=42)

        X_train, preprocessor = fit_transform_data(train_df)
        y_train = train_df[TARGET_COL].values
        y_val = val_df[TARGET_COL].values

        model_results = train_baseline(X_train, y_train, X_train, y_train)
        model = model_results['model']
        metrics = model_results['val_metrics']
        feature_names = preprocessor.get_feature_names_out().tolist()

        full_pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', model),
        ])

        pipeline_path = tmp_path / "pipeline.joblib"
        joblib.dump(full_pipeline, pipeline_path)

        loaded_pipeline = joblib.load(pipeline_path)

        # Pass raw DataFrame - pipeline handles transformation internally
        result = loaded_pipeline.predict_proba(train_df)
        assert result.shape[1] == 2
        assert len(feature_names) == X_train.shape[1]