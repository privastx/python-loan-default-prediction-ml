"""Pytest configuration and fixtures for the project."""

import sys
from unittest.mock import MagicMock, patch
import pytest


@pytest.fixture(autouse=True)
def mock_model_pipeline():
    """Mock the model pipeline for all tests."""
    mock_pipeline = MagicMock()
    mock_pipeline.is_loaded = True
    mock_pipeline.is_ready = True
    mock_pipeline.predict.return_value = {
        'default_probability': 0.15,
        'risk_level': 'LOW',
        'model_version': '1.0.0',
    }
    mock_pipeline.predict_batch.return_value = [
        {'default_probability': 0.15, 'risk_level': 'LOW', 'model_version': '1.0.0'},
        {'default_probability': 0.65, 'risk_level': 'HIGH', 'model_version': '1.0.0'},
    ]
    mock_pipeline.get_info.return_value = {
        'model_version': '1.0.0',
        'model_name': 'XGBoost (Calibrated)',
        'training_date': '2024-01-01',
        'n_features': 20,
        'features': ['feature1', 'feature2'],
        'metrics': {'roc_auc': 0.85},
        'calibrated': True,
    }

    def mock_predict_batch(batch):
        n = len(batch) if hasattr(batch, '__len__') else len(batch.columns)
        return [
            {'default_probability': 0.15, 'risk_level': 'LOW', 'model_version': '1.0.0'}
            for _ in range(n)
        ]
    mock_pipeline.predict_batch.side_effect = mock_predict_batch

    with patch('src.api.dependencies.ModelPipeline', return_value=mock_pipeline):
        yield mock_pipeline


@pytest.fixture
def api_client(mock_model_pipeline):
    """Create test client with mocked model pipeline."""
    from fastapi.testclient import TestClient
    from src.api.main import app
    app.state.model_pipeline = mock_model_pipeline
    return TestClient(app)