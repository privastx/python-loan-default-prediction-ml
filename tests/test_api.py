"""Tests for API endpoints."""

import pytest
import json
from pathlib import Path
from unittest.mock import patch, MagicMock
import numpy as np


@pytest.fixture
def client(api_client):
    """Create test client."""
    return api_client


class TestHealthEndpoint:
    """Tests for /health endpoint."""

    def test_health_returns_200(self, client):
        """Test health endpoint returns 200."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_response_structure(self, client):
        """Test health response has correct structure."""
        response = client.get("/health")
        data = response.json()
        assert 'status' in data
        assert data['status'] == "healthy"


class TestReadyEndpoint:
    """Tests for /ready endpoint."""

    def test_ready_returns_200(self, client):
        """Test ready endpoint returns 200."""
        response = client.get("/ready")
        assert response.status_code == 200

    def test_ready_response_structure(self, client):
        """Test ready response has correct structure."""
        response = client.get("/ready")
        data = response.json()
        assert 'status' in data
        assert 'model_loaded' in data
        assert data['status'] in ['ready', 'partially ready', 'not ready']
        assert data['model_loaded'] is True

    def test_ready_status_when_model_is_ready(self, client):
        """Test ready endpoint returns 'ready' status when model is fully operational."""
        response = client.get("/ready")
        data = response.json()
        assert data['status'] == 'ready'


class TestModelInfoEndpoint:
    """Tests for /model/info endpoint."""

    def test_model_info_returns_200(self, client):
        """Test model info endpoint returns 200."""
        response = client.get("/model/info")
        assert response.status_code == 200

    def test_model_info_response_structure(self, client):
        """Test model info response has correct structure."""
        response = client.get("/model/info")
        data = response.json()
        assert 'model_version' in data
        assert 'model_name' in data
        assert 'training_date' in data
        assert 'n_features' in data
        assert 'features' in data
        assert 'metrics' in data
        assert 'calibrated' in data


class TestPredictEndpoint:
    """Tests for /predict endpoint."""

    def test_predict_valid_request(self, client):
        """Test prediction with valid request."""
        borrower = {
            "person_age": 30,
            "person_income": 50000,
            "person_home_ownership": "RENT",
            "person_emp_length": 3,
            "loan_intent": "PERSONAL",
            "loan_grade": "B",
            "loan_amnt": 10000,
            "loan_int_rate": 12.0,
            "cb_person_default_on_file": "N",
            "cb_person_cred_hist_length": 5,
        }
        response = client.post("/predict", json=borrower)
        assert response.status_code == 200

    def test_predict_response_structure(self, client):
        """Test prediction response has correct structure."""
        borrower = {
            "person_age": 30,
            "person_income": 50000,
            "person_home_ownership": "RENT",
            "person_emp_length": 3,
            "loan_intent": "PERSONAL",
            "loan_grade": "B",
            "loan_amnt": 10000,
            "loan_int_rate": 12.0,
            "cb_person_default_on_file": "N",
            "cb_person_cred_hist_length": 5,
        }
        response = client.post("/predict", json=borrower)
        data = response.json()
        assert 'default_probability' in data
        assert 'risk_level' in data
        assert 'model_version' in data
        assert 0 <= data['default_probability'] <= 1
        assert data['risk_level'] in ['LOW', 'MEDIUM', 'HIGH']

    def test_predict_invalid_age(self, client):
        """Test prediction with invalid age."""
        borrower = {
            "person_age": 10,  # Too young
            "person_income": 50000,
            "person_home_ownership": "RENT",
            "person_emp_length": 3,
            "loan_intent": "PERSONAL",
            "loan_grade": "B",
            "loan_amnt": 10000,
            "loan_int_rate": 12.0,
            "cb_person_default_on_file": "N",
            "cb_person_cred_hist_length": 5,
        }
        response = client.post("/predict", json=borrower)
        assert response.status_code == 422

    def test_predict_missing_fields(self, client):
        """Test prediction with missing required fields."""
        borrower = {
            "person_age": 30,
        }
        response = client.post("/predict", json=borrower)
        assert response.status_code == 422

    def test_predict_with_null_optional_fields(self, client):
        """Test prediction with null optional fields."""
        borrower = {
            "person_age": 30,
            "person_income": 50000,
            "person_home_ownership": "RENT",
            "person_emp_length": None,
            "loan_intent": "PERSONAL",
            "loan_grade": "B",
            "loan_amnt": 10000,
            "loan_int_rate": None,
            "cb_person_default_on_file": "N",
            "cb_person_cred_hist_length": None,
        }
        response = client.post("/predict", json=borrower)
        assert response.status_code == 200


class TestBatchPredictEndpoint:
    """Tests for /predict/batch endpoint."""

    def test_batch_predict_valid_request(self, client):
        """Test batch prediction with valid request."""
        borrowers = [
            {
                "person_age": 30,
                "person_income": 50000,
                "person_home_ownership": "RENT",
                "person_emp_length": 3,
                "loan_intent": "PERSONAL",
                "loan_grade": "B",
                "loan_amnt": 10000,
                "loan_int_rate": 12.0,
                "cb_person_default_on_file": "N",
                "cb_person_cred_hist_length": 5,
            },
            {
                "person_age": 25,
                "person_income": 30000,
                "person_home_ownership": "RENT",
                "person_emp_length": 1,
                "loan_intent": "PERSONAL",
                "loan_grade": "D",
                "loan_amnt": 5000,
                "loan_int_rate": 18.0,
                "cb_person_default_on_file": "Y",
                "cb_person_cred_hist_length": 2,
            },
        ]
        response = client.post("/predict/batch", json={"borrowers": borrowers})
        assert response.status_code == 200

    def test_batch_predict_response_structure(self, client):
        """Test batch prediction response has correct structure."""
        borrowers = [
            {
                "person_age": 30,
                "person_income": 50000,
                "person_home_ownership": "RENT",
                "person_emp_length": 3,
                "loan_intent": "PERSONAL",
                "loan_grade": "B",
                "loan_amnt": 10000,
                "loan_int_rate": 12.0,
                "cb_person_default_on_file": "N",
                "cb_person_cred_hist_length": 5,
            },
        ]
        response = client.post("/predict/batch", json={"borrowers": borrowers})
        data = response.json()
        assert 'predictions' in data
        assert 'model_version' in data
        assert len(data['predictions']) == 1

    def test_batch_predict_empty_list(self, client):
        """Test batch prediction with empty list."""
        response = client.post("/predict/batch", json={"borrowers": []})
        assert response.status_code == 422