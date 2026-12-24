"""FastAPI application for loan default prediction."""

import logging
import re
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from src.api.schemas import (
    BorrowerRequest, BatchRequest, PredictionResponse,
    BatchPredictionResponse, ModelInfoResponse, HealthResponse, ReadyResponse,
)
from src.api.dependencies import ModelPipeline
from src.config import API_HOST, API_PORT

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)


FEATURE_COLUMNS = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
]


def _redact_sensitive_data(message: str) -> str:
    """Redact sensitive financial information from log messages.

    Removes or masks financial values that could identify borrower information
    in log output. This prevents sensitive data from being written to logs.

    Args:
        message: Log message that may contain sensitive data.

    Returns:
        Log message with sensitive values redacted.
    """
    # Redact income values (person_income pattern)
    message = re.sub(r'"person_income"\s*:\s*[\d.]+', '"person_income": [REDACTED]', message)
    # Redact loan amount values
    message = re.sub(r'"loan_amnt"\s*:\s*[\d.]+', '"loan_amnt": [REDACTED]', message)
    # Redact interest rate values
    message = re.sub(r'"loan_int_rate"\s*:\s*[\d.]+', '"loan_int_rate": [REDACTED]', message)
    # Redact age values
    message = re.sub(r'"person_age"\s*:\s*\d+', '"person_age": [REDACTED]', message)
    return message


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown."""
    logger.info("Starting up Loan Default Prediction API...")
    app.state.model_pipeline = ModelPipeline()
    if app.state.model_pipeline.is_ready:
        logger.info("Model loaded, validated, and ready at startup")
    elif app.state.model_pipeline.is_loaded:
        logger.warning("Model loaded but validation or readiness check failed")
    else:
        logger.error("Model failed to load or validate at startup")
    yield
    logger.info("Shutting down Loan Default Prediction API...")


app = FastAPI(
    title="Loan Default Prediction API",
    description="Predicts loan default risk using an XGBoost model",
    version="1.0.0",
    lifespan=lifespan,
)


def _borrower_to_dict(borrower: BorrowerRequest) -> dict:
    """Convert a borrower request to a dict with original feature columns.

    Args:
        borrower: BorrowerRequest object.

    Returns:
        Dictionary with original feature values.
    """
    return {
        "person_age": borrower.person_age,
        "person_income": borrower.person_income,
        "person_home_ownership": borrower.person_home_ownership,
        "person_emp_length": borrower.person_emp_length,
        "loan_intent": borrower.loan_intent,
        "loan_grade": borrower.loan_grade,
        "loan_amnt": borrower.loan_amnt,
        "loan_int_rate": borrower.loan_int_rate,
        "loan_percent_income": borrower.loan_amnt / borrower.person_income,
        "cb_person_default_on_file": borrower.cb_person_default_on_file,
        "cb_person_cred_hist_length": borrower.cb_person_cred_hist_length,
    }


def _borrowers_to_df(borrowers: list) -> pd.DataFrame:
    """Convert a list of borrower dicts to a DataFrame.

    Args:
        borrowers: List of borrower dictionaries.

    Returns:
        DataFrame with original feature columns.
    """
    return pd.DataFrame(borrowers, columns=FEATURE_COLUMNS)


def _get_model(request: Request) -> ModelPipeline:
    """Get the model pipeline from FastAPI app state.

    Args:
        request: FastAPI request object.

    Returns:
        ModelPipeline instance.
    """
    return request.app.state.model_pipeline


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check(request: Request):
    """API liveness check — is the process running?"""
    return HealthResponse(status="healthy")


@app.get("/ready", response_model=ReadyResponse, tags=["Health"])
async def readiness_check(request: Request):
    """API readiness check — is the model loaded, validated, and usable?"""
    model = _get_model(request)
    if model.is_ready:
        return ReadyResponse(status="ready", model_loaded=True)
    elif model.is_loaded:
        return ReadyResponse(status="partially ready", model_loaded=True)
    return ReadyResponse(status="not ready", model_loaded=False)


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
async def model_info(request: Request):
    """Get model metadata and information."""
    try:
        model = _get_model(request)
        if not model.is_loaded:
            raise HTTPException(status_code=503, detail="Model not loaded")
        info = model.get_info()
    except HTTPException:
        raise
    except Exception:
        logger.exception("Error getting model info")
        raise HTTPException(status_code=503, detail="Failed to retrieve model information")

    return ModelInfoResponse(
        model_version=info.get('model_version', '1.0.0'),
        model_name=info.get('model_name', 'Unknown'),
        training_date=info.get('training_date', 'Unknown'),
        n_features=info.get('n_features', 0),
        features=info.get('features', []),
        metrics=info.get('metrics', {}),
        calibrated=info.get('calibrated', False),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(borrower: BorrowerRequest, request: Request):
    """Predict loan default risk for a single borrower."""
    try:
        model = _get_model(request)
        if not model.is_loaded:
            raise HTTPException(status_code=503, detail="Model not loaded")
        borrower_df = _borrowers_to_df([_borrower_to_dict(borrower)])
        result = model.predict(borrower_df)
        # Log only prediction results, not borrower details
        logger.info(
            f"Prediction: default_prob={result['default_probability']:.4f}, "
            f"risk={result['risk_level']}"
        )
        return PredictionResponse(**result)
    except HTTPException:
        raise
    except Exception:
        logger.exception("Prediction error")
        raise HTTPException(status_code=500, detail="An internal prediction error occurred")


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch(request: BatchRequest, api_request: Request):
    """Predict loan default risk for multiple borrowers."""
    try:
        model = _get_model(api_request)
        if not model.is_loaded:
            raise HTTPException(status_code=503, detail="Model not loaded")
        borrowers_df = _borrowers_to_df([_borrower_to_dict(b) for b in request.borrowers])
        results = model.predict_batch(borrowers_df)
        logger.info(f"Batch prediction: {len(results)} borrowers processed")
        return BatchPredictionResponse(
            predictions=[PredictionResponse(**r) for r in results],
            model_version=results[0]['model_version'] if results else '1.0.0',
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Batch prediction error")
        raise HTTPException(status_code=500, detail="An internal prediction error occurred")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=API_HOST, port=API_PORT)
