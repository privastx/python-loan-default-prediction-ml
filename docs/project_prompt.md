# Project Requirements: Loan Default Prediction

## Overview

Build an end-to-end ML application that predicts loan default risk. The application trains an XGBoost model on a credit risk dataset, serves it via a FastAPI backend, and provides a Streamlit frontend where users can enter borrower details and view predictions.

## Technology Stack

- **Python** — Data processing, feature engineering, model development
- **XGBoost** — Primary model for classification
- **Logistic Regression** — Baseline model for comparison
- **FastAPI** — REST API for model serving
- **Streamlit** — Interactive frontend

## Core Features

### 1. Model Training Pipeline

- Load and inspect the OpenML Credit Risk dataset
- Perform exploratory data analysis:
  - Understand features and target variable
  - Investigate missing values
  - Examine distribution of defaults
  - Identify categorical and numerical variables
  - Investigate potential data leakage
- Build preprocessing pipelines handling categorical features and missing values
  - Separate pipelines for Logistic Regression (with StandardScaler) and XGBoost (without scaling)
- Train Logistic Regression as baseline with balanced class weights
- Train XGBoost classifier with `CalibratedClassifierCV` for probability calibration
- Evaluate both models using: ROC-AUC, PR-AUC, Precision, Recall, F1-score, Brier Score, Log Loss, Confusion Matrix
- Perform threshold analysis to find the F1-optimal classification threshold
- Evaluate calibration (reliability diagram, ECE, Brier score) on validation data
- Apply prevalence adjustment via `TARGET_PREVALENCE` (uses Bayes' theorem to recalibrate probabilities from training prevalence to target population prevalence)
- Select the best model by validation ROC-AUC
- Evaluate the selected model on the test set
- Save the full pipeline (preprocessing + model) as a single artifact

### 2. Data Validation Module

- Validate dataset schema (expected columns, types, ranges)
- Detect missing values in target column
- Detect invalid target classes
- Detect duplicate rows
- Validate categorical value ranges
- Validate numerical ranges (age 18-100, positive income, positive loan amount)
- Return critical errors and warnings

### 3. FastAPI Backend

Provide five endpoints:

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/health` | GET | API health check (liveness); returns `{"status": "healthy"}` |
| `/ready` | GET | Readiness check; returns model loading state: `"ready"`, `"partially ready"`, or `"not ready"` |
| `/model/info` | GET | Model metadata (version, features, etc.) |
| `/predict` | POST | Predict loan default risk for a single borrower |
| `/predict/batch` | POST | Predict risk for multiple borrowers (max `MAX_BATCH_SIZE`) |

Request schema (Pydantic validated):
- `person_age` (18-100), `person_income` (>0), `person_home_ownership` (RENT, OWN, MORTGAGE, OTHER)
- `person_emp_length` (optional, cannot exceed age - 18)
- `loan_intent` (DEBTCONSOLIDATION, EDUCATION, HOMEIMPROVEMENT, MEDICAL, PERSONAL, VENTURE)
- `loan_grade` (A-G), `loan_amnt` (>0), `loan_int_rate` (0-50%, optional)
- `cb_person_default_on_file` (Y/N), `cb_person_cred_hist_length` (optional, cannot exceed age)
- `loan_percent_income` is computed server-side as `loan_amnt / person_income`

Response schema:
- `default_probability` — predicted probability of default (0-1)
- `risk_level` — classification (LOW, MEDIUM, HIGH)
- `model_version` — version identifier

Additional requirements:
- Model pipeline loaded once at application startup (not per-request)
- Sensitive data redaction in API logs (income, loan amount, interest rate, age are masked)
- SHA-256 feature schema validation to detect model/data drift at inference time
- Probability validation (finite values in [0, 1])
- Risk level classification uses configurable thresholds (`RISK_LOW_THRESHOLD`, `RISK_MEDIUM_THRESHOLD`)

### 4. Streamlit Frontend

Simple form to enter borrower characteristics and display the prediction result.

**Input Form**
- Fields for all borrower features matching the API schema
- Basic input validation
- "Unknown" checkboxes for optional fields (employment length, interest rate, credit history length)

**Prediction Result**
- Display predicted default probability
- Show risk classification (LOW, MEDIUM, HIGH) with color-coded badges
- Show model version used
- Display accumulation of predictions in a styled table with progress bars
- Show summary metrics (counts of HIGH, MEDIUM, LOW risk predictions)
- Include disclaimer noting post-underwriting features

### 5. Packaging and Deployment

- Pytest tests for API endpoints and model behavior
- Shared test fixtures (`conftest.py`) for API client and training data
- Documentation for setup and running the application

## Project Structure

```
python-loan-default-prediction-ml/
├── data/
│   └── dataset              # ARFF format credit risk dataset
├── notebooks/
│   └── exploration.ipynb
├── src/
│   ├── config.py            # Central configuration (loads from .env)
│   ├── data/
│   │   ├── __init__.py
│   │   ├── load_data.py     # ARFF loading, train/test split
│   │   └── validation.py    # Dataset validation (schema, ranges, duplicates)
│   ├── features/
│   │   ├── __init__.py
│   │   └── preprocessing.py # Separate pipelines for LR (with scaling) and XGBoost (without)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train.py         # Trains LR, XGBoost; selects best by validation ROC-AUC
│   │   └── evaluate.py      # Metrics, calibration, threshold analysis, prevalence adjustment
│   └── api/
│       ├── __init__.py
│       ├── main.py          # FastAPI endpoints with sensitive data redaction
│       ├── schemas.py       # Pydantic request/response models
│       └── dependencies.py  # ModelPipeline with SHA-256 feature schema validation
├── artifacts/
│   ├── pipeline.joblib      # Serialized preprocessing + model pipeline
│   └── metadata.json        # Model version, features, metrics, calibration status
├── frontend/
│   └── app.py               # Streamlit application
├── tests/
│   ├── conftest.py          # Shared fixtures (api_client, train_val_data)
│   ├── test_data.py
│   ├── test_preprocessing.py
│   ├── test_model.py
│   └── test_api.py
├── docs/
│   ├── project_prompt.md
│   └── checklist.md
├── .env.example
├── requirements.txt
└── README.md
```

## Development Phases

1. **Dataset Exploration** — Load data, perform EDA, understand preprocessing needs
2. **Data Validation** — Build validation module for schema, ranges, and duplicates
3. **Model Development** — Train baseline and XGBoost, evaluate, save pipeline
4. **FastAPI Development** — Implement endpoints, request/response schemas
5. **Frontend Development** — Build form for borrower input and display predictions
6. **Packaging and Deployment** — Test, document

## Key Design Principles

- Model training and serving are separate processes
- Save the full pipeline (preprocessing + model) as a single artifact
- Frontend communicates only with the API — no direct model access
- Keep the API minimal and focused
- Logging and error handling from the start