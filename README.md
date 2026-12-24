# Loan Default Prediction

End-to-end ML application that predicts loan default risk using an XGBoost model (compared against a Logistic Regression baseline), served via FastAPI with an interactive Streamlit frontend.

<div align="center">
  <img src="docs/screenshot/screenshot.png">
</div>

<div align="center">
  <img src="docs/screenshot/screenshot1.png">
</div>

## Technology Stack

- **Python** — Data processing, feature engineering, model development
- **XGBoost** — Primary classification model
- **Logistic Regression** — Baseline model
- **FastAPI** — REST API for model serving
- **Streamlit** — Interactive frontend
- **python-dotenv** — Environment variable management

## Project Structure

```
python-loan-default-prediction-ml/
├── data/                    # Dataset files
│   └── dataset              # ARFF format credit risk dataset
├── notebooks/               # Jupyter notebooks for exploration
│   └── exploration.ipynb
├── src/
│   ├── config.py            # Central configuration (loads from .env)
│   ├── data/                # Data loading and validation
│   │   ├── __init__.py
│   │   ├── load_data.py
│   │   └── validation.py    # Dataset validation (schema, ranges, duplicates)
│   ├── features/            # Feature engineering
│   │   ├── __init__.py
│   │   └── preprocessing.py # Separate pipelines for LR (with scaling) and XGBoost (without)
│   ├── models/              # Model training & evaluation
│   │   ├── __init__.py
│   │   ├── train.py         # Trains LR, XGBoost; selects best by validation ROC-AUC
│   │   └── evaluate.py      # Metrics, calibration, threshold analysis, prevalence adjustment
│   └── api/                 # FastAPI backend
│       ├── __init__.py
│       ├── main.py          # API endpoints with sensitive data redaction in logs
│       ├── schemas.py       # Pydantic request/response models with validation
│       └── dependencies.py  # ModelPipeline with SHA-256 feature schema validation
├── artifacts/               # Saved model artifacts
│   ├── pipeline.joblib
│   └── metadata.json
├── frontend/                # Streamlit application
│   └── app.py
├── tests/                   # Unit tests
│   ├── conftest.py          # Shared fixtures (api_client, train_val_data)
│   ├── test_data.py
│   ├── test_preprocessing.py
│   ├── test_model.py
│   └── test_api.py
├── docs/                    # Project documentation
│   ├── project_prompt.md
│   └── checklist.md
├── .env.example             # Environment variables template
├── requirements.txt
├── requirements-dev.txt     # Development dependencies (Jupyter, etc.)
├── pyproject.toml           # Package configuration for editable install
└── README.md
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd python-loan-default-prediction-ml
```

2. Create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

For development (Jupyter notebooks, etc.):
```bash
pip install -r requirements-dev.txt
```

4. Install the package in development mode (enables `from src...` imports):
```bash
pip install -e .
```

4. Configure environment variables (optional):
```bash
cp .env.example .env
```

Edit `.env` to customize any settings. All variables have sensible defaults if `.env` is missing or a variable is not set.

## Environment Configuration

The application uses a `.env` file for configuration via `python-dotenv`. Copy `.env.example` to `.env` and modify as needed.

### Available Variables

| Variable | Default | Description |
|---|---|---|
| `API_HOST` | `0.0.0.0` | Host address for the FastAPI server |
| `API_PORT` | `8000` | Port number for the FastAPI server |
| `ARTIFACTS_DIR` | `artifacts` | Directory path for saved model artifacts |
| `RISK_LOW_THRESHOLD` | `0.2` | Probability threshold below which risk is classified as LOW |
| `RISK_MEDIUM_THRESHOLD` | `0.5` | Probability threshold below which risk is classified as MEDIUM (above = HIGH) |
| `MAX_BATCH_SIZE` | `100` | Maximum number of borrowers allowed in a batch prediction request |
| `TRAIN_RATIO` | `0.7` | Proportion of data used for training |
| `VAL_RATIO` | `0.15` | Proportion of data used for validation |
| `TEST_RATIO` | `0.15` | Proportion of data used for testing |
| `MODEL_VERSION` | `1.0.0` | Version identifier for the model |
| `TARGET_PREVALENCE` | — | Target default rate for prevalence adjustment (uses Bayes' theorem to recalibrate probabilities). Leave unset to disable. |

## Training the Model

```bash
python src/models/train.py
```

This will:
- Load and explore the dataset
- Split data according to `TRAIN_RATIO`, `VAL_RATIO`, `TEST_RATIO` from `.env`
- Train Logistic Regression (with scaling) and XGBoost (without scaling) using separate preprocessing pipelines
- Evaluate both models using ROC-AUC, PR-AUC, Precision, Recall, F1-score, Brier Score, Log Loss, and Confusion Matrix
- Perform threshold analysis to find the F1-optimal classification threshold
- Evaluate calibration and optionally apply prevalence adjustment via `TARGET_PREVALENCE` (uses Bayes' theorem to recalibrate probabilities)
- Select the best model by validation ROC-AUC and evaluate on the test set
- Save the best model pipeline to `artifacts/pipeline.joblib`
- Save model metadata to `artifacts/metadata.json`

## Running the API

```bash
uvicorn src.api.main:app --host ${API_HOST} --port ${API_PORT} --reload
```

Or simply:
```bash
python -m uvicorn src.api.main:app
```

The API reads `API_HOST` and `API_PORT` from the `.env` file.

API Endpoints:
- `GET /health` — Health check (liveness); returns `{"status": "healthy"}`
- `GET /ready` — Readiness check; returns model loading state: `"ready"`, `"partially ready"`, or `"not ready"`
- `GET /model/info` — Model metadata and version
- `POST /predict` — Single borrower prediction; `loan_percent_income` is computed server-side as `loan_amnt / person_income`
- `POST /predict/batch` — Batch predictions (max `MAX_BATCH_SIZE` borrowers)

## Running the Notebook

```bash
jupyter lab notebooks/exploration.ipynb
```

Run the first cell to set up `sys.path` before executing the rest.

## Running the Frontend

```bash
streamlit run frontend/app.py
```

Opens an interactive loan risk simulator at `http://localhost:8501`.

## Running Tests

```bash
pytest tests/ -v
```

Tests cover data loading, preprocessing, model training/evaluation, API endpoints, and schema validation. Shared fixtures in `tests/conftest.py` provide an API client and training data for all test modules.

## API Request Schema

```json
{
  "person_age": 30,
  "person_income": 50000,
  "person_home_ownership": "RENT",
  "person_emp_length": 5,
  "loan_intent": "PERSONAL",
  "loan_grade": "B",
  "loan_amnt": 10000,
  "loan_int_rate": 12.0,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 3
}
```

| Field | Required | Constraints |
|---|---|---|
| `person_age` | Yes | Integer, 18–100 |
| `person_income` | Yes | Float, > 0 |
| `person_home_ownership` | Yes | One of: `RENT`, `OWN`, `MORTGAGE`, `OTHER` |
| `person_emp_length` | **No** | Float, ≥ 0, cannot exceed `age - 18` |
| `loan_intent` | Yes | One of: `DEBTCONSOLIDATION`, `EDUCATION`, `HOMEIMPROVEMENT`, `MEDICAL`, `PERSONAL`, `VENTURE` |
| `loan_grade` | Yes | One of: `A`–`G` |
| `loan_amnt` | Yes | Float, > 0 |
| `loan_int_rate` | **No** | Float, 0–50 |
| `cb_person_default_on_file` | Yes | One of: `Y`, `N` |
| `cb_person_cred_hist_length` | **No** | Integer, ≥ 0, cannot exceed `age` |

Note: `loan_percent_income` is computed server-side as `loan_amnt / person_income` and should not be included in the request.

## API Response Schema

```json
{
  "default_probability": 0.15,
  "risk_level": "LOW",
  "model_version": "1.0.0"
}
```

## Prediction Objective

This model performs **post-underwriting** default prediction. It estimates the probability that an approved loan will default, using features assigned during the underwriting process (`loan_grade`, `loan_int_rate`).

For **pre-approval** risk prediction (before underwriting), these features would not be available, and a different model would be needed. This distinction is acknowledged in the frontend disclaimer.

## Risk Level Classification

Risk bands are distinct from the model's classification threshold:

- The model uses **0.5** as its classification threshold for computing metrics (ROC-AUC, F1-score).
- Risk bands use thresholds configured via `RISK_LOW_THRESHOLD` and `RISK_MEDIUM_THRESHOLD` in `.env`, which serve a different purpose (categorizing risk for display/decision-making).
- These thresholds should be tuned based on business objectives and the relative costs of false positives vs false negatives.

- **LOW**: default probability < `RISK_LOW_THRESHOLD` (default: 0.2)
- **MEDIUM**: `RISK_LOW_THRESHOLD` <= default probability < `RISK_MEDIUM_THRESHOLD` (default: 0.5)
- **HIGH**: default probability >= `RISK_MEDIUM_THRESHOLD` (default: 0.5)

## Assumptions and Limitations

- Model trained on synthetic OpenML Credit Risk dataset
- Predictions are probabilistic estimates, not guarantees
- Calibration applied to improve probability estimates
- Prevalence adjustment (via `TARGET_PREVALENCE`) assumes prior probability shift — that the class-conditional feature distributions remain stable between training and target populations
- The model uses **post-underwriting** features (`loan_grade`, `loan_int_rate`); these are not available for pre-approval prediction
- `loan_percent_income` is a derived feature computed as `loan_amnt / person_income`
- Configuration is loaded at startup; changes to `.env` require restarting the application
- API logs redact sensitive financial values (income, loan amount, interest rate, age)
- Model pipeline includes SHA-256 feature schema validation to detect data drift at inference time

## Dataset

- Dataset can be found [here](https://www.openml.org/search?id=43454&type=data&sort=runs&status=active)  
- Move dataset file to `data/` folder