# Implementation Checklist: Loan Default Prediction

## Phase 1 — Project Setup
- [x] Create project directory `python-loan-default-prediction-ml/`
- [x] Create subdirectories: `data/`, `notebooks/`, `src/`, `src/data/`, `src/features/`, `src/models/`, `src/api/`, `artifacts/`, `frontend/`, `tests/`
- [x] Add `.gitkeep` to `data/`
- [x] Create `requirements.txt` with all dependencies
- [x] Create `README.md` with project overview and setup instructions

## Phase 2 — Dataset Exploration

- [x] Create `notebooks/exploration.ipynb`
- [x] Load dataset and inspect shape, columns, data types
- [x] Analyze missing values, target distribution, feature distributions
- [x] Investigate data leakage and document preprocessing strategy

## Phase 3 — Data Loading Module

- [x] Create `src/data/__init__.py`
- [x] Create `src/data/load_data.py`
- [x] Implement function to load dataset from file or URL
- [x] Implement function to split into train/test sets
- [x] Add basic unit tests in `tests/test_data.py`

## Phase 3.5 — Data Validation Module

- [x] Create `src/data/validation.py`
- [x] Validate dataset schema (expected columns, types, ranges)
- [x] Detect missing values in target column
- [x] Detect invalid target classes
- [x] Detect duplicate rows
- [x] Validate categorical value ranges
- [x] Validate numerical ranges (age 18-100, positive income, positive loan amount)
- [x] Return critical errors and warnings as tuple

## Phase 4 — Preprocessing Module

- [x] Create `src/features/__init__.py`
- [x] Create `src/features/preprocessing.py`
- [x] Build preprocessing pipeline with ColumnTransformer
- [x] Handle categorical features (one-hot encoding or ordinal encoding)
- [x] Handle missing values (imputation for numerical and categorical)
- [x] Scale numerical features if needed
- [x] Ensure pipeline is reversible and consistent between training and inference
- [x] Add unit tests in `tests/test_preprocessing.py`
- [x] Implement separate preprocessing pipelines for LR (with StandardScaler) and XGBoost (without scaling)

## Phase 5 — Baseline Model

- [x] Create `src/models/__init__.py`
- [x] Create `src/models/train.py`
- [x] Implement Logistic Regression training function with balanced class weights
- [x] Apply preprocessing pipeline before training
- [x] Add unit tests in `tests/test_model.py`

## Phase 6 — XGBoost Model

- [x] Implement XGBoost training function in `src/models/train.py`
- [x] Apply preprocessing pipeline before training
- [x] Implement evaluation function in `src/models/evaluate.py`
- [x] Calculate metrics: ROC-AUC, Precision, Recall, F1-score, PR-AUC, Confusion Matrix
- [x] Compare XGBoost vs Logistic Regression
- [x] Tune XGBoost hyperparameters if needed (grid search or random search)
- [x] Evaluate calibration of predicted probabilities (reliability diagram, Brier score)
- [x] Apply calibration if probabilities are poorly calibrated (`CalibratedClassifierCV`)
- [x] Add unit tests for evaluation function
- [x] Add Log Loss to evaluation metrics
- [x] Perform threshold analysis across different classification thresholds
- [x] Implement prevalence adjustment via `TARGET_PREVALENCE` (Bayes' theorem)
- [x] Separate preprocessing pipelines for LR (with StandardScaler) and XGBoost (without scaling)

## Phase 7 — Save Artifacts

- [x] Serialize the full pipeline (preprocessing + model) using joblib
- [x] Save as `artifacts/pipeline.joblib`
- [x] Create `artifacts/metadata.json` with:
  - Model version
  - Features used
  - Training date
  - Performance metrics
  - Calibration status
- [x] Add unit test to verify artifact loads correctly

## Phase 8 — API Schemas

- [x] Create `src/api/__init__.py`
- [x] Create `src/api/schemas.py`
- [x] Define Pydantic request model with all borrower features
- [x] Define Pydantic response model (default_probability, risk_level, model_version)
- [x] Define risk level classification logic (e.g., LOW < 0.2, MEDIUM < 0.5, HIGH >= 0.5)
- [x] Add unit tests for schema validation
- [x] Add cross-field business rule validation (employment length vs age, credit history vs age)
- [x] Add BatchRequest schema with MAX_BATCH_SIZE limit

## Phase 9 — API Dependencies

- [x] Create `src/api/dependencies.py`
- [x] Implement function to load pipeline artifact on startup
- [x] Implement function to run inference with loaded pipeline
- [x] Handle errors gracefully (invalid input, model loading failures)
- [x] Implement SHA-256 feature schema validation to detect model/data drift
- [x] Implement probability validation (finite values in [0, 1])

## Phase 10 — API Endpoints

- [x] Create `src/api/main.py`
- [x] Implement FastAPI app with lifespan for model loading
- [x] Implement `GET /health` — return API status (`{"status": "healthy"}`)
- [x] Implement `GET /ready` — return model loading state (`"ready"`, `"partially ready"`, `"not ready"`)
- [x] Implement `GET /model/info` — return metadata from `artifacts/metadata.json`
- [x] Implement `POST /predict` — accept borrower data, return prediction
- [x] Implement `POST /predict/batch` — accept multiple borrower configurations, return batch predictions
- [x] Add request validation via Pydantic schemas
- [x] Add logging for requests and predictions
- [x] Add error handling with appropriate HTTP status codes
- [x] Add API tests in `tests/test_api.py` using pytest and httpx
- [x] Add sensitive data redaction in API logs (income, loan amount, interest rate, age masked)
- [x] Compute `loan_percent_income` server-side as `loan_amnt / person_income`

## Phase 11 — Frontend Setup

- [x] Create `frontend/app.py`
- [x] Set up Streamlit app with title and description
- [x] Configure sidebar for controls (API URL, health indicators, model info)
- [x] Add styling for better UX

## Phase 12 — Frontend: Manual Entry

- [x] Create form inputs for all borrower features:
  - Age (number input)
  - Annual income (number input)
  - Employment years (number input)
  - Loan amount (number input)
  - Interest rate (number input)
  - Credit history years (number input)
  - Home ownership (select: Rent, Own, Mortgage, Other)
  - Loan grade (select: A, B, C, D, E, F, G)
  - Loan purpose (select: DEBTCONSOLIDATION, EDUCATION, HOMEIMPROVEMENT, MEDICAL, PERSONAL, VENTURE)
  - Previous default (select: Yes, No)
- [x] Add input validation (min/max values, required fields)
- [x] Add "Unknown" checkboxes for optional fields (employment length, interest rate, credit history length)
- [x] Implement client-side validation mirroring API business rules

## Phase 13 — Frontend: Prediction

- [x] Add "Predict" button
- [x] On click, send POST request to `/predict` endpoint
- [x] Display prediction results:
  - Predicted default probability (large number with percentage)
  - Risk level badge (color-coded: green/amber/red)
  - Model version
- [x] Handle API errors gracefully (show error message)
- [x] Accumulate predictions in session state with styled table and progress bars
- [x] Show summary metrics (counts of HIGH, MEDIUM, LOW risk predictions)
- [x] Include disclaimer noting post-underwriting features

## Phase 14 — Testing

- [x] Run all tests: `pytest tests/`
- [x] Ensure test coverage for:
  - Data loading (`tests/test_data.py`)
  - Preprocessing (`tests/test_preprocessing.py`)
  - Model training and evaluation (`tests/test_model.py`)
  - API endpoints (`tests/test_api.py`)
  - Schema validation
- [x] Fix any failing tests
- [x] Create shared test fixtures in `tests/conftest.py` (api_client, train_val_data)

## Phase 15 — Documentation

- [x] Complete `README.md` with:
  - Project overview
  - Technology stack
  - Installation instructions
  - How to run the API
  - How to run the frontend
  - Project structure
  - API documentation
- [x] Add inline code comments where needed
- [x] Document assumptions and limitations
- [x] Document `loan_percent_income` as a derived feature

## Phase 16 — Final Review

- [x] Verify end-to-end flow: train model → start API → run frontend → make prediction
- [x] Test with a sample borrower
- [x] Verify error handling (invalid input, missing fields)
- [x] Ensure all artifacts are saved correctly
- [x] Confirm reproducibility (can retrain model from scratch)