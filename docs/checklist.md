# Implementation Checklist: Loan Default Prediction

## Phase 1 — Project Setup
- [ ] Create project directory `python-loan-default-prediction-ml/`
- [ ] Create subdirectories: `data/`, `notebooks/`, `src/`, `src/data/`, `src/features/`, `src/models/`, `src/api/`, `artifacts/`, `frontend/`, `tests/`
- [ ] Add `.gitkeep` to `data/`
- [ ] Create `requirements.txt` with all dependencies
- [ ] Create `README.md` with project overview and setup instructions

## Phase 2 — Dataset Exploration

- [ ] Create `notebooks/exploration.ipynb`
- [ ] Load dataset and inspect shape, columns, data types
- [ ] Analyze missing values, target distribution, feature distributions
- [ ] Investigate data leakage and document preprocessing strategy

## Phase 3 — Data Loading Module

- [ ] Create `src/data/__init__.py`
- [ ] Create `src/data/load_data.py`
- [ ] Implement function to load dataset from file or URL
- [ ] Implement function to split into train/test sets
- [ ] Add basic unit tests in `tests/test_data.py`

## Phase 3.5 — Data Validation Module

- [ ] Create `src/data/validation.py`
- [ ] Validate dataset schema (expected columns, types, ranges)
- [ ] Detect missing values in target column
- [ ] Detect invalid target classes
- [ ] Detect duplicate rows
- [ ] Validate categorical value ranges
- [ ] Validate numerical ranges (age 18-100, positive income, positive loan amount)
- [ ] Return critical errors and warnings as tuple

## Phase 4 — Preprocessing Module

- [ ] Create `src/features/__init__.py`
- [ ] Create `src/features/preprocessing.py`
- [ ] Build preprocessing pipeline with ColumnTransformer
- [ ] Handle categorical features (one-hot encoding or ordinal encoding)
- [ ] Handle missing values (imputation for numerical and categorical)
- [ ] Scale numerical features if needed
- [ ] Ensure pipeline is reversible and consistent between training and inference
- [ ] Add unit tests in `tests/test_preprocessing.py`
- [ ] Implement separate preprocessing pipelines for LR (with StandardScaler) and XGBoost (without scaling)

## Phase 5 — Baseline Model

- [ ] Create `src/models/__init__.py`
- [ ] Create `src/models/train.py`
- [ ] Implement Logistic Regression training function with balanced class weights
- [ ] Apply preprocessing pipeline before training
- [ ] Add unit tests in `tests/test_model.py`

## Phase 6 — XGBoost Model

- [ ] Implement XGBoost training function in `src/models/train.py`
- [ ] Apply preprocessing pipeline before training
- [ ] Implement evaluation function in `src/models/evaluate.py`
- [ ] Calculate metrics: ROC-AUC, Precision, Recall, F1-score, PR-AUC, Confusion Matrix
- [ ] Compare XGBoost vs Logistic Regression
- [ ] Tune XGBoost hyperparameters if needed (grid search or random search)
- [ ] Evaluate calibration of predicted probabilities (reliability diagram, Brier score)
- [ ] Apply calibration if probabilities are poorly calibrated (`CalibratedClassifierCV`)
- [ ] Add unit tests for evaluation function
- [ ] Add Log Loss to evaluation metrics
- [ ] Perform threshold analysis across different classification thresholds
- [ ] Implement prevalence adjustment via `TARGET_PREVALENCE` (Bayes' theorem)
- [ ] Separate preprocessing pipelines for LR (with StandardScaler) and XGBoost (without scaling)

## Phase 7 — Save Artifacts

- [ ] Serialize the full pipeline (preprocessing + model) using joblib
- [ ] Save as `artifacts/pipeline.joblib`
- [ ] Create `artifacts/metadata.json` with:
  - Model version
  - Features used
  - Training date
  - Performance metrics
  - Calibration status
- [ ] Add unit test to verify artifact loads correctly

## Phase 8 — API Schemas

- [ ] Create `src/api/__init__.py`
- [ ] Create `src/api/schemas.py`
- [ ] Define Pydantic request model with all borrower features
- [ ] Define Pydantic response model (default_probability, risk_level, model_version)
- [ ] Define risk level classification logic (e.g., LOW < 0.2, MEDIUM < 0.5, HIGH >= 0.5)
- [ ] Add unit tests for schema validation
- [ ] Add cross-field business rule validation (employment length vs age, credit history vs age)
- [ ] Add BatchRequest schema with MAX_BATCH_SIZE limit

## Phase 9 — API Dependencies

- [ ] Create `src/api/dependencies.py`
- [ ] Implement function to load pipeline artifact on startup
- [ ] Implement function to run inference with loaded pipeline
- [ ] Handle errors gracefully (invalid input, model loading failures)
- [ ] Implement SHA-256 feature schema validation to detect model/data drift
- [ ] Implement probability validation (finite values in [0, 1])

## Phase 10 — API Endpoints

- [ ] Create `src/api/main.py`
- [ ] Implement FastAPI app with lifespan for model loading
- [ ] Implement `GET /health` — return API status (`{"status": "healthy"}`)
- [ ] Implement `GET /ready` — return model loading state (`"ready"`, `"partially ready"`, `"not ready"`)
- [ ] Implement `GET /model/info` — return metadata from `artifacts/metadata.json`
- [ ] Implement `POST /predict` — accept borrower data, return prediction
- [ ] Implement `POST /predict/batch` — accept multiple borrower configurations, return batch predictions
- [ ] Add request validation via Pydantic schemas
- [ ] Add logging for requests and predictions
- [ ] Add error handling with appropriate HTTP status codes
- [ ] Add API tests in `tests/test_api.py` using pytest and httpx
- [ ] Add sensitive data redaction in API logs (income, loan amount, interest rate, age masked)
- [ ] Compute `loan_percent_income` server-side as `loan_amnt / person_income`

## Phase 11 — Frontend Setup

- [ ] Create `frontend/app.py`
- [ ] Set up Streamlit app with title and description
- [ ] Configure sidebar for controls (API URL, health indicators, model info)
- [ ] Add styling for better UX

## Phase 12 — Frontend: Manual Entry

- [ ] Create form inputs for all borrower features:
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
- [ ] Add input validation (min/max values, required fields)
- [ ] Add "Unknown" checkboxes for optional fields (employment length, interest rate, credit history length)
- [ ] Implement client-side validation mirroring API business rules

## Phase 13 — Frontend: Prediction

- [ ] Add "Predict" button
- [ ] On click, send POST request to `/predict` endpoint
- [ ] Display prediction results:
  - Predicted default probability (large number with percentage)
  - Risk level badge (color-coded: green/amber/red)
  - Model version
- [ ] Handle API errors gracefully (show error message)
- [ ] Accumulate predictions in session state with styled table and progress bars
- [ ] Show summary metrics (counts of HIGH, MEDIUM, LOW risk predictions)
- [ ] Include disclaimer noting post-underwriting features

## Phase 14 — Testing

- [ ] Run all tests: `pytest tests/`
- [ ] Ensure test coverage for:
  - Data loading (`tests/test_data.py`)
  - Preprocessing (`tests/test_preprocessing.py`)
  - Model training and evaluation (`tests/test_model.py`)
  - API endpoints (`tests/test_api.py`)
  - Schema validation
- [ ] Fix any failing tests
- [ ] Create shared test fixtures in `tests/conftest.py` (api_client, train_val_data)

## Phase 15 — Documentation

- [ ] Complete `README.md` with:
  - Project overview
  - Technology stack
  - Installation instructions
  - How to run the API
  - How to run the frontend
  - Project structure
  - API documentation
- [ ] Add inline code comments where needed
- [ ] Document assumptions and limitations
- [ ] Document `loan_percent_income` as a derived feature

## Phase 16 — Final Review

- [ ] Verify end-to-end flow: train model → start API → run frontend → make prediction
- [ ] Test with a sample borrower
- [ ] Verify error handling (invalid input, missing fields)
- [ ] Ensure all artifacts are saved correctly
- [ ] Confirm reproducibility (can retrain model from scratch)