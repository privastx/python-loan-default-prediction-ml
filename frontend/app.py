"""Loan Default Prediction - Streamlit frontend."""

import math
import requests
import pandas as pd
import streamlit as st

#===========
# PAGE CONFIGURATION
#===========

st.set_page_config(
    page_title="Loan Default Prediction",
    page_icon="🏦",
    layout="wide",
)

#===========
# CONFIGURATION
#===========

HOME_OWNERSHIP_OPTIONS = ["RENT", "OWN", "MORTGAGE", "OTHER"]
LOAN_INTENT_OPTIONS = [
    "DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT",
    "MEDICAL", "PERSONAL", "VENTURE",
]
LOAN_GRADE_OPTIONS = ["A", "B", "C", "D", "E", "F", "G"]
DEFAULT_OPTIONS = ["Y", "N"]
VALID_RISK_LEVELS = {"LOW", "MEDIUM", "HIGH"}

#===========
# DEFAULT VALUES
#===========

DEFAULTS = {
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

#===========
# SESSION STATE
#===========

def init_session_state():
    if "predictions" not in st.session_state:
        st.session_state.predictions = []
    if "api_url" not in st.session_state:
        st.session_state.api_url = "http://localhost:8000"


#===========
# API FUNCTIONS
#===========

def predict_single(borrower: dict, api_url: str) -> tuple[dict | None, str]:
    """Send borrower data to the FastAPI backend.

    Returns:
        Tuple of (result dict or None, error message or empty string).
    """
    try:
        response = requests.post(
            f"{api_url}/predict",
            json=borrower,
            timeout=30,
        )
        response.raise_for_status()
        result = response.json()
        probability = float(result["default_probability"])
        risk_level = str(result["risk_level"])
        model_version = str(result.get("model_version", "Unknown"))

        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Invalid default probability.")

        if risk_level.upper() not in VALID_RISK_LEVELS:
            raise ValueError(f"Invalid risk level returned by API: {risk_level}")

        return {
            "default_probability": probability,
            "risk_level": risk_level,
            "model_version": model_version,
        }, ""
    except requests.exceptions.RequestException as e:
        return None, str(e)
    except (ValueError, KeyError, TypeError) as e:
        return None, str(e)


def check_api_health(api_url: str) -> bool:
    """Check whether FastAPI is available."""
    try:
        response = requests.get(f"{api_url}/health", timeout=5)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def check_api_ready(api_url: str) -> bool:
    """Check whether the model is loaded and ready."""
    try:
        response = requests.get(f"{api_url}/ready", timeout=5)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def fetch_model_info(api_url: str) -> dict | None:
    """Fetch model info from the API."""
    try:
        response = requests.get(f"{api_url}/model/info", timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException:
        return None


#===========
# VALIDATION
#===========

def validate_borrower(borrower: dict) -> list:
    """Validate borrower input fields. Returns list of error strings."""
    errors = []

    # Validate categorical values
    if borrower.get("person_home_ownership") not in HOME_OWNERSHIP_OPTIONS:
        errors.append("Invalid home ownership value.")

    if borrower.get("loan_intent") not in LOAN_INTENT_OPTIONS:
        errors.append("Invalid loan intent.")

    if borrower.get("loan_grade") not in LOAN_GRADE_OPTIONS:
        errors.append("Invalid loan grade.")

    if borrower.get("cb_person_default_on_file") not in DEFAULT_OPTIONS:
        errors.append("Invalid previous default value.")

    try:
        age = float(borrower["person_age"])
        income = float(borrower["person_income"])
        loan_amount = float(borrower["loan_amnt"])

        if not 18 <= age <= 100:
            errors.append("Age must be between 18 and 100.")
        if income <= 0:
            errors.append("Income must be greater than zero.")
        if loan_amount <= 0:
            errors.append("Loan amount must be greater than zero.")

        if borrower.get("loan_int_rate") is not None:
            interest_rate = float(borrower["loan_int_rate"])
            if not 0 <= interest_rate <= 50:
                errors.append("Interest rate must be between 0 and 50.")

        if borrower.get("person_emp_length") is not None:
            employment = float(borrower["person_emp_length"])
            if employment < 0:
                errors.append("Employment length cannot be negative.")
            if employment > age - 18:
                errors.append("Employment length cannot exceed borrower's age minus 18.")

        if borrower.get("cb_person_cred_hist_length") is not None:
            credit_history = float(borrower["cb_person_cred_hist_length"])
            if credit_history < 0:
                errors.append("Credit history cannot be negative.")
            if credit_history > age:
                errors.append("Credit history cannot exceed borrower's age.")

    except (ValueError, TypeError):
        errors.append("One or more numeric fields contain invalid values.")
    return errors


#===========
# MAIN APPLICATION
#===========

def render_app():
    #--------
    # SIDEBAR
    #--------
    with st.sidebar:
        st.header("⚙️ Settings")
        api_url = st.text_input(
            "API URL",
            value=st.session_state.api_url,
        ).rstrip("/")
        
        if not api_url:
            st.error("Please provide a valid API URL.")
            st.stop()
        
        st.session_state.api_url = api_url

        healthy = check_api_health(api_url)
        ready = check_api_ready(api_url)

        if healthy:
            st.success("API Connected")
        else:
            st.warning("API Not Connected")
            st.code("uvicorn src.api.main:app --port 8000 --reload")

        if ready:
            st.success("Model Ready")
        else:
            st.warning("Model Not Ready")

        model_info = fetch_model_info(api_url)
        if model_info:
            st.info(f"Model: {model_info.get('model_name', 'Unknown')}")
            st.info(f"Version: {model_info.get('model_version', 'Unknown')}")

    #--------
    # HEADER
    #--------
    st.title("🏦 Loan Default Prediction")
    st.caption("Fill in borrower details and click Predict to add a row to the results table.")

    #--------
    # INPUT FORM
    #--------
    st.subheader("Borrower Details")

    with st.form("predict_form"):
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=DEFAULTS["person_age"],
            )
            income = st.number_input(
                "Annual Income ($)",
                min_value=1,
                value=DEFAULTS["person_income"],
            )
            unknown_emp = st.checkbox("Employment length unknown", key="unknown_emp")
            emp_length = None if unknown_emp else st.number_input(
                "Employment Length (years)",
                min_value=0.0,
                value=float(DEFAULTS["person_emp_length"]),
                disabled=unknown_emp,
                help="Enter 0 if employment length is zero",
            )
            loan_amnt = st.number_input(
                "Loan Amount ($)",
                min_value=1,
                value=DEFAULTS["loan_amnt"],
            )
            unknown_rate = st.checkbox("Interest rate unknown", key="unknown_rate")
            loan_int_rate = None if unknown_rate else st.number_input(
                "Interest Rate (%)",
                min_value=0.0,
                max_value=50.0,
                value=DEFAULTS["loan_int_rate"],
                format="%.1f",
                disabled=unknown_rate,
                help="Leave blank if unknown",
            )

        with col2:
            home_ownership = st.selectbox(
                "Home Ownership",
                options=HOME_OWNERSHIP_OPTIONS,
                index=HOME_OWNERSHIP_OPTIONS.index(DEFAULTS["person_home_ownership"]),
            )
            loan_intent = st.selectbox(
                "Loan Intent",
                options=LOAN_INTENT_OPTIONS,
                index=LOAN_INTENT_OPTIONS.index(DEFAULTS["loan_intent"]),
            )
            loan_grade = st.selectbox(
                "Loan Grade",
                options=LOAN_GRADE_OPTIONS,
                index=LOAN_GRADE_OPTIONS.index(DEFAULTS["loan_grade"]),
            )
            cb_default = st.selectbox(
                "Previous Default on File",
                options=DEFAULT_OPTIONS,
                index=DEFAULT_OPTIONS.index(DEFAULTS["cb_person_default_on_file"]),
            )
            unknown_credit = st.checkbox("Credit history length unknown", key="unknown_credit")
            cred_hist = None if unknown_credit else st.number_input(
                "Credit History Length (years)",
                min_value=0,
                value=DEFAULTS["cb_person_cred_hist_length"],
                disabled=unknown_credit,
                help="Leave blank if unknown",
            )

        submitted = st.form_submit_button("⚡ Predict", type="primary")

    #--------
    # HANDLE PREDICTION
    #--------
    if submitted:
        borrower = {
            "person_age": age,
            "person_income": income,
            "person_home_ownership": home_ownership,
            "person_emp_length": emp_length,
            "loan_intent": loan_intent,
            "loan_grade": loan_grade,
            "loan_amnt": loan_amnt,
            "loan_int_rate": loan_int_rate,
            "cb_person_default_on_file": cb_default,
            "cb_person_cred_hist_length": cred_hist,
        }

        errors = validate_borrower(borrower)
        if errors:
            for err in errors:
                st.error(err)
        else:
            with st.spinner("Calculating..."):
                result, error_msg = predict_single(borrower, api_url)
                if result is None:
                    if "Failed" in error_msg or "Connection" in error_msg or "refused" in error_msg.lower():
                        st.error(f"API request failed: {error_msg}")
                        st.info("Make sure the API is running: `uvicorn src.api.main:app --port 8000 --reload`")
                    else:
                        st.error(f"Invalid API response: {error_msg}")
                else:
                    prob = result["default_probability"]
                    risk = result["risk_level"]
                    version = result.get("model_version", "Unknown")

                    st.session_state.predictions.append({
                        "Age": age,
                        "Income ($)": income,
                        "Home Ownership": home_ownership,
                        "Emp. Years": emp_length,
                        "Loan Intent": loan_intent,
                        "Grade": loan_grade,
                        "Loan ($)": loan_amnt,
                        "Rate (%)": loan_int_rate,
                        "Previous Default": cb_default,
                        "Credit History": cred_hist,
                        "Default Probability": prob,
                        "Risk Level": risk,
                        "Model Version": version,
                    })

                    st.success(
                        f"Prediction added — Risk: {risk}, "
                        f"Probability: {prob:.1%}"
                    )
                    st.rerun()

    #--------
    # SUMMARY METRICS
    #--------
    predictions = st.session_state.predictions

    if predictions:
        st.divider()
        st.subheader("Results")

        high_risk = sum(1 for r in predictions if str(r["Risk Level"]).upper() == "HIGH")
        medium_risk = sum(1 for r in predictions if str(r["Risk Level"]).upper() == "MEDIUM")
        low_risk = sum(1 for r in predictions if str(r["Risk Level"]).upper() == "LOW")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Predictions", len(predictions))
        col2.metric("High Risk", high_risk)
        col3.metric("Medium Risk", medium_risk)
        col4.metric("Low Risk", low_risk)

        #--------
        # RESULTS TABLE
        #--------
        st.dataframe(
            pd.DataFrame(predictions),
            width="stretch",
            hide_index=True,
            column_config={
                "Default Probability": st.column_config.ProgressColumn(
                    "Default Probability",
                    help="Probability of default",
                    min_value=0.0,
                    max_value=1.0,
                ),
                "Risk Level": st.column_config.SelectboxColumn(
                    "Risk Level",
                    help="Risk classification",
                    options=["LOW", "MEDIUM", "HIGH"],
                ),
                "Income ($)": st.column_config.NumberColumn(
                    "Income ($)",
                    help="Annual income",
                    format="$%d",
                ),
                "Loan ($)": st.column_config.NumberColumn(
                    "Loan ($)",
                    help="Loan amount",
                    format="$%d",
                ),
                "Rate (%)": st.column_config.NumberColumn(
                    "Rate (%)",
                    help="Interest rate",
                    format="%.1f%%",
                ),
                "Model Version": st.column_config.TextColumn(
                    "Model Version",
                    help="Version of model used",
                ),
            },
        )

        #--------
        # ACTIONS
        #--------
        col1, col2 = st.columns([1, 4])
        with col1:
            if st.button("Clear All", width="stretch", type="secondary"):
                st.session_state.predictions = []
                st.rerun()

    else:
        st.info("Fill in the borrower details above and click **Predict** to see results here.")

    #--------
    # DISCLAIMER
    #--------
    st.divider()
    st.caption(
        "Loan Default Prediction | Streamlit + FastAPI + XGBoost | "
        "Predictions are model estimates, not lending decisions. "
        "Note: loan_grade and loan_int_rate are post-underwriting features "
        "and may not be available at the time of initial risk assessment."
    )


#===========
# ENTRY POINT
#===========

init_session_state()
render_app()
