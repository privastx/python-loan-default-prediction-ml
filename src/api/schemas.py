"""Pydantic schemas for API request/response validation."""

from pydantic import BaseModel, Field, ConfigDict, model_validator
from typing import List, Optional, Literal
import enum

from src.config import MAX_BATCH_SIZE


class HomeOwnershipEnum(str, enum.Enum):
    RENT = "RENT"
    OWN = "OWN"
    MORTGAGE = "MORTGAGE"
    OTHER = "OTHER"


class LoanIntentEnum(str, enum.Enum):
    DEBTCONSOLIDATION = "DEBTCONSOLIDATION"
    EDUCATION = "EDUCATION"
    HOMEIMPROVEMENT = "HOMEIMPROVEMENT"
    MEDICAL = "MEDICAL"
    PERSONAL = "PERSONAL"
    VENTURE = "VENTURE"


class LoanGradeEnum(str, enum.Enum):
    A = "A"
    B = "B"
    C = "C"
    D = "D"
    E = "E"
    F = "F"
    G = "G"


class DefaultOnFileEnum(str, enum.Enum):
    Y = "Y"
    N = "N"


class BorrowerRequest(BaseModel):
    """Single borrower prediction request."""
    model_config = ConfigDict(use_enum_values=True, validate_assignment=True)

    person_age: int = Field(..., ge=18, le=100, description="Age of the borrower (18-100)")
    person_income: float = Field(..., gt=0, description="Annual income")
    person_home_ownership: HomeOwnershipEnum = Field(..., description="Home ownership status")
    person_emp_length: Optional[float] = Field(None, ge=0, description="Employment length in years")
    loan_intent: LoanIntentEnum = Field(..., description="Loan purpose")
    loan_grade: LoanGradeEnum = Field(..., description="Loan grade")
    loan_amnt: float = Field(..., gt=0, description="Loan amount")
    loan_int_rate: Optional[float] = Field(None, ge=0, le=50, description="Interest rate (0-50%)")
    cb_person_default_on_file: DefaultOnFileEnum = Field(..., description="Previous default on file")
    cb_person_cred_hist_length: Optional[int] = Field(None, ge=0, description="Credit history length")

    @model_validator(mode="after")
    def validate_borrower(self):
        """Validate business rules across multiple fields."""
        age = self.person_age

        if self.person_emp_length is not None and self.person_emp_length > (age - 18):
            raise ValueError(
                f"Employment length ({self.person_emp_length} years) cannot exceed "
                f"borrower's age minus 18 (max {age - 18} years for age {age})"
            )

        if self.cb_person_cred_hist_length is not None and self.cb_person_cred_hist_length > age:
            raise ValueError(
                f"Credit history length ({self.cb_person_cred_hist_length} years) cannot exceed "
                f"borrower's age ({age} years)"
            )

        return self

class BatchRequest(BaseModel):
    """Batch prediction request."""
    model_config = ConfigDict(use_enum_values=True, validate_assignment=True)

    borrowers: List[BorrowerRequest] = Field(
        ...,
        description="List of borrower records",
        min_length=1,
        max_length=MAX_BATCH_SIZE,
    )


class RiskLevel(str, enum.Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class PredictionResponse(BaseModel):
    """Single prediction response."""
    default_probability: float = Field(..., ge=0, le=1, description="Probability of default")
    risk_level: RiskLevel = Field(..., description="Risk classification")
    model_version: str = Field(..., description="Model version identifier")


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""
    predictions: List[PredictionResponse] = Field(..., description="List of predictions")
    model_version: str = Field(..., description="Model version identifier")


class ModelInfoResponse(BaseModel):
    """Model metadata response."""
    model_version: str
    model_name: str
    training_date: str
    n_features: int
    features: List[str]
    metrics: dict
    calibrated: bool


class HealthResponse(BaseModel):
    """Health check response (liveness)."""
    status: str = "healthy"


class ReadyResponse(BaseModel):
    """Readiness check response."""
    status: str
    model_loaded: bool