"""Dependencies for loading and using the model pipeline."""

import logging
import hashlib
import joblib
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, RISK_LOW_THRESHOLD, RISK_MEDIUM_THRESHOLD, DEFAULT_MODEL_VERSION
from src.data.load_data import TARGET_COL

logger = logging.getLogger(__name__)


class ModelPipeline:
    """Wrapper for the loaded model pipeline with artifact validation."""

    EXPECTED_FEATURES = [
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

    def __init__(self, pipeline_path: Optional[Path] = None,
                 metadata_path: Optional[Path] = None):
        self.pipeline_path = pipeline_path or ARTIFACTS_DIR / "pipeline.joblib"
        self.metadata_path = metadata_path or ARTIFACTS_DIR / "metadata.json"
        self.pipeline = None
        self.metadata = None
        self._loaded = False
        self._load()

    def _compute_feature_hash(self, features: list) -> str:
        """Compute a hash of feature names for compatibility checking."""
        return hashlib.sha256(",".join(sorted(features)).encode()).hexdigest()

    def _validate_pipeline(self) -> bool:
        """Validate the loaded pipeline supports prediction.

        Returns:
            True if pipeline is valid, False otherwise.
        """
        if self.pipeline is None:
            logger.error("Pipeline is None — model file may be corrupted or empty")
            return False

        if not hasattr(self.pipeline, "predict_proba"):
            logger.error("Pipeline does not have predict_proba method")
            return False

        # Verify the pipeline can run a small test prediction
        try:
            test_input = pd.DataFrame(np.zeros((1, len(self.EXPECTED_FEATURES))),
                                      columns=self.EXPECTED_FEATURES)
            self.pipeline.predict_proba(test_input)
        except Exception as e:
            logger.error(f"Pipeline test prediction failed: {e}")
            return False

        return True

    def _validate_features(self) -> bool:
        """Validate pipeline features match expected feature schema.

        Returns:
            True if features are compatible, False otherwise.
        """
        if self.metadata is None:
            logger.warning("No metadata available for feature validation")
            return False

        metadata_features = self.metadata.get("features", [])
        if not metadata_features:
            logger.warning("Metadata contains no feature list")
            return False

        # Get feature names from the preprocessor (output features), not the wrapper pipeline (input features)
        preprocessor = self.pipeline.named_steps.get('preprocessor')
        if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
            pipeline_features = preprocessor.get_feature_names_out().tolist()
        else:
            pipeline_features = self.pipeline.feature_names_in_ if hasattr(self.pipeline, "feature_names_in_") else None

        if pipeline_features is not None:
            pipeline_feature_set = set(pipeline_features)
            metadata_feature_set = set(metadata_features)

            # Check that pipeline and metadata have the same features
            missing_in_pipeline = metadata_feature_set - pipeline_feature_set
            unexpected_in_pipeline = pipeline_feature_set - metadata_feature_set

            if missing_in_pipeline:
                logger.error(f"Pipeline is missing features from metadata: {missing_in_pipeline}")
                return False

            if unexpected_in_pipeline:
                logger.warning(f"Pipeline has unexpected features not in metadata: {unexpected_in_pipeline}")

            metadata_hash = self._compute_feature_hash(metadata_features)
            pipeline_hash = self._compute_feature_hash(list(pipeline_features))

            if metadata_hash != pipeline_hash:
                logger.error(
                    f"Feature schema mismatch: metadata hash ({metadata_hash}) "
                    f"does not match pipeline hash ({pipeline_hash}). "
                    f"The model may have been trained with different features."
                )
                return False

        # Validate that metadata features are a subset of expected input features' transformations
        # (i.e., all metadata features should be derivable from EXPECTED_FEATURES)
        expected_feature_set = set(self.EXPECTED_FEATURES)
        metadata_feature_set = set(metadata_features)

        # Check that metadata doesn't contain the target column
        if TARGET_COL in metadata_feature_set:
            logger.error(f"Metadata contains target column '{TARGET_COL}' which should not be a feature")
            return False

        return True

    def _validate_metadata(self) -> bool:
        """Validate that required metadata fields are present.

        Returns:
            True if metadata is valid, False otherwise.
        """
        if self.metadata is None:
            logger.error("Metadata is None")
            return False

        required_fields = ["model_version", "model_name", "features", "metrics"]
        missing_fields = [f for f in required_fields if f not in self.metadata]

        if missing_fields:
            logger.error(f"Metadata missing required fields: {missing_fields}")
            return False

        if not self.metadata.get("features"):
            logger.error("Metadata contains empty feature list")
            return False

        return True

    def _load(self) -> None:
        """Load the model pipeline and metadata, then validate."""
        pipeline_ok = False
        metadata_ok = False

        try:
            self.pipeline = joblib.load(self.pipeline_path)
            logger.info(f"Model pipeline loaded from {self.pipeline_path}")
        except FileNotFoundError:
            logger.error(f"Model pipeline not found at {self.pipeline_path}")
        except Exception as e:
            logger.error(f"Error loading model pipeline: {e}", exc_info=True)
            self.pipeline = None

        try:
            with open(self.metadata_path, 'r') as f:
                self.metadata = json.load(f)
            logger.info(f"Metadata loaded from {self.metadata_path}")
        except FileNotFoundError:
            logger.warning(f"Metadata not found at {self.metadata_path}")
            self.metadata = None
        except Exception as e:
            logger.error(f"Error loading metadata: {e}", exc_info=True)
            self.metadata = None

        if self.pipeline is not None:
            pipeline_ok = self._validate_pipeline()
        else:
            logger.error("Cannot validate pipeline — pipeline is None")

        if self.metadata is not None:
            metadata_ok = self._validate_metadata()
        else:
            logger.warning("Skipping feature validation — metadata is None")

        if self.metadata is not None:
            feature_ok = self._validate_features()
        else:
            feature_ok = False

        self._loaded = pipeline_ok and metadata_ok and feature_ok

        if not self._loaded:
            reasons = []
            if not pipeline_ok:
                reasons.append("pipeline validation failed")
            if not metadata_ok:
                reasons.append("metadata validation failed")
            if not feature_ok:
                reasons.append("feature compatibility check failed")
            logger.error(f"Model pipeline is NOT ready: {', '.join(reasons)}")
        else:
            logger.info("Model pipeline loaded and validated successfully")

    def predict(self, borrower_df: pd.DataFrame) -> dict:
        """Run prediction on a single borrower DataFrame row.

        Args:
            borrower_df: DataFrame with original feature columns.

        Returns:
            Dictionary with prediction results.

        Raises:
            RuntimeError: If model is not loaded or validated.
        """
        if not self._loaded:
            raise RuntimeError("Model pipeline not loaded or validation failed")

        probability = float(self.pipeline.predict_proba(borrower_df)[0][1])

        if not (np.isfinite(probability) and 0 <= probability <= 1):
            logger.error(f"Invalid probability detected: {probability}")
            raise ValueError(f"Model produced invalid probability: {probability}")

        risk_level = get_risk_level(probability)

        model_version = self.metadata.get('model_version', DEFAULT_MODEL_VERSION) if self.metadata else DEFAULT_MODEL_VERSION

        return {
            'default_probability': probability,
            'risk_level': risk_level,
            'model_version': model_version,
        }

    def predict_batch(self, borrowers_df: pd.DataFrame) -> list:
        """Run predictions on multiple borrowers DataFrame.

        Args:
            borrowers_df: DataFrame with original feature columns.

        Returns:
            List of prediction result dictionaries.

        Raises:
            RuntimeError: If model is not loaded or validated.
        """
        if not self._loaded:
            raise RuntimeError("Model pipeline not loaded or validation failed")

        probabilities = self.pipeline.predict_proba(borrowers_df)[:, 1]

        for i, prob in enumerate(probabilities):
            if not (np.isfinite(prob) and 0 <= prob <= 1):
                logger.error(f"Invalid probability at index {i}: {prob}")
                raise ValueError(f"Model produced invalid probability at index {i}: {prob}")

        model_version = self.metadata.get('model_version', DEFAULT_MODEL_VERSION) if self.metadata else DEFAULT_MODEL_VERSION

        results = []
        for prob in probabilities:
            results.append({
                'default_probability': float(prob),
                'risk_level': get_risk_level(prob),
                'model_version': model_version,
            })

        return results

    def get_info(self) -> dict:
        """Get model metadata."""
        if self.metadata:
            return self.metadata
        return {
            'model_version': DEFAULT_MODEL_VERSION,
            'model_name': 'Unknown',
            'training_date': 'Unknown',
            'n_features': 0,
            'features': [],
            'metrics': {},
            'calibrated': False,
        }

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded and validated."""
        return self._loaded

    @property
    def is_ready(self) -> bool:
        """Check if model is loaded, validated, and can perform inference."""
        if not self._loaded:
            return False
        try:
            test_input = pd.DataFrame(np.zeros((1, len(self.EXPECTED_FEATURES))),
                                      columns=self.EXPECTED_FEATURES)
            self.pipeline.predict_proba(test_input)
            return True
        except Exception:
            return False


def get_risk_level(probability: float) -> str:
    """Classify risk level based on default probability.

    Risk bands are distinct from the model's classification threshold:
    - The model uses 0.5 as its classification threshold for computing
      metrics (ROC-AUC, F1-score).
    - Risk bands use thresholds of 0.2 and 0.5, suited for credit risk
      decision-making and should be tuned based on business objectives.

    Args:
        probability: Predicted probability of default.

    Returns:
        Risk level string (LOW, MEDIUM, HIGH).
    """
    if probability < RISK_LOW_THRESHOLD:
        return "LOW"
    elif probability < RISK_MEDIUM_THRESHOLD:
        return "MEDIUM"
    else:
        return "HIGH"
