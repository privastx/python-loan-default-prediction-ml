"""Central configuration for the loan default prediction project."""

from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
_env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_env_path)

import os


def env_int(name: str, default: int) -> int:
    """Read an integer environment variable with a default."""
    return int(os.getenv(name, default))


def env_float(name: str, default: float) -> float:
    """Read a float environment variable with a default."""
    return float(os.getenv(name, default))


def env_str(name: str, default: str) -> str:
    """Read a string environment variable with a default."""
    return os.getenv(name, default)


# Directory paths
BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path(env_str("ARTIFACTS_DIR", str(BASE_DIR / "artifacts")))

# API Settings
API_HOST = env_str("API_HOST", "0.0.0.0")
API_PORT = env_int("API_PORT", 8000)

# Risk classification thresholds
RISK_LOW_THRESHOLD = env_float("RISK_LOW_THRESHOLD", 0.2)
RISK_MEDIUM_THRESHOLD = env_float("RISK_MEDIUM_THRESHOLD", 0.5)

# Data splitting ratios
TRAIN_RATIO = env_float("TRAIN_RATIO", 0.7)
VAL_RATIO = env_float("VAL_RATIO", 0.15)
TEST_RATIO = env_float("TEST_RATIO", 0.15)

# API defaults
DEFAULT_MODEL_VERSION = env_str("MODEL_VERSION", "1.0.0")
MAX_BATCH_SIZE = env_int("MAX_BATCH_SIZE", 100)

# Probability calibration
_target_prevalence = os.getenv("TARGET_PREVALENCE")
TARGET_PREVALENCE = float(_target_prevalence) if _target_prevalence else None
