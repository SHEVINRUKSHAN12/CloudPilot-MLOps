import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

API_TITLE = "CloudPilot MLOps API"
API_DESCRIPTION = (
    "REST API for customer churn prediction using the "
    "best-performing machine-learning model."
)
API_VERSION = "1.0.0"

API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
API_RELOAD = os.getenv("API_RELOAD", "false").lower() == "true"

MODEL_PATH = PROJECT_ROOT / os.getenv(
    "MODEL_PATH",
    "models/best_model.joblib",
)

MODEL_METADATA_PATH = PROJECT_ROOT / os.getenv(
    "MODEL_METADATA_PATH",
    "models/best_model_metadata.json",
)

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000",
)

MLFLOW_EXPERIMENT_NAME = os.getenv(
    "MLFLOW_EXPERIMENT_NAME",
    "CloudPilot-MLOps",
)

APP_ENV = os.getenv("APP_ENV", "development")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")