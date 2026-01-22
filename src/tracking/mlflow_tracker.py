from typing import Any

import mlflow
import mlflow.sklearn

from src.config.settings import (
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
)

def initialize_experiment() -> None:
    """Create or select the CloudPilot MLflow experiment."""

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)


def log_model_run(
    model_name: str,
    model: Any,
    metrics: dict[str, float],
    training_time: float,
) -> None:
    """Log one model experiment, its metrics, and its artifact to MLflow."""

    with mlflow.start_run(run_name=model_name):
        mlflow.log_param("model_name", model_name)

        classifier = model.named_steps.get("model")

        if classifier is not None:
            model_parameters = classifier.get_params()

            selected_parameters = {
                key: value
                for key, value in model_parameters.items()
                if isinstance(value, (str, int, float, bool)) or value is None
            }

            mlflow.log_params(selected_parameters)

        mlflow.log_metrics(
            {
                "accuracy": float(metrics["accuracy"]),
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
                "f1_score": float(metrics["f1_score"]),
                "roc_auc": float(metrics["roc_auc"]),
                "training_time_seconds": float(training_time),
            }
        )

        trusted_types = None

        if model_name == "XGBoost":
            trusted_types = [
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
            ]

        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            serialization_format="skops",
            skops_trusted_types=trusted_types,
        )