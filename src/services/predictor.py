import json
from pathlib import Path

import joblib
import pandas as pd

from src.config.settings import (
    MODEL_METADATA_PATH,
    MODEL_PATH,
)


class PredictionService:
    """Load the best model and perform predictions."""

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )

        self.model = joblib.load(MODEL_PATH)

        self.model_name = "Unknown"

        if MODEL_METADATA_PATH.exists():

            with open(
                MODEL_METADATA_PATH,
                "r",
                encoding="utf-8",
            ) as file:

                metadata = json.load(file)

                self.model_name = metadata.get(
                    "best_model",
                    "Unknown",
                )

    def predict(self, request_data: dict):

        dataframe = pd.DataFrame([request_data])

        prediction = self.model.predict(dataframe)[0]

        probability = float(
            self.model.predict_proba(dataframe)[0][1]
        )

        prediction_label = (
            "Yes" if prediction == 1 else "No"
        )

        return {
            "prediction": prediction_label,
            "probability": round(probability, 4),
            "model_name": self.model_name,
        }


prediction_service = PredictionService()