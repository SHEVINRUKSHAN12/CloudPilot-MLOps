from pydantic import BaseModel


class ChurnPredictionResponse(BaseModel):
    """Prediction response returned by the API."""

    prediction: str
    probability: float
    model_name: str