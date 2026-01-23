from fastapi import APIRouter

from src.schemas.request import ChurnPredictionRequest
from src.schemas.response import ChurnPredictionResponse
from src.services.predictor import prediction_service


router = APIRouter()


@router.get("/")
def home():
    return {
        "message": "Welcome to CloudPilot MLOps API 🚀"
    }


@router.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


@router.post(
    "/predict",
    response_model=ChurnPredictionResponse,
)
def predict(
    request: ChurnPredictionRequest,
):

    prediction = prediction_service.predict(
        request.model_dump(by_alias=True)
    )

    return prediction