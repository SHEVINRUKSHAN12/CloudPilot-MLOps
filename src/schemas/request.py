from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ChurnPredictionRequest(BaseModel):
    """Input data required for customer churn prediction."""

    gender: Literal["Female", "Male"]

    senior_citizen: Literal[0, 1] = Field(
        alias="SeniorCitizen",
        description="0 means not a senior citizen; 1 means senior citizen.",
    )

    partner: Literal["Yes", "No"] = Field(alias="Partner")
    dependents: Literal["Yes", "No"] = Field(alias="Dependents")

    tenure: int = Field(
        ge=0,
        description="Number of months the customer has stayed.",
    )

    phone_service: Literal["Yes", "No"] = Field(alias="PhoneService")

    multiple_lines: Literal[
        "Yes",
        "No",
        "No phone service",
    ] = Field(alias="MultipleLines")

    internet_service: Literal[
        "DSL",
        "Fiber optic",
        "No",
    ] = Field(alias="InternetService")

    online_security: Literal[
        "Yes",
        "No",
        "No internet service",
    ] = Field(alias="OnlineSecurity")

    online_backup: Literal[
        "Yes",
        "No",
        "No internet service",
    ] = Field(alias="OnlineBackup")

    device_protection: Literal[
        "Yes",
        "No",
        "No internet service",
    ] = Field(alias="DeviceProtection")

    tech_support: Literal[
        "Yes",
        "No",
        "No internet service",
    ] = Field(alias="TechSupport")

    streaming_tv: Literal[
        "Yes",
        "No",
        "No internet service",
    ] = Field(alias="StreamingTV")

    streaming_movies: Literal[
        "Yes",
        "No",
        "No internet service",
    ] = Field(alias="StreamingMovies")

    contract: Literal[
        "Month-to-month",
        "One year",
        "Two year",
    ] = Field(alias="Contract")

    paperless_billing: Literal["Yes", "No"] = Field(
        alias="PaperlessBilling"
    )

    payment_method: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = Field(alias="PaymentMethod")

    monthly_charges: float = Field(
        alias="MonthlyCharges",
        ge=0,
    )

    total_charges: float = Field(
        alias="TotalCharges",
        ge=0,
    )

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 12,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 79.85,
                "TotalCharges": 958.20,
            }
        },
    )