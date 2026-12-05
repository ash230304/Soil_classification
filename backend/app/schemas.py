from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    temperature: float = Field(ge=-10, le=60, description="Temperature in degrees Celsius")
    humidity: float = Field(ge=0, le=100, description="Sensor humidity percentage")
    conductivity: float = Field(ge=0, le=5000, description="Electrical conductivity in uS/cm")
    ph: float = Field(ge=0, le=14, description="Soil pH")
    nitrogen: float = Field(ge=0, le=1000, description="Nitrogen in mg/kg")
    phosphorus: float = Field(ge=0, le=1000, description="Phosphorus in mg/kg")
    potassium: float = Field(ge=0, le=1000, description="Potassium in mg/kg")


class PredictionResponse(BaseModel):
    id: int
    predicted_class: str
    confidence: float
    model_used: str
    probabilities: dict[str, float]
    feature_contributions: list[dict]
    input_summary: dict
    created_at: datetime
    disclaimer: str


class PredictionRecord(BaseModel):
    id: int
    predicted_class: str
    model_used: str
    confidence: float
    input_summary: dict
    probabilities: dict
    created_at: datetime
