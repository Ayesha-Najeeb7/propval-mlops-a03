"""Pydantic v2 request/response schemas for the PropVal valuation API.

Field names match the 8 California Housing feature names exactly. Missing
fields or out-of-range values are rejected by FastAPI with HTTP 422.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

FEATURE_NAMES: List[str] = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]


class HousingFeatures(BaseModel):
    """One California census block group record (all 8 features required)."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "MedInc": 8.3252,
                "HouseAge": 41.0,
                "AveRooms": 6.9841,
                "AveBedrms": 1.0238,
                "Population": 322.0,
                "AveOccup": 2.5556,
                "Latitude": 37.88,
                "Longitude": -122.23,
            }
        },
    )

    MedInc: float = Field(
        ..., gt=0, le=25, description="Median income in block group (tens of thousands USD)"
    )
    HouseAge: float = Field(..., ge=0, le=100, description="Median house age in years")
    AveRooms: float = Field(..., gt=0, le=200, description="Average rooms per household")
    AveBedrms: float = Field(..., gt=0, le=50, description="Average bedrooms per household")
    Population: float = Field(..., gt=0, le=50000, description="Block group population")
    AveOccup: float = Field(..., gt=0, le=1500, description="Average household occupancy")
    Latitude: float = Field(..., ge=32.0, le=42.5, description="California latitude")
    Longitude: float = Field(..., ge=-125.0, le=-114.0, description="California longitude")

    def to_ordered_list(self) -> List[float]:
        return [float(getattr(self, name)) for name in FEATURE_NAMES]


class BatchPredictionRequest(BaseModel):
    """Between 1 and 50 property records."""

    model_config = ConfigDict(extra="forbid")

    records: List[HousingFeatures] = Field(..., min_length=1, max_length=50)


class PredictionResponse(BaseModel):
    predicted_median_value: float
    model_version: str
    latency_ms: float
    inference_source: str


class BatchSummary(BaseModel):
    count: int
    mean: float
    min: float
    max: float


class BatchPredictionResponse(BaseModel):
    predictions: List[float]
    summary: BatchSummary
    model_version: str
    latency_ms: float
    inference_source: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str


class ModelInfoResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_version: str
    model_family: str
    feature_names: List[str]
    rmse: Optional[float] = None
    mae: Optional[float] = None
    r2: Optional[float] = None
    promoted_at: Optional[str] = None
    inference_mode: str


class ServingStats(BaseModel):
    total_predictions_served: int
    mean_latency_ms: float
    log_entries: int


class StatsResponse(BaseModel):
    serving: ServingStats
    batch_scoring: Optional[Dict[str, Any]] = None
    model_version: str
    inference_mode: str


class ReloadResponse(BaseModel):
    status: str
    previous_model_version: str
    new_model_version: str
    reloaded_at: str
