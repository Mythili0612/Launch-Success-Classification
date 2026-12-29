"""Shapes of the data going in and out of the API (Pydantic checks them automatically)."""
from datetime import date
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from datetime import date, datetime
class LaunchInput(BaseModel):
    """One product launch. FastAPI rejects the request if any value is wrong."""
    sku_id: Optional[str] = None
    search_intent_score: float = Field(..., ge=0, le=100)
    average_rating: float = Field(..., ge=1, le=5)
    competition_intensity_score: float = Field(..., ge=0, le=100)
    brand_strength_score: float = Field(..., ge=0, le=100)
    product_quality_score: float = Field(..., ge=0, le=100)
    launch_date: date
     

    @field_validator("launch_date", mode="before")
    @classmethod
    def parse_launch_date(cls, v):
        if isinstance(v, str):
            v = v.strip()
            try:
                return date.fromisoformat(v)
            except ValueError:
                return datetime.strptime(v, "%d-%m-%Y").date()
        return v

    customer_segment: Literal["Budget", "Mass", "Premium", "Luxury"]
    customer_segment: Literal["Budget", "Mass", "Premium", "Luxury"]
    category: Literal["Beauty", "Electronics", "Fashion", "Grocery", "Home", "Sports"]
    launch_region: Literal["Central", "East", "North", "South", "West"]

    @field_validator("customer_segment", "category", "launch_region", mode="before")
    @classmethod
    def tidy_text(cls, v):
        return str(v).strip().title()            # ' premium ' -> 'Premium'

    @field_validator("sku_id", mode="before")
    @classmethod
    def sku_to_text(cls, v):
        return None if v in (None, "") else str(v)


class Driver(BaseModel):
    factor: str
    effect: str
    strength: float


class PredictionOut(BaseModel):
    probability: float
    risk_level: str
    predicted_class: str
    base_rate: float
    times_average: float
    drivers: List[Driver]


class BatchRow(BaseModel):
    row: int
    sku_id: str
    probability: float
    risk_level: str
    predicted_class: str


class RowError(BaseModel):
    row: int
    message: str


class BatchSummary(BaseModel):
    rows_scored: int
    Low: int
    Medium: int
    High: int


class BatchOut(BaseModel):
    results: List[BatchRow]
    errors: List[RowError]
    n_errors: int
    summary: BatchSummary


class HistoryItem(BaseModel):
    time: str
    source: str
    sku_id: Optional[str]
    probability: float
    risk_level: str


class HistoryOut(BaseModel):
    history: List[HistoryItem]


class HealthOut(BaseModel):
    status: str
    model: str
    n_features: int
    base_rate: float
    low: float
    high: float
    threshold: float