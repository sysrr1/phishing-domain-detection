"""
Pydantic schemas for the REST API request/response models.
"""

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    """Request body for POST /api/predict."""
    domain: str = Field(
        ...,
        min_length=1,
        max_length=512,
        examples=["example-login.tk"],
        description="The domain name to classify.",
    )


class BatchPredictRequest(BaseModel):
    """Request body for POST /api/predict/batch."""
    domains: List[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of domain names to classify (max 100).",
    )


# ---------------------------------------------------------------------------
# Response Schemas
# ---------------------------------------------------------------------------

class PredictionResult(BaseModel):
    """Single prediction result."""
    domain: str
    label: str
    confidence: float
    features: Dict[str, float]


class BatchPredictionResult(BaseModel):
    """Batch prediction response."""
    predictions: List[PredictionResult]
    count: int


class TldStat(BaseModel):
    tld: str
    count: int


class StatsResponse(BaseModel):
    """Response for GET /api/stats."""
    total_domains_analysed: int
    label_distribution: Dict[str, int]
    top_risky_tlds: List[TldStat]


class ErrorResponse(BaseModel):
    """Standard error response."""
    detail: str
