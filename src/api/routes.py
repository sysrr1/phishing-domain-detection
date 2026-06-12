"""
FastAPI route definitions.
"""

import json
import sys
import os

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.api.database import get_db, save_prediction, get_stats
from src.api.schemas import (
    BatchPredictRequest,
    BatchPredictionResult,
    PredictRequest,
    PredictionResult,
    StatsResponse,
)
from src.models.inference import predict_domain, predict_batch

router = APIRouter(prefix="/api", tags=["Predictions"])


@router.post(
    "/predict",
    response_model=PredictionResult,
    summary="Classify a single domain",
    description="Accepts a domain name and returns its predicted label, confidence, and extracted features.",
)
def predict_single(req: PredictRequest, db: Session = Depends(get_db)):
    try:
        result = predict_domain(req.domain)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    # Persist to DB
    save_prediction(
        db,
        domain=result["domain"],
        label=result["label"],
        confidence=result["confidence"],
        features_json=json.dumps(result["features"]),
    )
    return result


@router.post(
    "/predict/batch",
    response_model=BatchPredictionResult,
    summary="Classify a batch of domains",
    description="Accepts a list of domain names (max 100) and returns predictions for each.",
)
def predict_batch_endpoint(req: BatchPredictRequest, db: Session = Depends(get_db)):
    if len(req.domains) > 100:
        raise HTTPException(status_code=400, detail="Maximum 100 domains per batch request.")

    try:
        results = predict_batch(req.domains)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {e}")

    # Persist all results
    for result in results:
        save_prediction(
            db,
            domain=result["domain"],
            label=result["label"],
            confidence=result["confidence"],
            features_json=json.dumps(result["features"]),
        )

    return {"predictions": results, "count": len(results)}


@router.get(
    "/stats",
    response_model=StatsResponse,
    summary="Get aggregate prediction statistics",
    description="Returns the total number of domains analysed, label distribution, and top risky TLDs.",
)
def get_statistics(db: Session = Depends(get_db)):
    return get_stats(db)
