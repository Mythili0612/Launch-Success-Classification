"""FastAPI backend: the part that receives requests, predicts and stores history."""
import io
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from . import database, predictor
from .schemas import (BatchOut, HealthOut, HistoryOut, LaunchInput, PredictionOut)

REQUIRED_COLUMNS = predictor.NUMERIC + ["launch_date", "customer_segment", "category", "launch_region"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    database.init_db()                     # runs once when the server starts
    yield


app = FastAPI(title="SKU Launch Risk API",
              description="Predicts the chance that a new retail SKU launch will underperform.",
              version="1.0.0", lifespan=lifespan)


def _readable(errors) -> str:
    """Pydantic error list -> one short sentence."""
    parts = []
    for e in errors:
        field = ".".join(str(x) for x in e["loc"] if x != "body")
        parts.append(f"{field}: {e['msg']}")
    return "; ".join(parts)


@app.exception_handler(RequestValidationError)
async def bad_request(request, exc: RequestValidationError):
    return JSONResponse(status_code=400, content={"error": _readable(exc.errors())})


@app.get("/health", response_model=HealthOut)
def health():
    """Is the API alive and which model is loaded?"""
    return {"status": "ok", "model": predictor.MODEL_NAME, "n_features": len(predictor.FEATURES),
            "base_rate": predictor.BASE_RATE, "low": predictor.LOW, "high": predictor.HIGH,
            "threshold": predictor.THRESHOLD}


@app.post("/predict", response_model=PredictionOut)
def predict(item: LaunchInput):
    """Predict one launch."""
    result = predictor.predict_one(item)
    database.log_predictions([("single", item.sku_id or "", result["probability"], result["risk_level"],
                               item.model_dump())])
    return result


@app.post("/predict_batch", response_model=BatchOut)
async def predict_batch(file: UploadFile = File(...)):
    """Predict many launches from an uploaded CSV file."""
    try:
        raw = pd.read_csv(io.BytesIO(await file.read()))
    except Exception:
        return JSONResponse(status_code=400, content={"error": "could not read the CSV file"})
    raw.columns = [c.strip() for c in raw.columns]
    if raw.empty:
        return JSONResponse(status_code=400, content={"error": "the CSV has no rows"})
    if len(raw) > 20000:
        return JSONResponse(status_code=400, content={"error": "max 20,000 rows per upload"})
    absent = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if absent:
        return JSONResponse(status_code=400, content={"error": "CSV is missing columns: " + ", ".join(absent)})

    raw = raw.astype(object).where(raw.notna(), None)
    good, rows, errors = [], [], []
    for i, rec in enumerate(raw.to_dict("records")):
        number = i + 2                                    # row number as seen in Excel (header = row 1)
        try:
            item = LaunchInput(**rec)
        except ValidationError as e:
            errors.append({"row": number, "message": _readable(e.errors())})
            continue
        good.append(item); rows.append(number)

    results = []
    if good:
        for number, item, p in zip(rows, good, predictor.predict_many(good)):
            results.append({"row": number, "sku_id": item.sku_id or f"row{number}", "probability": round(p, 4),
                            "risk_level": predictor.risk_level(p), "predicted_class": predictor.predicted_class(p)})
        database.log_predictions([("batch", r["sku_id"], r["probability"], r["risk_level"], {}) for r in results])
    counts = pd.Series([r["risk_level"] for r in results]).value_counts().to_dict()
    return {"results": results, "errors": errors[:200], "n_errors": len(errors),
            "summary": {"rows_scored": len(results), "Low": counts.get("Low", 0),
                        "Medium": counts.get("Medium", 0), "High": counts.get("High", 0)}}


@app.get("/history", response_model=HistoryOut)
def history(limit: int = Query(50, ge=1, le=500)):
    """Last stored predictions."""
    return {"history": database.get_history(limit)}