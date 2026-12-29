"""Loads the saved model and turns launch details into a prediction."""
import joblib
import pandas as pd

from .config import MODEL_PATH
from .schemas import LaunchInput

# ---------- load the saved bundle once, when the server starts ----------
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
scaler = bundle.get("scaler")                      # None for Random Forest
FEATURES = bundle["features"]                      # the 19 model inputs, in training order
SEG_MAP = bundle["seg_map"]                        # Budget 0, Mass 1, Premium 2, Luxury 3
LOW, HIGH = bundle["low"], bundle["high"]          # risk band limits (6% and 12%)
THRESHOLD = bundle.get("threshold", HIGH)          # cut-off for UNDERPERFORMING
BASE_RATE = bundle["base_rate"]                    # average failure rate (about 8%)
REFERENCE = bundle.get("reference", {})            # typical value of every feature
MODEL_NAME = bundle.get("model_name", type(model).__name__)

NUMERIC = ["search_intent_score", "average_rating", "competition_intensity_score",
           "brand_strength_score", "product_quality_score"]
GROUPS = {   # inputs that are explained together
    "Search intent": ["search_intent_score"], "Average rating": ["average_rating"],
    "Competition intensity": ["competition_intensity_score"], "Brand strength": ["brand_strength_score"],
    "Product quality": ["product_quality_score"],
    "Launch date": ["launch_month", "launch_quarter", "launch_dayofweek", "is_weekend"],
    "Customer segment": ["customer_segment_enc"],
    "Category": [c for c in FEATURES if c.startswith("category_")],
    "Region": [c for c in FEATURES if c.startswith("launch_region_")],
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw launch details -> the 19 features the model was trained on."""
    X = pd.DataFrame(0.0, index=df.index, columns=FEATURES)
    for c in NUMERIC:
        X[c] = df[c].astype(float)
    d = pd.to_datetime(df["launch_date"])
    X["launch_month"], X["launch_quarter"] = d.dt.month, d.dt.quarter
    X["launch_dayofweek"] = d.dt.day_of_week
    X["is_weekend"] = (d.dt.day_of_week >= 5).astype(int)
    X["customer_segment_enc"] = df["customer_segment"].map(SEG_MAP)
    for col in FEATURES:                                   # one-hot columns (Beauty and Central have none)
        if col.startswith("category_"):
            X[col] = (df["category"] == col[len("category_"):]).astype(int)
        elif col.startswith("launch_region_"):
            X[col] = (df["launch_region"] == col[len("launch_region_"):]).astype(int)
    return X


def chance_of_underperforming(X: pd.DataFrame):
    if scaler is not None:
        X = pd.DataFrame(scaler.transform(X), columns=FEATURES, index=X.index)
    return model.predict_proba(X)[:, 1]


def risk_level(p: float) -> str:
    return "High" if p >= HIGH else "Medium" if p >= LOW else "Low"


def predicted_class(p: float) -> str:
    return "UNDERPERFORMING" if p >= THRESHOLD else "TARGET_ACHIEVED"


def explain(X1: pd.DataFrame, p: float):
    """Replace one factor with its typical value and see how much the chance changes."""
    rows = []
    for name, cols in GROUPS.items():
        cols = [c for c in cols if c in FEATURES]
        Xm = X1.copy()
        for c in cols:
            Xm[c] = REFERENCE.get(c, 0.0)
        diff = p - float(chance_of_underperforming(Xm)[0])      # positive = raises the risk
        rows.append((abs(diff), {"factor": name, "effect": "raises risk" if diff > 0 else "lowers risk",
                                 "strength": round(abs(diff) * 100, 2)}))
    rows.sort(key=lambda r: -r[0])
    return [r[1] for r in rows[:6]]


def predict_one(item: LaunchInput) -> dict:
    X = build_features(pd.DataFrame([item.model_dump()]))
    p = float(chance_of_underperforming(X)[0])
    return {"probability": round(p, 4), "risk_level": risk_level(p), "predicted_class": predicted_class(p),
            "base_rate": BASE_RATE, "times_average": round(p / BASE_RATE, 2), "drivers": explain(X, p)}


def predict_many(items: list) -> list:
    X = build_features(pd.DataFrame([i.model_dump() for i in items]))
    return [float(p) for p in chance_of_underperforming(X)]