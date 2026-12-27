"""Quick check of the saved model file."""
import joblib
from backend.config import MODEL_PATH

b = joblib.load(MODEL_PATH)
print("File:", MODEL_PATH)
print("Keys found:", sorted(b.keys()))
needed = ["model", "scaler", "features", "seg_map", "low", "high", "threshold", "base_rate", "reference", "model_name"]
missing = [k for k in needed if k not in b]
print("Model:", b.get("model_name"), "| features:", len(b["features"]), "| threshold:", b.get("threshold"))
print("ALL GOOD" if not missing else f"MISSING KEYS: {missing}  -> run the Random Forest save cell in Colab again")