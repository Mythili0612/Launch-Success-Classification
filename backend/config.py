"""Paths and fixed settings of the backend."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent          # project root folder
MODEL_PATH = BASE_DIR / "ml" / "models" / "launch_model.pkl"   # saved model from the Colab notebook
DB_PATH = BASE_DIR / "database" / "predictions.db"           # SQLite file