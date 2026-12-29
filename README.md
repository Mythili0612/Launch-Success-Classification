# Launch-Success-Classification
This problem involves using random forest classification to predict the launch success of new SKUs based on features such as category, price, and search intent. The goal is to develop a model that can accurately classify SKUs as either 'TARGET_ACHIEVED' or 'UNDERPERFORMING'. 

## Backend (FastAPI)

REST API that loads the saved Random Forest model and predicts the chance that a new SKU launch underperforms.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Check that the API is running |
| POST | `/predict` | Predict one launch (JSON) |
| POST | `/predict_batch` | Predict many launches (CSV upload) |
| GET | `/history` | Last stored predictions (SQLite) |

### Run

    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    uvicorn backend.main:app --reload

Open http://127.0.0.1:8000/docs to try the API. Run the tests with `pytest -q`.

### Structure

    backend/    FastAPI code (config, schemas, database, predictor, main)
    ml/         saved model and Colab notebook
    database/   SQLite file (created automatically)
    frontend/   Streamlit app (next)
    tests/      automatic tests
