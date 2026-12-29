"""Automatic checks for the backend. Run from the project root with:  pytest -q"""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import database
from backend.config import BASE_DIR
from backend.main import app

VALID = {"sku_id": "T-1", "search_intent_score": 67, "average_rating": 4.5, "competition_intensity_score": 75,
         "brand_strength_score": 25, "product_quality_score": 79, "launch_date": "2027-09-24",
         "customer_segment": "Premium", "category": "Fashion", "launch_region": "Central"}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    database.DB_PATH = tmp_path_factory.mktemp("db") / "test.db"      # tests use their own database
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["n_features"] == 19


def test_predict_valid(client):
    r = client.post("/predict", json=VALID)
    out = r.json()
    assert r.status_code == 200
    assert 0 <= out["probability"] <= 1
    assert out["risk_level"] in ("Low", "Medium", "High")
    assert out["predicted_class"] in ("UNDERPERFORMING", "TARGET_ACHIEVED")
    assert len(out["drivers"]) > 0


def test_text_is_tidied(client):
    r = client.post("/predict", json={**VALID, "customer_segment": " premium ", "category": "FASHION"})
    assert r.status_code == 200


@pytest.mark.parametrize("change", [{"search_intent_score": 150}, {"average_rating": 6}, {"category": "Toys"},
                                    {"launch_date": "not-a-date"}, {"launch_region": "Mars"}])
def test_predict_rejects_bad_input(client, change):
    r = client.post("/predict", json={**VALID, **change})
    assert r.status_code == 400 and "error" in r.json()


def test_predict_rejects_missing_field(client):
    bad = dict(VALID); del bad["brand_strength_score"]
    assert client.post("/predict", json=bad).status_code == 400


def test_batch_sample_file(client):
    with open(BASE_DIR / "data" / "sample_batch.csv", "rb") as f:
        r = client.post("/predict_batch", files={"file": ("sample_batch.csv", f, "text/csv")})

    out = r.json()
    print("\nFULL RESPONSE:", out)
    print("\nFULL RESPONSE:")
    print(out)

    assert r.status_code == 200 and out["summary"]["rows_scored"] == 30 and out["n_errors"] == 0

def test_batch_keeps_good_rows_and_reports_bad_rows(client):
    df = pd.read_csv(BASE_DIR / "data" / "sample_batch.csv").head(5)
    df.loc[1, "search_intent_score"] = 999
    df.loc[3, "category"] = "Toys"
    r = client.post("/predict_batch", files={"file": ("x.csv", df.to_csv(index=False), "text/csv")})
    out = r.json()
    assert out["summary"]["rows_scored"] == 3 and out["n_errors"] == 2
    assert [e["row"] for e in out["errors"]] == [3, 5]


def test_batch_missing_columns(client):
    r = client.post("/predict_batch", files={"file": ("x.csv", "a,b\n1,2\n", "text/csv")})
    assert r.status_code == 400 and "missing columns" in r.json()["error"]


def test_history_has_rows(client):
    assert len(client.get("/history?limit=10").json()["history"]) > 0