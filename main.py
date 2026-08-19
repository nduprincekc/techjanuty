"""
main.py — ReNexa Picker Matching API

Wraps the trained demand model + picker-matching logic behind a small
FastAPI service so the backend/web team can call it over HTTP instead of
needing Python, pandas, or the model files inside the main app.

Run locally:
    uvicorn main:app --reload --port 8000

Then test at:
    http://127.0.0.1:8000/docs   (interactive Swagger UI, auto-generated)
"""

import os
from typing import Any, Dict, List

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from model_utils import create_pickup_request, prepare_pickers

# ---------------------------------------------------------------------------
# Config — adjust these two paths for your deployment
# ---------------------------------------------------------------------------

MODEL_PATH = os.getenv("MODEL_PATH", "picker_matching_booking.joblib")
PICKERS_CSV_PATH = os.getenv("PICKERS_CSV_PATH", "pickers_dataset_.csv")

# The demand model's expected feature names/order, confirmed via:
#   print(final_model.feature_names_in_)
# ['LGA', 'Area', 'Respondent_type', 'Pickups_missed', 'Separates_recyclables',
#  'Knows_recycling_dropoff', 'Bags_per_week', 'Formal_service_subscribed',
#  'Rainy_season_change', 'Festive_period_change', 'Monthly_disposal_cost',
#  'Price_per_pickup', 'Monthly_fee_willingness', 'Has_smartphone_data',
#  'Biggest_challenge']
#
# NOTE: several of these are categorical/text (e.g. Yes/No answers, LGA/Area
# names), not plain numbers. We no longer hardcode this list here — at
# startup we read it straight off the loaded model (final_model.feature_names_in_)
# so this file never drifts out of sync with the actual trained model.

# ---------------------------------------------------------------------------
# App + startup state
# ---------------------------------------------------------------------------

app = FastAPI(
    title="ReNexa Picker Matching API",
    description="Predicts pickup demand and assigns the best-matched picker.",
    version="1.0.0",
)

# Allow the website (and local dev) to call this API from the browser.
# Tighten allow_origins to your real domain(s) before going to production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

final_model = None
pickers_df = None


@app.on_event("startup")
def load_model_and_data():
    global final_model, pickers_df

    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model file not found at '{MODEL_PATH}'")
    if not os.path.exists(PICKERS_CSV_PATH):
        raise RuntimeError(f"Pickers CSV not found at '{PICKERS_CSV_PATH}'")

    final_model = joblib.load(MODEL_PATH)
    raw_pickers = pd.read_csv(PICKERS_CSV_PATH)
    pickers_df = prepare_pickers(raw_pickers)


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------

class PickupMatchRequest(BaseModel):
    request_id: str = Field(..., example="REQ-00123")
    lga: str = Field(..., example="Ikeja")
    area: str = Field(..., example="Opebi")
    household_features: Dict[str, Any] = Field(
        ...,
        example={
            "LGA": "Ikeja",
            "Area": "Opebi",
            "Respondent_type": "Tenant",
            "Pickups_missed": 1,
            "Separates_recyclables": "Yes",
            "Knows_recycling_dropoff": "No",
            "Bags_per_week": 3,
            "Formal_service_subscribed": "No",
            "Rainy_season_change": "Increase",
            "Festive_period_change": "Increase",
            "Monthly_disposal_cost": 2500,
            "Price_per_pickup": 500,
            "Monthly_fee_willingness": 3000,
            "Has_smartphone_data": "Yes",
            "Biggest_challenge": "Not enough Customers",
        },
        description=(
            "Keyed by the demand model's training column names (see "
            "GET /model-info for the exact required keys). Values are "
            "passed through as-is, so use the same raw types/labels "
            "(e.g. 'Yes'/'No') used when the model was trained."
        ),
    )


class TopMatch(BaseModel):
    Picker_no: str
    Lga: str
    Area: str
    Match_Score: float


class PickupMatchResponse(BaseModel):
    request_id: str
    lga: str
    area: str
    demand_probability: float
    demand_class: str
    assigned_picker: str
    match_score: float
    top_matches: List[TopMatch]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    """Simple liveness/readiness check for the backend team's monitoring."""
    return {
        "status": "ok",
        "model_loaded": final_model is not None,
        "pickers_loaded": pickers_df is not None,
        "picker_count": None if pickers_df is None else len(pickers_df),
    }


@app.get("/model-info")
def model_info():
    """
    Returns the exact feature keys the demand model expects, so the
    backend/frontend team can build their request payload correctly
    without guessing.
    """
    if final_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    return {
        "required_household_features": list(final_model.feature_names_in_),
        "feature_count": len(final_model.feature_names_in_),
    }


@app.post("/match-picker", response_model=PickupMatchResponse)
def match_picker_endpoint(req: PickupMatchRequest):
    if final_model is None or pickers_df is None:
        raise HTTPException(status_code=503, detail="Model/data not loaded yet")

    required = list(final_model.feature_names_in_)
    missing = [f for f in required if f not in req.household_features]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required household_features keys: {missing}",
        )

    try:
        result = create_pickup_request(
            request_id=req.request_id,
            lga=req.lga,
            area=req.area,
            household_features=req.household_features,
            final_model=final_model,
            pickers=pickers_df,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return result


def _records_safe(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert a dataframe to JSON-safe records (NaN -> None)."""
    return df.where(pd.notnull(df), None).to_dict(orient="records")


@app.get("/pickers")
def list_pickers(lga: str | None = None, area: str | None = None):
    """
    Returns the full picker roster (profile + derived readiness fields).
    Optional query params ?lga=... and/or ?area=... filter the results,
    e.g. GET /pickers?lga=Ikeja&area=Opebi
    """
    if pickers_df is None:
        raise HTTPException(status_code=503, detail="Pickers not loaded yet")

    df = pickers_df
    if lga:
        df = df[df["Lga"].str.strip().str.lower() == lga.strip().lower()]
    if area:
        df = df[df["Area"].str.strip().str.lower() == area.strip().lower()]

    return {"count": len(df), "pickers": _records_safe(df)}


@app.get("/pickers/{picker_no}")
def get_picker(picker_no: str):
    """Returns a single picker's full profile by their Picker_no (e.g. P005)."""
    if pickers_df is None:
        raise HTTPException(status_code=503, detail="Pickers not loaded yet")

    match = pickers_df[pickers_df["Picker_no"].str.lower() == picker_no.lower()]
    if match.empty:
        raise HTTPException(
            status_code=404, detail=f"No picker found with Picker_no '{picker_no}'"
        )

    return _records_safe(match)[0]


