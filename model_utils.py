"""
model_utils.py

Core logic ported from the ReNexa picker-matching notebook:
- picker feature engineering (readiness + load-availability scoring)
- match_score() : weighted score between a pickup request and a single picker
- match_picker(): ranks all pickers for a given request and returns the best one
- prepare_pickers(): run once at startup to enrich the raw pickers dataframe

Keeping this in its own module (separate from the FastAPI app) means the
matching logic can be unit-tested or reused elsewhere without spinning up
the API.
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Feature engineering (was inline in the notebook — now reusable functions)
# ---------------------------------------------------------------------------

_CLIENT_COUNT_MIDPOINTS = {
    "Under 10": 5,
    "10 to 25": 17.5,
    "26 to 50": 38,
}


def client_count_midpoint(value: str) -> float:
    """Map the banded 'Client_count' survey answer to a numeric midpoint."""
    return _CLIENT_COUNT_MIDPOINTS.get(value, np.nan)


def prepare_pickers(pickers: pd.DataFrame) -> pd.DataFrame:
    """
    Enrich the raw pickers dataframe with the derived columns the matching
    logic depends on. Call this ONCE at API startup (or whenever the picker
    roster is reloaded) — not on every request.
    """
    pickers = pickers.copy()

    pickers["Client_Load_Proxy"] = pickers["Client_count"].map(
        client_count_midpoint
    )

    pickers["App_Ready"] = (
        pickers["App_willingness"] == "Yes, definitely"
    ).astype(int)

    pickers["Verification_Ready"] = (
        pickers["Willing_verification"].astype(str).str.startswith("Yes")
    ).astype(int)

    pickers["Digital_Ready"] = (
        pickers["Has_smartphone_data"] == "Yes"
    ).astype(int)

    # Lower current client load is preferable -> invert & normalise to 0-1
    max_load = pickers["Client_Load_Proxy"].max()
    pickers["Load_Availability_Score"] = (
        1 - pickers["Client_Load_Proxy"] / max_load
    )

    return pickers


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

def match_score(request_lga: str, request_area: str, picker: pd.Series) -> float:
    """Weighted match score between a pickup request and one picker row."""
    area_score = int(
        str(picker["Area"]).strip().lower() == request_area.strip().lower()
    )
    lga_score = int(
        str(picker["Lga"]).strip().lower() == request_lga.strip().lower()
    )

    return (
        0.50 * area_score
        + 0.25 * lga_score
        + 0.10 * picker["App_Ready"]
        + 0.05 * picker["Verification_Ready"]
        + 0.05 * picker["Digital_Ready"]
        + 0.05 * picker["Load_Availability_Score"]
    )


def match_picker(request_lga: str, request_area: str, pickers: pd.DataFrame):
    """
    Rank every picker for this request.
    Returns (best_picker_row, full_ranked_dataframe).
    `pickers` must already have been through prepare_pickers().
    """
    ranked = pickers.copy()
    ranked["Match_Score"] = ranked.apply(
        lambda row: match_score(request_lga, request_area, row), axis=1
    )
    ranked = ranked.sort_values("Match_Score", ascending=False).reset_index(drop=True)
    return ranked.iloc[0], ranked


# ---------------------------------------------------------------------------
# Combined request handler (mirrors create_pickup_request() from the notebook)
# ---------------------------------------------------------------------------

def create_pickup_request(
    request_id: str,
    lga: str,
    area: str,
    household_features,
    final_model,
    pickers: pd.DataFrame,
):
    """
    household_features: a 2D array-like, e.g. [[f1, f2, f3, ...]], in the
    EXACT column order the demand model was trained on.
    """
    probability = final_model.predict_proba(household_features)[0, 1]

    demand_class = (
        "Likely Demand" if probability >= 0.50 else "Lower/Conditional Demand"
    )

    picker, ranked = match_picker(
        request_lga=lga, request_area=area, pickers=pickers
    )

    return {
        "request_id": request_id,
        "lga": lga,
        "area": area,
        "demand_probability": float(probability),
        "demand_class": demand_class,
        "assigned_picker": picker["Picker_no"],
        "match_score": float(picker["Match_Score"]),
        "top_matches": ranked[["Picker_no", "Lga", "Area", "Match_Score"]]
        .head(5)
        .to_dict(orient="records"),
    }
