# ReNexa Picker Matching API

Wraps the trained demand-prediction model and picker-matching logic in a
REST API so the website backend can call it directly — no Python/pandas
needed on their side.

## What this does

Given a pickup request (LGA, area, household survey features), it returns:
1. **Demand prediction** — probability + class ("Likely Demand" / "Lower/Conditional Demand")
2. **Best-matched picker** — ranked by area/LGA match, app-readiness, verification-readiness, and current load

## Files

| File | Purpose |
|---|---|
| `main.py` | FastAPI app — defines the `/match-picker` and `/health` endpoints |
| `model_utils.py` | Feature engineering + scoring/matching logic (ported from the notebook) |
| `requirements.txt` | Python dependencies |
| `picker_matching_booking.joblib` | **You must add this** — the trained model file (not included here) |
| `pickers_dataset_.csv` | **You must add this** — the current picker roster |

## ⚠️ One thing that must be filled in before this goes live

In `main.py`, `HOUSEHOLD_FEATURE_NAMES` is a placeholder list. Replace it
with the **exact feature names, in the exact order**, that the demand
model (`final_model`) was trained on. This wasn't available in the
notebook I was given (the training/fitting cell wasn't included — only
the already-trained model being loaded via `joblib.load`). Whoever
trained the model needs to confirm this list; get it wrong and
predictions will be silently meaningless (wrong column = wrong prediction,
no error thrown).

## Setup

```bash
cd picker_matching_api
pip install -r requirements.txt

# Drop these two files into this folder:
#   picker_matching_booking.joblib
#   pickers_dataset_.csv

uvicorn main:app --host 0.0.0.0 --port 8000
```

Interactive docs (auto-generated, good for the backend team to explore
the API themselves): `http://<host>:8000/docs`

## Endpoints

### `GET /health`
Liveness check. Returns whether the model/data loaded successfully and
how many pickers are in the roster.

### `POST /match-picker`
**Request body:**
```json
{
  "request_id": "REQ-00123",
  "lga": "Ikeja",
  "area": "Opebi",
  "household_features": [0.0, 0.0, 0.0]
}
```
`household_features` must match `HOUSEHOLD_FEATURE_NAMES` in `main.py`
in length and order.

**Response:**
```json
{
  "request_id": "REQ-00123",
  "lga": "Ikeja",
  "area": "Opebi",
  "demand_probability": 0.73,
  "demand_class": "Likely Demand",
  "assigned_picker": "P005",
  "match_score": 0.95,
  "top_matches": [
    {"Picker_no": "P005", "Lga": "Ikeja", "Area": "Opebi", "Match_Score": 0.95},
    {"Picker_no": "P004", "Lga": "Ikeja", "Area": "Opebi", "Match_Score": 0.94}
  ]
}
```

## Deployment notes

- CORS is currently wide open (`allow_origins=["*"]`) so the website can
  call it from the browser during testing. **Lock this down** to the
  real production domain(s) in `main.py` before going live.
- The picker roster (`pickers_dataset_.csv`) is loaded once at startup.
  If pickers are added/removed frequently, either:
  - restart the service after updating the CSV, or
  - swap `PICKERS_CSV_PATH` for a live database query and reload
    periodically.
- Environment variables `MODEL_PATH` and `PICKERS_CSV_PATH` let you
  override the default file locations without touching code (useful for
  Docker/production configs).
- Suggested hosting: same EC2 box already running n8n (via Docker or a
  systemd service + reverse proxy), or a lightweight platform like
  Render/Railway if you want it isolated from that infrastructure.
