import json
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from app.features import build_features, FEATURES

ROOT = Path(__file__).resolve().parent.parent
model = joblib.load(ROOT / "model.joblib")
CUTS = json.load(open(ROOT / "band_cuts.json"))
BANDS = ["A (safest)", "B", "C", "D", "E (riskiest)"]

# Fail at startup, not on the first request, if the model doesn't match the features
assert model.n_features_in_ == len(FEATURES), "model and feature list disagree"
names = getattr(model, "feature_names_in_", None)
if names is not None:
    assert list(names) == FEATURES, "feature order differs from training"

app = FastAPI(title="KodiScore API", description="Synthetic-data demo of a rent-history risk score")


class TenantHistory(BaseModel):
    monthly_rent_kes: float = Field(gt=0)
    status: list[int] = Field(min_length=6, max_length=6, description="Months 1-6: 0 none, 1 partial, 2 full")
    amount_kes: list[float] = Field(min_length=6, max_length=6)
    days_late: list[float] = Field(min_length=6, max_length=6)

    @field_validator("status")
    @classmethod
    def status_ok(cls, v):
        if any(s not in (0, 1, 2) for s in v):
            raise ValueError("status values must be 0, 1 or 2")
        return v


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/score")
def score(t: TenantHistory):
    n_unpaid = sum(s == 0 for s in t.status)
    if n_unpaid >= 2:
        return {"default_probability": None, "rent_score": None,
            "band": "Out of range", "features": {}, "reasons": [],
            "note": f"{n_unpaid} of 6 months unpaid. The model saw at most 1 unpaid month "
                    "in training, so it cannot score this history reliably. "
                    "Treat as high risk and review manually.",
        }
    X = build_features([t.status], [t.amount_kes], [t.days_late], [t.monthly_rent_kes])
    p = float(model.predict_proba(X)[0, 1])
    band = BANDS[int(np.searchsorted(CUTS, p))]
    return {
        "default_probability": round(p, 3),
        "rent_score": int(round(300 + 550 * (1 - p))),
        "band": band,
        "features": X.iloc[0].round(3).to_dict(),
        "note": "Synthetic-data demo. Not for real credit decisions.",
    }
