"""
FastAPI service for the Fraud-Spike Detector.

Exposes a single core endpoint: given a transaction (plus its recent
history context, pre-aggregated into features), return a fraud
probability, the top contributing factors, and the bounded action to take.

Run locally:
    uvicorn api:app --reload --port 8000

Then visit http://localhost:8000/docs for interactive API docs.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd
import joblib
import os

from features import FEATURE_COLUMNS
from decision_engine import decide
from explainability import explain_transaction

app = FastAPI(
    title="Fraud-Spike Detector API",
    description="Detects coordinated fraud patterns (card testing, bot signups, "
                 "fail-then-success rings) and returns an explainable, bounded decision.",
    version="1.0.0",
)

# Allow requests from any origin (e.g. a Streamlit Cloud dashboard on a
# different domain). Fine for a hackathon demo; a production deployment
# would restrict this to specific known origins.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

_model = None
_scaler = None
_feature_stats = None


def load_artifacts():
    global _model, _scaler, _feature_stats
    if _model is None:
        _model = joblib.load(os.path.join(MODEL_DIR, "mlp_model.pkl"))
        _scaler = joblib.load(os.path.join(MODEL_DIR, "mlp_scaler.pkl"))
        _feature_stats = joblib.load(os.path.join(MODEL_DIR, "feature_stats.pkl"))
    return _model, _scaler, _feature_stats


class TransactionFeatures(BaseModel):
    amount: float = Field(..., description="Transaction amount")
    txn_count_5min: float = Field(..., description="User's transaction count in trailing 5 minutes")
    txn_count_1h: float = Field(..., description="User's transaction count in trailing 1 hour")
    amount_zscore: float = Field(..., description="Z-score of amount vs this user's historical mean")
    is_tiny_amount: int = Field(..., description="1 if amount < 30, else 0")
    fail_rate_1h: float = Field(..., description="User's failure rate in trailing 1 hour")
    is_new_account: int = Field(..., description="1 if account age <= 3 days, else 0")
    account_age_days: float = Field(..., description="Account age in days")
    merchant_new_user_burst_10min: float = Field(
        ..., description="Count of new-account transactions at this merchant in trailing 10 min"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "amount": 12.50,
                "txn_count_5min": 8,
                "txn_count_1h": 22,
                "amount_zscore": -1.4,
                "is_tiny_amount": 1,
                "fail_rate_1h": 0.6,
                "is_new_account": 1,
                "account_age_days": 0,
                "merchant_new_user_burst_10min": 3,
            }
        }


class ScoreResponse(BaseModel):
    fraud_probability: float
    action: str
    reason: str
    top_contributing_factors: list[str]


@app.get("/")
def root():
    return {
        "service": "Fraud-Spike Detector API",
        "status": "running",
        "endpoints": ["/score", "/health", "/docs"],
    }


@app.get("/health")
def health():
    try:
        load_artifacts()
        return {"status": "ok", "model_loaded": True}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Model not loaded: {e}")


@app.post("/score", response_model=ScoreResponse)
def score_transaction(txn: TransactionFeatures):
    model, scaler, feature_stats = load_artifacts()

    row = txn.model_dump() if hasattr(txn, "model_dump") else txn.dict()
    X = pd.DataFrame([[row[f] for f in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    X_scaled = pd.DataFrame(scaler.transform(X), columns=FEATURE_COLUMNS)

    proba = model.predict_proba(X_scaled)[0, 1]
    decision = decide(proba)

    explanation = explain_transaction(
        row, scaler, feature_stats["means"], feature_stats["stds"]
    )

    return ScoreResponse(
        fraud_probability=decision["fraud_probability"],
        action=decision["action"],
        reason=decision["reason"],
        top_contributing_factors=explanation,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
