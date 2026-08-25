# Fraud-Spike Detector

**Razorpay AI Buildathon — Track 02: AI Risk Manager**

A working detector for coordinated fraud patterns on a payments platform,
with measured precision/recall on a held-out test set, an explainability
layer, and a bounded, auditable decision engine — not just a fraud score.

## The problem

Individual fraudulent transactions often look unremarkable on their own.
Fraud usually shows up as a *pattern* across several transactions: a burst
of tiny "card testing" charges, a wave of brand-new bot accounts hitting a
merchant at once, or a card retried repeatedly until one attempt succeeds.
This system detects three such patterns:

1. **Card-testing burst** — many small transactions from one user in a
   tight time window, mostly failing (testing stolen card numbers).
2. **Bot signup wave** — many brand-new accounts transacting at the same
   merchant within minutes of each other.
3. **Fail-then-success ring** — repeated failed attempts followed by a
   success, clustered on a small set of cards/users.

## Architecture

```
Raw transactions
      │
      ▼
Feature engineering (src/features.py)
  - rolling velocity (5min / 1hr windows)
  - amount z-score vs user history
  - failure rate clustering
  - account age / new-account signal
  - merchant-level new-user burst detection
      │
      ▼
Model (src/mlp_model.py)
  - MLP neural network (32→16 hidden units)
  - trained with class-imbalance handling (minority upsampling)
  - baseline: logistic regression (src/baseline_model.py), for comparison
      │
      ▼
Explainability (src/explainability.py)
  - permutation importance (global)
  - per-transaction top-3 contributing factors (z-score based)
      │
      ▼
Decision engine (src/decision_engine.py)
  - fraud_probability < 0.30  -> ALLOW
  - 0.30 <= probability < 0.85 -> FLAG_FOR_HUMAN_REVIEW
  - fraud_probability >= 0.85 -> AUTO_BLOCK
      │
      ▼
Backend API (src/api.py, FastAPI)
      │
      ▼
Frontend dashboard (src/dashboard.py, Streamlit)
  - "Try Your Own Transaction" tab calls the live API (POST /score),
    mirroring how a real checkout integration would call this service
  - "Live Feed Demo" tab scores the batch test set via the model directly
    (bypassing per-row API calls purely for demo responsiveness)
```

**Why the dashboard calls the API for single-transaction scoring:** this is
the real integration point — in production, a checkout or risk pipeline
would call exactly this endpoint per transaction. The batch "Live Feed
Demo" view uses the model directly instead of looping HTTP calls per row,
which is a reasonable performance trade-off for a demo UI, not a
architectural shortcut for the actual scoring path.

**Why this decision boundary:** only high-confidence signal triggers an
automatic block. Everything ambiguous is routed to a human review queue
with its top contributing factors attached — the system never silently
lets a likely-fraud transaction through, and never auto-blocks a possibly
legitimate user on weak signal. This is the "every money action explainable,
bounded and gated" requirement in practice, applied to a risk-detection
context.

## Data

Real fraud-labeled transaction data isn't available for a hackathon
project, so this uses a synthetic generator (`src/generate_data.py`) that:

- Simulates ~6,000 baseline "normal" transactions across 800 users
- Injects the three fraud patterns above (858 fraud transactions,
  ~12% of the full dataset — deliberately not a toy 50/50 split)
- **Also injects "hard negative" legitimate transactions** that share
  surface features with fraud (flash-sale shoppers making rapid small
  purchases, honest customers retrying a declined card) — without these,
  the fraud patterns are trivially separable and the metrics look
  artificially perfect, which isn't honest or useful
- Splits **by time**, not randomly: transactions from the first 10 days
  are used for training, the last 4 days are a held-out test set,
  mimicking a real deployment where you train on the past and evaluate
  on the future

Full data generation methodology is in `src/generate_data.py` — every
pattern's construction logic is visible and auditable.

## Results (held-out test set, never used for tuning)

| Model | Precision | Recall | F1 | False Positive Rate |
|---|---|---|---|---|
| Baseline (Logistic Regression) | 0.865 | 1.000 | 0.928 | 2.21% |
| **Main model (MLP)** | **0.977** | **0.996** | **0.987** | **0.33%** |

- Recall by fraud type (main model): card-testing burst 99.2%,
  bot signup wave 100%, fail-then-success ring 100%.
- **Estimated friction cost** (legitimate users wrongly flagged): the MLP
  model reduces this by ~85% versus the baseline (₹90 vs ₹600 on this
  test set, at an estimated ₹15 review cost per false flag).
- The one recall miss and one false-positive case are logged and
  discussed in `outputs/evaluation_results.json` and demoed in the
  pitch video — not hidden.

Run `python src/evaluate.py` to reproduce these numbers exactly.

## Explainability

Global feature importance (permutation, scored on F1) shows account age
and new-account status as the dominant signals, followed by recent
failure rate and transaction velocity — consistent with how these fraud
patterns are actually constructed. Every individual flagged transaction
also gets a plain-language explanation of its top 3 contributing factors,
surfaced via the API and dashboard.

## What happens when it's wrong

The system is deliberately conservative: transactions in the ambiguous
mid-confidence band are never auto-blocked. They're routed to
`FLAG_FOR_HUMAN_REVIEW` with the model's reasoning attached, so a human
makes the final call instead of the system silently failing open (fraud
gets through) or failing closed (a legitimate user gets blocked). See
`show_one_failure_case()` in `src/evaluate.py` for a concrete example
from the test set.

## Project structure

```
fraud-spike-detector/
├── data/                  # generated synthetic data (train/test CSVs)
├── models/                # trained model artifacts (.pkl)
├── outputs/               # evaluation results, feature importance
├── src/
│   ├── generate_data.py   # synthetic data generator
│   ├── features.py        # feature engineering
│   ├── baseline_model.py  # logistic regression baseline
│   ├── mlp_model.py       # main neural network model
│   ├── explainability.py  # permutation importance + per-txn explanation
│   ├── decision_engine.py # probability -> bounded action
│   ├── evaluate.py        # honest evaluation on held-out set
│   ├── api.py              # FastAPI service
│   └── dashboard.py        # Streamlit demo dashboard
├── requirements.txt
└── README.md
```

## Running it

```bash
pip install -r requirements.txt
cd src

# 1. Generate data
python generate_data.py

# 2. Build features
python features.py

# 3. Train both models
python baseline_model.py
python mlp_model.py

# 4. Evaluate honestly on held-out data
python evaluate.py

# 5. Compute explainability artifacts
python explainability.py

# 6a. Run the API (backend) -- start this FIRST
uvicorn api:app --reload --port 8000
# then visit http://localhost:8000/docs

# 6b. In a SEPARATE terminal, run the dashboard (frontend)
streamlit run dashboard.py
# the "Try Your Own Transaction" tab calls the API above, so it must
# already be running for that tab to work
```

## Known limitations

- Trained on synthetic data, not real transaction data — real-world
  fraud patterns are messier and this system hasn't been validated
  against them.
- Only covers three fraud pattern types; a production system would need
  continuous pattern discovery, not a fixed set of generators.
- The MLP is a feature-based model, not a sequence model over raw
  transaction streams — a PyTorch LSTM/Transformer over raw sequences is
  a natural next step for capturing more subtle temporal patterns.
- Decision thresholds (0.30 / 0.85) were chosen for a sensible
  precision/recall trade-off on this dataset, not calibrated against a
  real cost-of-fraud vs cost-of-friction analysis.

## What's next with more time

- Swap in a PyTorch LSTM over raw transaction sequences per user/merchant
- Add a feedback loop: human review outcomes retrain the model
- Calibrate decision thresholds against real fraud-loss and friction-cost
  data instead of dataset-level precision/recall trade-offs
- Extend to a fourth pattern: cross-merchant abuse rings (same
  card/device across multiple merchants)
