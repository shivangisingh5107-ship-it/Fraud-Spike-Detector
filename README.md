# Fraud-Spike Detector

**Razorpay AI Buildathon — Track 02: AI Risk Manager**

A working detector for coordinated fraud patterns on a payments platform,
with measured precision/recall on a held-out test set, an explainability
layer, a bounded, auditable decision engine, and an LLM-powered **AI Risk
Analyst** chat grounded via retrieval (RAG) over the system's own data —
not just a fraud score in a notebook.

**What's new since the first version:** a security-operations-center-style
dashboard (dark theme, live action badges, gauge charts), a RAG-based AI
Risk Analyst chatbot that answers questions strictly grounded in this
project's own architecture/metrics/transaction data (upgrades to Claude
when an API key is set, degrades gracefully to a deterministic grounded
template otherwise so the demo never breaks without internet), and a
pytest suite covering decision-boundary and feature-engineering edge
cases.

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
Frontend dashboard (src/dashboard.py, Streamlit — 5 tabs)
  - Overview        -> headline metrics, architecture, action mix
  - Live Feed        -> filterable/sortable scored transaction stream
  - Try a Transaction -> calls the live API (POST /score), mirroring how
                        a real checkout integration would call this
                        service; gauge-chart result + top factors
  - AI Risk Analyst  -> RAG chatbot, see below
  - Model Metrics    -> baseline vs. main model, recall by fraud type,
                        global feature importance, friction-cost impact

AI Risk Analyst (src/risk_analyst.py)
  - Retrieval: TF-IDF + cosine similarity over a local knowledge base
    built from this project's own README/architecture text, evaluation
    results, feature importance, decision thresholds, and a sample of
    scored test transactions (including flagged misses/false positives)
  - Generation: if ANTHROPIC_API_KEY is set, retrieved chunks are passed
    as grounding context to Claude, instructed not to state anything
    outside that context; if unset, a deterministic template synthesizer
    produces a grounded answer with no external call at all
  - Every answer's retrieved sources are shown in an expander in the UI,
    so a panelist can verify the answer isn't invented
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

## AI Risk Analyst (LLM + RAG)

Beyond scoring individual transactions, the dashboard includes a chat tab
where a risk analyst can ask questions in plain language and get answers
grounded in this system's own data — not general fraud-domain knowledge
the LLM might otherwise hallucinate:

- *"How does the decision engine avoid blocking legitimate users?"*
- *"How accurate is the model vs. the baseline?"*
- *"What's the strongest fraud signal and why?"*
- *"Show me a transaction the model got wrong."*

**Why retrieval, not just a system prompt with the README pasted in:** as
this project's knowledge base grows (more evaluation runs, more scored
transactions), a fixed prompt stops scaling. Retrieval means only the
handful of chunks relevant to *this specific question* get passed to the
model, keeping answers focused and reducing the chance of the LLM
blending in irrelevant context.

**Why it still works with zero API keys:** retrieval itself (TF-IDF +
cosine similarity, via scikit-learn) runs entirely locally and requires
no external calls. Generation has two paths: with `ANTHROPIC_API_KEY` set,
retrieved chunks go to Claude as grounding context with an explicit
instruction not to state anything outside that context; without a key,
a deterministic template synthesizer produces an answer from the same
retrieved chunks. Both paths are inspectable — every answer in the UI
has an expander showing exactly which chunks it was grounded in.

See `src/risk_analyst.py` for the ~250-line implementation (no vector DB,
no LangChain — small enough to read and defend line-by-line live).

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
│   ├── risk_analyst.py    # RAG knowledge base, retrieval, LLM/template generation
│   ├── api.py              # FastAPI service
│   ├── dashboard.py        # Streamlit dashboard (5 tabs incl. AI Risk Analyst)
│   └── test_core.py        # pytest: decision boundaries, feature edge cases, RAG
├── .env.example           # ANTHROPIC_API_KEY / CLAUDE_MODEL / API_URL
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
# the "Try a Transaction" tab calls the API above, so it must already be
# running for that tab to work. The "AI Risk Analyst" tab works
# independently of the API -- it queries the model/data artifacts and
# (optionally) Claude directly.

# 7. (Optional) Enable Claude-generated answers in the AI Risk Analyst tab
cp ../.env.example ../.env
# then set ANTHROPIC_API_KEY=sk-ant-... in .env
# without this, the analyst still works via a grounded template fallback

# 8. Run the test suite
pytest test_core.py -v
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
