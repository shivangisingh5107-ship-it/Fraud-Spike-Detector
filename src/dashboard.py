"""
Streamlit dashboard for the Fraud-Spike Detector.

Run locally:
    streamlit run dashboard.py

Shows: a feed of test transactions, which ones get flagged, why, and what
action was taken -- this is the visual you'll screen-record for the pitch
video.
"""

import streamlit as st
import pandas as pd
import joblib
import os
import requests
from features import FEATURE_COLUMNS
from decision_engine import decide
from explainability import explain_transaction

# API_URL comes from an environment variable so this works both locally
# (defaults to localhost) and when deployed (set API_URL to your deployed
# backend's URL, e.g. https://your-api.onrender.com)
API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
try:
    API_URL = st.secrets.get("API_URL", API_URL)
except Exception:
    pass  # no secrets.toml locally (normal when running on your own machine)

st.set_page_config(page_title="Fraud-Spike Detector", layout="wide")

st.title("🛡️ Fraud-Spike Detector")
st.caption("AI Risk Manager — Razorpay AI Buildathon")

# Build paths relative to this file's location, not the current working
# directory -- Streamlit Cloud runs the app from the repo root, while
# running `streamlit run dashboard.py` locally from inside src/ has a
# different working directory. This makes both work.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "..", "models")
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
OUTPUTS_DIR = os.path.join(BASE_DIR, "..", "outputs")


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODELS_DIR, "mlp_model.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "mlp_scaler.pkl"))
    stats = joblib.load(os.path.join(MODELS_DIR, "feature_stats.pkl"))
    return model, scaler, stats


@st.cache_data
def load_test_data():
    return pd.read_csv(os.path.join(DATA_DIR, "transactions_test_features.csv"))


model, scaler, stats = load_artifacts()
test_df = load_test_data()

tab1, tab2, tab3 = st.tabs(["📊 Live Feed Demo", "🔬 Try Your Own Transaction", "📈 Model Metrics"])

with tab1:
    st.subheader("Transaction feed (held-out test set)")
    st.caption(
        "This batch view scores locally via the model directly (not one API "
        "call per row) for speed — the backend API is used for the single-"
        "transaction flow in the next tab, which mirrors how a real checkout "
        "integration would call it."
    )
    n_show = st.slider("Number of transactions to show", 10, 200, 50)

    sample = test_df.sample(n=min(n_show, len(test_df)), random_state=1).reset_index(drop=True)

    X = pd.DataFrame(scaler.transform(sample[FEATURE_COLUMNS]), columns=FEATURE_COLUMNS)
    probas = model.predict_proba(X)[:, 1]
    sample["fraud_probability"] = probas
    sample["action"] = [decide(p)["action"] for p in probas]

    def highlight_action(row):
        color = {"ALLOW": "", "FLAG_FOR_HUMAN_REVIEW": "background-color: #fff3cd",
                 "AUTO_BLOCK": "background-color: #f8d7da"}
        return [color.get(row["action"], "")] * len(row)

    display_cols = ["transaction_id", "user_id", "merchant_id", "amount", "status",
                     "account_age_days", "fraud_probability", "action", "label", "fraud_type"]
    styled = sample[display_cols].style.apply(highlight_action, axis=1).format(
        {"fraud_probability": "{:.3f}"})
    st.dataframe(styled, use_container_width=True, height=500)

    col1, col2, col3 = st.columns(3)
    col1.metric("Auto-blocked", int((sample["action"] == "AUTO_BLOCK").sum()))
    col2.metric("Flagged for review", int((sample["action"] == "FLAG_FOR_HUMAN_REVIEW").sum()))
    col3.metric("Allowed", int((sample["action"] == "ALLOW").sum()))

with tab2:
    st.subheader("Score a custom transaction")
    st.caption("This calls the live backend API (`POST /score`) — not a local model shortcut.")

    api_status = None
    try:
        health = requests.get(f"{API_URL}/health", timeout=2)
        api_status = health.status_code == 200
    except requests.exceptions.RequestException:
        api_status = False

    if not api_status:
        st.error(
            "⚠️ Backend API is not reachable at "
            f"`{API_URL}`. Start it in another terminal with:\n\n"
            "```\ncd src\nuvicorn api:app --reload --port 8000\n```"
        )
    else:
        st.success(f"✅ Connected to backend API at {API_URL}")

    c1, c2, c3 = st.columns(3)
    with c1:
        amount = st.number_input("Amount (₹)", value=15.0)
        txn_5min = st.number_input("Transactions in last 5 min", value=8)
        txn_1h = st.number_input("Transactions in last 1 hr", value=20)
    with c2:
        amount_z = st.number_input("Amount z-score vs user history", value=-1.5)
        is_tiny = st.selectbox("Is tiny amount (<₹30)?", [1, 0])
        fail_rate = st.slider("Failure rate (last 1hr)", 0.0, 1.0, 0.5)
    with c3:
        is_new = st.selectbox("Is new account (≤3 days)?", [1, 0])
        acct_age = st.number_input("Account age (days)", value=0)
        merchant_burst = st.number_input("New-user burst at merchant (10min)", value=2)

    if st.button("Score transaction", type="primary", disabled=not api_status):
        row = {
            "amount": amount, "txn_count_5min": txn_5min, "txn_count_1h": txn_1h,
            "amount_zscore": amount_z, "is_tiny_amount": is_tiny, "fail_rate_1h": fail_rate,
            "is_new_account": is_new, "account_age_days": acct_age,
            "merchant_new_user_burst_10min": merchant_burst,
        }

        try:
            response = requests.post(f"{API_URL}/score", json=row, timeout=5)
            response.raise_for_status()
            decision = response.json()

            action_color = {"ALLOW": "green", "FLAG_FOR_HUMAN_REVIEW": "orange", "AUTO_BLOCK": "red"}
            st.markdown(f"### Result: :{action_color[decision['action']]}[{decision['action']}]")
            st.write(f"**Fraud probability:** {decision['fraud_probability']:.3f}")
            st.write(f"**Reason:** {decision['reason']}")
            st.write("**Top contributing factors:**")
            for e in decision["top_contributing_factors"]:
                st.write(f"- {e}")

            with st.expander("Raw API response"):
                st.json(decision)

        except requests.exceptions.RequestException as e:
            st.error(f"API call failed: {e}")

with tab3:
    st.subheader("Model performance on held-out test set")
    try:
        import json
        with open(os.path.join(OUTPUTS_DIR, "evaluation_results.json")) as f:
            results = json.load(f)
        for r in results:
            st.markdown(f"**{r['model_name']}**")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Precision", f"{r['precision']:.3f}")
            c2.metric("Recall", f"{r['recall']:.3f}")
            c3.metric("F1", f"{r['f1']:.3f}")
            c4.metric("False Positive Rate", f"{r['false_positive_rate_pct']}%")
            st.write(f"Estimated friction cost: ₹{r['estimated_friction_cost_inr']:,}")
            st.divider()
    except FileNotFoundError:
        st.warning("Run `python evaluate.py` first to generate metrics.")

    try:
        importance_df = pd.read_csv(os.path.join(OUTPUTS_DIR, "feature_importance.csv"))
        st.subheader("Global feature importance")
        st.bar_chart(importance_df.set_index("feature")["importance_mean"])
    except FileNotFoundError:
        st.warning("Run `python explainability.py` first to generate feature importance.")
