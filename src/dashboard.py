"""
Streamlit dashboard for the Fraud-Spike Detector.

Run locally:
    streamlit run dashboard.py

Five views: an operations overview, a live transaction feed, a manual
transaction scorer, a RAG-based AI Risk Analyst chat, and model metrics.
Visual design follows a "security operations center" theme -- dark,
monospace-accented, status-driven -- because that's the actual context
this tool would be used in (a risk analyst watching a feed, not a
marketing dashboard).
"""

import json
import os

import joblib
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from decision_engine import decide
from features import FEATURE_COLUMNS
from risk_analyst import get_analyst

# --------------------------------------------------------------------------
# Config & paths
# --------------------------------------------------------------------------

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
try:
    API_URL = st.secrets.get("API_URL", API_URL)
except Exception:
    pass  # no secrets.toml locally -- normal

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "..", "models")
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
OUTPUTS_DIR = os.path.join(BASE_DIR, "..", "outputs")

st.set_page_config(
    page_title="Fraud-Spike Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------------------------------
# Theme: dark "security operations center" palette + typography
# --------------------------------------------------------------------------

BG = "#0B0F17"
PANEL = "#121826"
PANEL_2 = "#161F30"
BORDER = "#232B3D"
TEXT = "#E7ECF3"
MUTED = "#8B97AC"
TEAL = "#2DD4BF"      # brand / allow
AMBER = "#FFB454"     # review
CORAL = "#FF5470"     # block / danger
GRID = "#1C2434"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
}}

.stApp {{
    background:
        radial-gradient(1200px 600px at 10% -10%, rgba(45,212,191,0.06), transparent),
        radial-gradient(1000px 500px at 100% 0%, rgba(255,84,112,0.05), transparent),
        {BG};
    color: {TEXT};
}}

section[data-testid="stSidebar"] {{ background: {PANEL}; }}

/* Hide default Streamlit chrome for a cleaner console feel */
#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}

/* Hero */
.rp-hero {{
    display: flex; align-items: center; justify-content: space-between;
    padding: 22px 28px; border-radius: 16px; margin-bottom: 22px;
    background: linear-gradient(135deg, {PANEL} 0%, {PANEL_2} 100%);
    border: 1px solid {BORDER};
}}
.rp-hero h1 {{
    font-size: 1.6rem; margin: 0; font-weight: 700; letter-spacing: -0.01em;
}}
.rp-hero p {{ margin: 4px 0 0 0; color: {MUTED}; font-size: 0.92rem; }}
.rp-pulse {{
    display: flex; align-items: center; gap: 8px;
    font-family: 'JetBrains Mono', monospace; font-size: 0.78rem;
    color: {TEAL}; border: 1px solid {TEAL}44; padding: 6px 12px;
    border-radius: 999px; background: {TEAL}0d;
}}
.rp-dot {{
    width: 8px; height: 8px; border-radius: 50%; background: {TEAL};
    box-shadow: 0 0 0 0 {TEAL}77; animation: rp-ping 1.8s infinite;
}}
@keyframes rp-ping {{
    0%   {{ box-shadow: 0 0 0 0 {TEAL}66; }}
    70%  {{ box-shadow: 0 0 0 8px {TEAL}00; }}
    100% {{ box-shadow: 0 0 0 0 {TEAL}00; }}
}}

/* Stat cards */
.rp-card {{
    background: {PANEL}; border: 1px solid {BORDER}; border-radius: 14px;
    padding: 16px 18px; height: 100%;
}}
.rp-card .label {{
    font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;
    color: {MUTED}; margin-bottom: 6px;
}}
.rp-card .value {{
    font-family: 'JetBrains Mono', monospace; font-size: 1.7rem; font-weight: 700;
}}
.rp-card .delta {{ font-size: 0.78rem; margin-top: 4px; }}
.rp-teal {{ color: {TEAL}; }} .rp-amber {{ color: {AMBER}; }} .rp-coral {{ color: {CORAL}; }} .rp-muted {{ color: {MUTED}; }}

/* Section headers */
.rp-section {{
    font-size: 0.95rem; font-weight: 600; color: {TEXT};
    margin: 6px 0 10px 0; display: flex; align-items: center; gap: 8px;
}}
.rp-section .rp-line {{ flex: 1; height: 1px; background: {BORDER}; }}

/* Action badges */
.rp-badge {{
    font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; font-weight: 600;
    padding: 3px 10px; border-radius: 999px; display: inline-block;
    letter-spacing: 0.03em;
}}
.rp-badge-allow {{ background: {TEAL}1a; color: {TEAL}; border: 1px solid {TEAL}44; }}
.rp-badge-review {{ background: {AMBER}1a; color: {AMBER}; border: 1px solid {AMBER}44; }}
.rp-badge-block {{ background: {CORAL}1a; color: {CORAL}; border: 1px solid {CORAL}44; }}

/* Chat bubbles */
.rp-source {{
    font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: {MUTED};
    border-left: 2px solid {TEAL}55; padding: 4px 10px; margin: 4px 0;
}}

/* Tabs */
button[data-baseweb="tab"] {{
    font-family: 'Inter', sans-serif; font-weight: 600; font-size: 0.88rem;
}}
div[data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {BORDER}; }}

/* Inputs */
.stTextInput input, .stNumberInput input, .stSelectbox div, .stSlider {{
    font-family: 'JetBrains Mono', monospace !important;
}}

/* DataFrame */
[data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 10px; overflow: hidden; }}

hr {{ border-color: {BORDER}; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=TEXT, family="Inter"),
    margin=dict(l=10, r=10, t=40, b=10),
)


# --------------------------------------------------------------------------
# Cached loaders
# --------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading model artifacts…")
def load_artifacts():
    model = joblib.load(os.path.join(MODELS_DIR, "mlp_model.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "mlp_scaler.pkl"))
    stats = joblib.load(os.path.join(MODELS_DIR, "feature_stats.pkl"))
    return model, scaler, stats


@st.cache_data(show_spinner="Loading test transactions…")
def load_test_data():
    return pd.read_csv(os.path.join(DATA_DIR, "transactions_test_features.csv"))


@st.cache_data(show_spinner=False)
def score_dataframe(_model, _scaler, df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(_scaler.transform(df[FEATURE_COLUMNS]), columns=FEATURE_COLUMNS)
    proba = _model.predict_proba(X)[:, 1]
    out = df.copy()
    out["fraud_probability"] = proba
    out["action"] = [decide(p)["action"] for p in proba]
    return out


@st.cache_resource(show_spinner="Warming up the AI Risk Analyst index…")
def load_analyst():
    return get_analyst()


def badge(action: str) -> str:
    cls = {"ALLOW": "rp-badge-allow", "FLAG_FOR_HUMAN_REVIEW": "rp-badge-review",
           "AUTO_BLOCK": "rp-badge-block"}.get(action, "")
    label = {"ALLOW": "ALLOW", "FLAG_FOR_HUMAN_REVIEW": "REVIEW", "AUTO_BLOCK": "BLOCK"}.get(action, action)
    return f'<span class="rp-badge {cls}">{label}</span>'


def stat_card(label: str, value: str, delta: str = "", color: str = "rp-teal"):
    st.markdown(f"""
    <div class="rp-card">
        <div class="label">{label}</div>
        <div class="value">{value}</div>
        <div class="delta {color}">{delta}</div>
    </div>
    """, unsafe_allow_html=True)


def section(title: str):
    st.markdown(f'<div class="rp-section">{title}<div class="rp-line"></div></div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Hero
# --------------------------------------------------------------------------

model, scaler, feature_stats = load_artifacts()
test_df = load_test_data()
scored_df = score_dataframe(model, scaler, test_df)

st.markdown(f"""
<div class="rp-hero">
    <div>
        <h1>🛡️ Fraud-Spike Detector</h1>
        <p>AI Risk Manager · Razorpay AI Buildathon &nbsp;·&nbsp;
           explainable, bounded fraud decisions in real time</p>
    </div>
    <div class="rp-pulse"><span class="rp-dot"></span> LIVE &nbsp;·&nbsp; {len(scored_df):,} txns indexed</div>
</div>
""", unsafe_allow_html=True)

tab_overview, tab_feed, tab_score, tab_chat, tab_metrics = st.tabs(
    ["🏠  Overview", "📡  Live Feed", "🔎  Try a Transaction", "🧠  AI Risk Analyst", "📈  Model Metrics"]
)

# --------------------------------------------------------------------------
# Overview
# --------------------------------------------------------------------------

with tab_overview:
    with open(os.path.join(OUTPUTS_DIR, "evaluation_results.json")) as f:
        eval_results = json.load(f)
    mlp_res = next(r for r in eval_results if "MLP" in r["model_name"] or "Main" in r["model_name"])
    base_res = next(r for r in eval_results if "Baseline" in r["model_name"])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        stat_card("Recall (fraud caught)", f"{mlp_res['recall']*100:.1f}%",
                   f"vs {base_res['recall']*100:.1f}% baseline", "rp-teal")
    with c2:
        stat_card("Precision", f"{mlp_res['precision']*100:.1f}%",
                   f"vs {base_res['precision']*100:.1f}% baseline", "rp-teal")
    with c3:
        friction_drop = 100 * (1 - mlp_res["estimated_friction_cost_inr"] / max(base_res["estimated_friction_cost_inr"], 1))
        stat_card("Friction cost", f"₹{mlp_res['estimated_friction_cost_inr']:,}",
                   f"↓ {friction_drop:.0f}% vs baseline (₹{base_res['estimated_friction_cost_inr']:,})", "rp-amber")
    with c4:
        stat_card("False positive rate", f"{mlp_res['false_positive_rate_pct']}%",
                   f"vs {base_res['false_positive_rate_pct']}% baseline", "rp-coral")

    st.write("")
    left, right = st.columns([1.3, 1])
    with left:
        section("How a decision gets made")
        st.markdown(f"""
        <div class="rp-card" style="line-height:1.9;">
        <b>1. Feature engineering</b> &nbsp;<span class="rp-muted">— rolling velocity (5-min / 1-hr), amount z-score
        vs. user history, failure-rate clustering, account age, merchant-level new-user bursts</span><br>
        <b>2. Model</b> &nbsp;<span class="rp-muted">— MLP neural net (32→16), trained with class-imbalance handling,
        benchmarked against a logistic-regression baseline</span><br>
        <b>3. Explainability</b> &nbsp;<span class="rp-muted">— permutation importance (global) + top-3 contributing
        factors per transaction</span><br>
        <b>4. Decision engine</b> &nbsp;<span class="rp-muted">— probability → {badge("ALLOW")} below 0.30,
        {badge("FLAG_FOR_HUMAN_REVIEW")} 0.30–0.85, {badge("AUTO_BLOCK")} above 0.85</span>
        </div>
        """, unsafe_allow_html=True)

        section("Fraud patterns this system detects")
        p1, p2, p3 = st.columns(3)
        for col, title, desc in [
            (p1, "Card-testing burst", "Many tiny, mostly-failing transactions from one user, rapid-fire."),
            (p2, "Bot signup wave", "Dozens of brand-new accounts hitting one merchant within minutes."),
            (p3, "Fail-then-success ring", "Repeated failures then a success, clustered on few cards/users."),
        ]:
            with col:
                st.markdown(f"""<div class="rp-card"><b>{title}</b><br>
                <span class="rp-muted" style="font-size:0.85rem;">{desc}</span></div>""",
                unsafe_allow_html=True)

    with right:
        section("Action mix — held-out test set")
        counts = scored_df["action"].value_counts().reindex(
            ["ALLOW", "FLAG_FOR_HUMAN_REVIEW", "AUTO_BLOCK"]).fillna(0)
        fig = go.Figure(go.Pie(
            labels=["Allow", "Review", "Block"], values=counts.values, hole=0.62,
            marker=dict(colors=[TEAL, AMBER, CORAL]),
            textfont=dict(color=TEXT), sort=False,
        ))
        fig.update_layout(**PLOTLY_LAYOUT, height=280, showlegend=True,
                           legend=dict(orientation="h", y=-0.1))
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(f"""
        <div class="rp-card">
        <span class="rp-muted" style="font-size:0.85rem;">
        Ambiguous cases are never silently auto-approved and never
        auto-blocked on weak signal — they're routed to a human review
        queue with the model's reasoning attached. Ask the
        <b>AI Risk Analyst</b> tab for specific examples of catches or misses.
        </span></div>
        """, unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Live Feed
# --------------------------------------------------------------------------

with tab_feed:
    section("Transaction feed (held-out test set)")
    st.caption(
        "Scored in batch, directly via the model — the backend API is used "
        "for the single-transaction flow in **Try a Transaction**, mirroring "
        "how a real checkout integration would call it."
    )

    fc1, fc2, fc3 = st.columns([2, 2, 3])
    with fc1:
        n_show = st.slider("Rows to show", 10, 200, 50)
    with fc2:
        action_filter = st.multiselect(
            "Filter by action", ["ALLOW", "FLAG_FOR_HUMAN_REVIEW", "AUTO_BLOCK"],
            default=["ALLOW", "FLAG_FOR_HUMAN_REVIEW", "AUTO_BLOCK"],
        )
    with fc3:
        sort_by_risk = st.checkbox("Sort by fraud probability (highest first)", value=False)

    view = scored_df[scored_df["action"].isin(action_filter)]
    view = view.sort_values("fraud_probability", ascending=False) if sort_by_risk else view.sample(
        n=min(n_show, len(view)), random_state=1)
    view = view.head(n_show).reset_index(drop=True)

    m1, m2, m3 = st.columns(3)
    m1.markdown(f'<div class="rp-card"><div class="label">Auto-blocked</div>'
                f'<div class="value rp-coral">{int((view.action=="AUTO_BLOCK").sum())}</div></div>',
                unsafe_allow_html=True)
    m2.markdown(f'<div class="rp-card"><div class="label">Flagged for review</div>'
                f'<div class="value rp-amber">{int((view.action=="FLAG_FOR_HUMAN_REVIEW").sum())}</div></div>',
                unsafe_allow_html=True)
    m3.markdown(f'<div class="rp-card"><div class="label">Allowed</div>'
                f'<div class="value rp-teal">{int((view.action=="ALLOW").sum())}</div></div>',
                unsafe_allow_html=True)

    st.write("")
    display_cols = ["transaction_id", "user_id", "merchant_id", "amount", "status",
                     "account_age_days", "fraud_probability", "action", "label", "fraud_type"]
    table = view[display_cols].copy()
    table["fraud_probability"] = table["fraud_probability"].round(3)
    table["action"] = table["action"].map(
        {"ALLOW": "🟢 ALLOW", "FLAG_FOR_HUMAN_REVIEW": "🟡 REVIEW", "AUTO_BLOCK": "🔴 BLOCK"})
    st.dataframe(table, use_container_width=True, height=460, hide_index=True)

# --------------------------------------------------------------------------
# Try a Transaction
# --------------------------------------------------------------------------

with tab_score:
    section("Score a custom transaction — live API call")
    st.caption("Calls the running backend at `POST /score` — not a local model shortcut.")

    api_status = None
    try:
        health = requests.get(f"{API_URL}/health", timeout=2)
        api_status = health.status_code == 200
    except requests.exceptions.RequestException:
        api_status = False

    if not api_status:
        st.error(
            f"⚠️ Backend API not reachable at `{API_URL}`. Start it with:\n\n"
            "```bash\ncd src\nuvicorn api:app --reload --port 8000\n```"
        )
    else:
        st.success(f"✅ Connected to backend API at {API_URL}")

    form_col, result_col = st.columns([1.1, 1])

    with form_col:
        c1, c2, c3 = st.columns(3)
        with c1:
            amount = st.number_input("Amount (₹)", value=15.0)
            txn_5min = st.number_input("Txns in last 5 min", value=8)
            txn_1h = st.number_input("Txns in last 1 hr", value=20)
        with c2:
            amount_z = st.number_input("Amount z-score vs history", value=-1.5)
            is_tiny = st.selectbox("Tiny amount (<₹30)?", [1, 0])
            fail_rate = st.slider("Failure rate (last 1hr)", 0.0, 1.0, 0.5)
        with c3:
            is_new = st.selectbox("New account (≤3 days)?", [1, 0])
            acct_age = st.number_input("Account age (days)", value=0)
            merchant_burst = st.number_input("New-user burst at merchant", value=2)

        score_clicked = st.button("⚡ Score transaction", type="primary",
                                   disabled=not api_status, use_container_width=True)

    with result_col:
        if score_clicked:
            row = {
                "amount": amount, "txn_count_5min": txn_5min, "txn_count_1h": txn_1h,
                "amount_zscore": amount_z, "is_tiny_amount": is_tiny, "fail_rate_1h": fail_rate,
                "is_new_account": is_new, "account_age_days": acct_age,
                "merchant_new_user_burst_10min": merchant_burst,
            }
            try:
                with st.spinner("Scoring…"):
                    response = requests.post(f"{API_URL}/score", json=row, timeout=5)
                    response.raise_for_status()
                    dec = response.json()

                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=dec["fraud_probability"] * 100,
                    number={"suffix": "%", "font": {"color": TEXT}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": MUTED},
                        "bar": {"color": {"ALLOW": TEAL, "FLAG_FOR_HUMAN_REVIEW": AMBER,
                                           "AUTO_BLOCK": CORAL}[dec["action"]]},
                        "bgcolor": PANEL,
                        "steps": [
                            {"range": [0, 30], "color": f"{TEAL}22"},
                            {"range": [30, 85], "color": f"{AMBER}22"},
                            {"range": [85, 100], "color": f"{CORAL}22"},
                        ],
                    },
                ))
                fig.update_layout(**PLOTLY_LAYOUT, height=230)
                st.plotly_chart(fig, use_container_width=True)

                st.markdown(badge(dec["action"]), unsafe_allow_html=True)
                st.write(f"**Reason:** {dec['reason']}")
                st.write("**Top contributing factors:**")
                for e in dec["top_contributing_factors"]:
                    st.markdown(f"- {e}")

                with st.expander("Raw API response"):
                    st.json(dec)

            except requests.exceptions.RequestException as e:
                st.error(f"API call failed: {e}")
        else:
            st.markdown(f"""
            <div class="rp-card" style="text-align:center; padding:40px 20px;">
            <span class="rp-muted">Fill in the transaction on the left and hit
            <b>Score transaction</b> to see the fraud probability, the bounded
            decision, and the top contributing factors.</span>
            </div>
            """, unsafe_allow_html=True)

# --------------------------------------------------------------------------
# AI Risk Analyst — RAG chat
# --------------------------------------------------------------------------

with tab_chat:
    section("AI Risk Analyst — ask it about this system")
    llm_active = bool(os.environ.get("ANTHROPIC_API_KEY"))
    st.caption(
        ("🟢 Answering with Claude, grounded in retrieved context from this project's data."
         if llm_active else
         "🟡 No ANTHROPIC_API_KEY set — running on the built-in grounded template "
         "generator (still retrieval-based, just not LLM-phrased). Set the env var "
         "to upgrade answers to Claude.")
    )

    analyst = load_analyst()

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {"role": "assistant", "content": (
                "Hi, I'm the AI Risk Analyst. I can answer questions grounded in "
                "this system's own architecture, evaluation results, and scored "
                "test transactions — ask me things like *\"why was a transaction "
                "flagged instead of blocked\"* or *\"show me a missed fraud case.\""
            ), "sources": []}
        ]

    suggestions = [
        "How does the decision engine avoid blocking legitimate users?",
        "How accurate is the model vs. the baseline?",
        "What's the strongest fraud signal and why?",
        "Show me a transaction the model got wrong.",
    ]
    sc = st.columns(len(suggestions))
    clicked_suggestion = None
    for i, s in enumerate(suggestions):
        if sc[i].button(s, key=f"sugg_{i}", use_container_width=True):
            clicked_suggestion = s

    chat_box = st.container(height=420)
    with chat_box:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"], avatar="🧠" if msg["role"] == "assistant" else "🧑‍💻"):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander(f"📎 {len(msg['sources'])} retrieved source(s)"):
                        for c in msg["sources"]:
                            st.markdown(f'<div class="rp-source">[{c.doc_id}/{c.section}] {c.text}</div>',
                                        unsafe_allow_html=True)

    user_query = st.chat_input("Ask the AI Risk Analyst…") or clicked_suggestion

    if user_query:
        st.session_state.chat_history.append({"role": "user", "content": user_query, "sources": []})
        with chat_box:
            with st.chat_message("user", avatar="🧑‍💻"):
                st.markdown(user_query)
            with st.chat_message("assistant", avatar="🧠"):
                with st.spinner("Retrieving context and reasoning…"):
                    result = analyst.answer(user_query)
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander(f"📎 {len(result['sources'])} retrieved source(s)"):
                        for c in result["sources"]:
                            st.markdown(f'<div class="rp-source">[{c.doc_id}/{c.section}] {c.text}</div>',
                                        unsafe_allow_html=True)
        st.session_state.chat_history.append(
            {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
        )
        st.rerun()

# --------------------------------------------------------------------------
# Model Metrics
# --------------------------------------------------------------------------

with tab_metrics:
    section("Baseline vs. main model — held-out test set")

    metric_names = ["precision", "recall", "f1"]
    fig = go.Figure()
    for r, color in zip(eval_results, [MUTED, TEAL]):
        fig.add_trace(go.Bar(
            name=r["model_name"], x=[m.capitalize() for m in metric_names],
            y=[r[m] for m in metric_names], marker_color=color,
            text=[f"{r[m]:.3f}" for m in metric_names], textposition="outside",
        ))
    fig.update_layout(**PLOTLY_LAYOUT, height=360, barmode="group",
                       yaxis=dict(range=[0, 1.15], gridcolor=GRID),
                       legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        section("Recall by fraud type (main model)")
        by_type = scored_df[scored_df.label == 1].groupby("fraud_type")["action"].apply(
            lambda a: (a != "ALLOW").mean() * 100
        ).sort_values()
        fig2 = go.Figure(go.Bar(
            x=by_type.values, y=by_type.index, orientation="h",
            marker_color=TEAL, text=[f"{v:.1f}%" for v in by_type.values], textposition="outside",
        ))
        fig2.update_layout(**PLOTLY_LAYOUT, height=260, xaxis=dict(range=[0, 110], gridcolor=GRID))
        st.plotly_chart(fig2, use_container_width=True)

    with c2:
        section("Global feature importance")
        importance_df = pd.read_csv(os.path.join(OUTPUTS_DIR, "feature_importance.csv")).sort_values(
            "importance_mean")
        fig3 = go.Figure(go.Bar(
            x=importance_df["importance_mean"], y=importance_df["feature"], orientation="h",
            marker_color=AMBER,
        ))
        fig3.update_layout(**PLOTLY_LAYOUT, height=260, xaxis=dict(gridcolor=GRID))
        st.plotly_chart(fig3, use_container_width=True)

    section("Cost of false positives")
    cc1, cc2 = st.columns(2)
    with cc1:
        fig4 = go.Figure(go.Bar(
            x=[r["model_name"] for r in eval_results],
            y=[r["estimated_friction_cost_inr"] for r in eval_results],
            marker_color=[MUTED, CORAL],
            text=[f"₹{r['estimated_friction_cost_inr']:,}" for r in eval_results],
            textposition="outside",
        ))
        fig4.update_layout(**PLOTLY_LAYOUT, height=280, yaxis=dict(gridcolor=GRID, title="INR"))
        st.plotly_chart(fig4, use_container_width=True)
    with cc2:
        st.markdown(f"""
        <div class="rp-card" style="height:100%;">
        <span class="rp-muted">Estimated friction cost = false positives × ₹15
        review cost per wrongly flagged legitimate transaction. The main
        model cuts this by
        <b class="rp-teal">{100*(1 - mlp_res['estimated_friction_cost_inr']/max(base_res['estimated_friction_cost_inr'],1)):.0f}%</b>
        versus the baseline, on this held-out test set — without sacrificing
        recall (<b class="rp-teal">{mlp_res['recall']*100:.1f}%</b> vs
        <b>{base_res['recall']*100:.1f}%</b>).</span>
        </div>
        """, unsafe_allow_html=True)
