"""
AI Risk Analyst — a retrieval-augmented (RAG) chat assistant over this
project's own knowledge: the architecture, the decision-engine logic,
held-out evaluation results, global feature importance, and a sample of
actual scored transactions from the test set.

Design goals, explicitly:
  1. Grounded, not hallucinated. Every answer is built from *retrieved*
     chunks (via TF-IDF + cosine similarity over a local knowledge base),
     never from the model's parametric memory of "fraud in general."
  2. Works with zero setup. If no ANTHROPIC_API_KEY is set, this still
     produces a real, grounded answer via a deterministic template
     synthesizer over the retrieved chunks -- so the demo never breaks
     in front of a judge with no internet/key.
  3. Upgrades cleanly. If ANTHROPIC_API_KEY *is* set, retrieved chunks are
     passed as context to Claude, which writes a fluent analyst-style
     answer strictly grounded in that context (with an instruction not to
     invent numbers that aren't in the retrieved chunks).

This is intentionally a small, from-scratch RAG implementation (no vector
DB, no LangChain) so every step is auditable in ~150 lines -- which is
also easier to defend live in a panel than a framework black box.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from features import FEATURE_COLUMNS
from decision_engine import decide, BLOCK_THRESHOLD, REVIEW_THRESHOLD

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))
except ImportError:
    pass  # python-dotenv not installed -- fine, env vars can still be set manually

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
MODELS_DIR = os.path.join(BASE_DIR, "..", "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "..", "outputs")

FEATURE_LABELS = {
    "amount": "transaction amount",
    "txn_count_5min": "transaction velocity (5-minute window)",
    "txn_count_1h": "transaction velocity (1-hour window)",
    "amount_zscore": "amount deviation from the user's normal spend",
    "is_tiny_amount": "tiny-amount flag (typical of card testing)",
    "fail_rate_1h": "recent failure rate",
    "is_new_account": "new-account flag (age <= 3 days)",
    "account_age_days": "account age in days",
    "merchant_new_user_burst_10min": "new-account burst at this merchant",
}


@dataclass
class Chunk:
    doc_id: str
    section: str
    text: str


# --------------------------------------------------------------------------
# 1. Knowledge base construction
# --------------------------------------------------------------------------

def _static_knowledge_chunks() -> list[Chunk]:
    """Hand-authored chunks describing the system itself -- architecture,
    thresholds, fraud-pattern definitions. This is what lets the analyst
    answer "why does the system work this way" questions, not just
    "what does this transaction look like" questions."""
    chunks = [
        Chunk("architecture", "pipeline",
              "The Fraud-Spike Detector pipeline is: raw transactions -> "
              "feature engineering (rolling velocity, amount z-score, "
              "failure-rate clustering, account-age and merchant-burst "
              "signals) -> an MLP neural network classifier -> an "
              "explainability layer (permutation importance + per-"
              "transaction top-3 factors) -> a bounded decision engine "
              "-> the API and dashboard."),
        Chunk("architecture", "patterns",
              "The system detects three coordinated fraud patterns: "
              "(1) card-testing burst -- many small, mostly-failing "
              "transactions from one user in a tight window, used to "
              "test stolen card numbers; (2) bot signup wave -- many "
              "brand-new accounts transacting at the same merchant "
              "within minutes of each other; (3) fail-then-success ring "
              "-- repeated failed attempts followed by a success, "
              "clustered on a small set of cards or users."),
        Chunk("decision_engine", "thresholds",
              f"The decision engine maps a fraud probability to a bounded "
              f"action: below {REVIEW_THRESHOLD} the transaction is "
              f"ALLOWed; between {REVIEW_THRESHOLD} and {BLOCK_THRESHOLD} "
              f"it is routed to FLAG_FOR_HUMAN_REVIEW; at or above "
              f"{BLOCK_THRESHOLD} it is AUTO_BLOCKed. Thresholds are "
              f"deliberately conservative: only high-confidence signal "
              f"triggers an automatic block, and ambiguous cases always "
              f"go to a human with the model's reasoning attached, "
              f"rather than silently passing fraud through or blocking a "
              f"possibly-legitimate user."),
        Chunk("data", "hard_negatives",
              "The synthetic training data deliberately includes 'hard "
              "negative' legitimate transactions that share surface "
              "features with fraud: flash-sale shoppers making several "
              "quick small purchases at one merchant, and honest "
              "customers whose card fails once or twice (insufficient "
              "funds, bank timeout) before a successful retry. Without "
              "these, the fraud patterns would be trivially separable "
              "and precision/recall would look artificially perfect."),
        Chunk("data", "split",
              "Data is split by time, not randomly: the first 10 days of "
              "simulated transactions are the training set and the last "
              "4 days are a held-out test set, mimicking a real "
              "deployment where a model trained on the past is evaluated "
              "on the future rather than on shuffled, leaked data."),
        Chunk("limitations", "known_limitations",
              "Known limitations: the model is trained on synthetic data, "
              "not real transaction data, so real-world fraud will be "
              "messier than these three generated patterns; it only "
              "covers three fixed fraud pattern types rather than doing "
              "continuous pattern discovery; it is a feature-based MLP, "
              "not a sequence model over raw transaction streams, so "
              "subtler temporal patterns may be missed; and the 0.30 / "
              "0.85 thresholds were chosen for a sensible precision-"
              "recall trade-off on this dataset, not calibrated against "
              "a real cost-of-fraud versus cost-of-friction analysis."),
    ]
    return chunks


def _evaluation_chunks() -> list[Chunk]:
    chunks = []
    path = os.path.join(OUTPUTS_DIR, "evaluation_results.json")
    if os.path.exists(path):
        with open(path) as f:
            results = json.load(f)
        for r in results:
            text = (
                f"{r['model_name']} on the held-out test set: precision "
                f"{r['precision']:.3f}, recall {r['recall']:.3f}, F1 "
                f"{r['f1']:.3f}, false positive rate "
                f"{r['false_positive_rate_pct']}%, estimated friction "
                f"cost of INR {r['estimated_friction_cost_inr']:,} from "
                f"{r['false_positives']} legitimate transactions wrongly "
                f"flagged (out of {r['true_negatives'] + r['false_positives']} "
                f"legitimate transactions total), against "
                f"{r['true_positives']} fraud transactions correctly "
                f"caught and {r['false_negatives']} missed."
            )
            chunks.append(Chunk("evaluation", r["model_name"], text))
    return chunks


def _feature_importance_chunks() -> list[Chunk]:
    chunks = []
    path = os.path.join(OUTPUTS_DIR, "feature_importance.csv")
    if os.path.exists(path):
        df = pd.read_csv(path).sort_values("importance_mean", ascending=False)
        ranked = ", ".join(
            f"{FEATURE_LABELS.get(row.feature, row.feature)} "
            f"(importance {row.importance_mean:.3f})"
            for row in df.itertuples()
        )
        chunks.append(Chunk(
            "explainability", "global_importance",
            "Global feature importance (permutation importance, scored "
            f"on F1), ranked highest to lowest: {ranked}. Account age and "
            "new-account status dominate, which matches how the fraud "
            "patterns were constructed -- most injected fraud involves "
            "brand-new accounts."
        ))
    return chunks


def _transaction_chunks(max_examples: int = 400) -> list[Chunk]:
    """Turn a sample of scored test transactions into retrievable text so
    the analyst can answer questions like 'show me a bot signup example'
    or 'what does a false positive look like'."""
    chunks = []
    path = os.path.join(DATA_DIR, "transactions_test_features.csv")
    model_path = os.path.join(MODELS_DIR, "mlp_model.pkl")
    scaler_path = os.path.join(MODELS_DIR, "mlp_scaler.pkl")
    if not (os.path.exists(path) and os.path.exists(model_path)):
        return chunks

    df = pd.read_csv(path)
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    X = pd.DataFrame(scaler.transform(df[FEATURE_COLUMNS]), columns=FEATURE_COLUMNS)
    df = df.copy()
    df["fraud_probability"] = model.predict_proba(X)[:, 1]
    df["action"] = [decide(p)["action"] for p in df["fraud_probability"]]
    df["is_false_positive"] = (df["label"] == 0) & (df["action"] == "AUTO_BLOCK")
    df["is_false_negative"] = (df["label"] == 1) & (df["action"] == "ALLOW")

    # Prioritize interesting rows: fraud caught, misses, false positives,
    # then a random sample of the rest, capped at max_examples so the
    # TF-IDF index stays small and fast.
    priority = pd.concat([
        df[df["is_false_negative"]],
        df[df["is_false_positive"]],
        df[df["label"] == 1],
        df[df["label"] == 0].sample(
            n=min(200, (df["label"] == 0).sum()), random_state=1
        ),
    ]).drop_duplicates(subset="transaction_id").head(max_examples)

    for row in priority.itertuples():
        note = ""
        if row.is_false_negative:
            note = " This is a MISSED fraud case (false negative)."
        elif row.is_false_positive:
            note = " This is a FALSE POSITIVE (legitimate transaction wrongly auto-blocked)."
        text = (
            f"Transaction {row.transaction_id[:8]}: amount INR "
            f"{row.amount:.2f}, status {row.status}, account age "
            f"{row.account_age_days} days, ground-truth label "
            f"{'FRAUD (' + row.fraud_type + ')' if row.label == 1 else 'legitimate'}, "
            f"model fraud probability {row.fraud_probability:.3f}, system "
            f"action {row.action}.{note}"
        )
        chunks.append(Chunk("transaction", row.transaction_id, text))

    return chunks


def build_knowledge_base() -> list[Chunk]:
    return (
        _static_knowledge_chunks()
        + _evaluation_chunks()
        + _feature_importance_chunks()
        + _transaction_chunks()
    )


# --------------------------------------------------------------------------
# 2. Retrieval (TF-IDF + cosine similarity -- no external embedding API,
#    so retrieval works even with zero API keys configured)
# --------------------------------------------------------------------------

class RiskAnalystRAG:
    def __init__(self):
        self.chunks: list[Chunk] = build_knowledge_base()
        texts = [c.text for c in self.chunks]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(texts) if texts else None

    def retrieve(self, query: str, k: int = 5) -> list[Chunk]:
        if self.matrix is None or not query.strip():
            return []
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        top_idx = np.argsort(sims)[::-1][:k]
        return [self.chunks[i] for i in top_idx if sims[i] > 0]

    # ----------------------------------------------------------------
    # 3. Generation: Claude if a key is configured, else a grounded
    #    template fallback. Both paths are strictly retrieval-grounded.
    # ----------------------------------------------------------------

    def answer(self, query: str, k: int = 5) -> dict:
        retrieved = self.retrieve(query, k=k)

        if not retrieved:
            return {
                "answer": (
                    "I couldn't find anything in the fraud-detection "
                    "knowledge base relevant to that. Try asking about "
                    "specific fraud patterns, decision thresholds, model "
                    "accuracy, or a specific transaction."
                ),
                "sources": [],
                "generator": "none",
            }

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if api_key:
            try:
                text = self._generate_with_claude(query, retrieved, api_key)
                return {"answer": text, "sources": retrieved, "generator": "claude"}
            except Exception as e:
                fallback = self._generate_template(query, retrieved)
                fallback += f"\n\n*(LLM call failed, showing grounded fallback: {e})*"
                return {"answer": fallback, "sources": retrieved, "generator": "fallback"}

        return {
            "answer": self._generate_template(query, retrieved),
            "sources": retrieved,
            "generator": "template",
        }

    def _generate_with_claude(self, query: str, retrieved: list[Chunk], api_key: str) -> str:
        import requests

        context = "\n".join(f"- [{c.section}] {c.text}" for c in retrieved)
        model = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5")
        system = (
            "You are the AI Risk Analyst for a payments fraud-detection "
            "system called the Fraud-Spike Detector. Answer the analyst's "
            "question using ONLY the retrieved context below -- do not "
            "invent numbers, thresholds, or transaction details that "
            "aren't present in it. If the context doesn't fully answer "
            "the question, say so plainly. Be concise (3-6 sentences), "
            "specific, and speak like a risk analyst briefing a colleague, "
            "not a generic chatbot.\n\nRetrieved context:\n" + context
        )
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": model,
                "max_tokens": 500,
                "system": system,
                "messages": [{"role": "user", "content": query}],
            },
            timeout=20,
        )
        resp.raise_for_status()
        data = resp.json()
        return "".join(
            block.get("text", "") for block in data.get("content", [])
            if block.get("type") == "text"
        ).strip()

    def _generate_template(self, query: str, retrieved: list[Chunk]) -> str:
        """Deterministic, grounded synthesis with no external API call.
        Not as fluent as an LLM, but every sentence traces to a specific
        retrieved chunk, and it means the chat never goes offline."""
        q = query.lower()
        lines = []

        if any(w in q for w in ["threshold", "block", "review", "allow", "decide", "decision"]):
            lines.append(next(
                (c.text for c in retrieved if c.doc_id == "decision_engine"),
                retrieved[0].text,
            ))
        elif any(w in q for w in ["precision", "recall", "f1", "accuracy", "perform", "metric", "result"]):
            eval_chunks = [c for c in retrieved if c.doc_id == "evaluation"]
            lines.extend(c.text for c in (eval_chunks or retrieved[:2]))
        elif any(w in q for w in ["feature", "important", "signal", "why", "factor"]):
            imp = next((c for c in retrieved if c.section == "global_importance"), None)
            lines.append(imp.text if imp else retrieved[0].text)
        elif any(w in q for w in ["false positive", "false negative", "miss", "wrong", "mistake", "error"]):
            txn_chunks = [c for c in retrieved if c.doc_id == "transaction" and
                          ("MISSED" in c.text or "FALSE POSITIVE" in c.text)]
            if txn_chunks:
                lines.append("Here are concrete cases from the held-out test set:")
                lines.extend(f"  - {c.text}" for c in txn_chunks[:3])
            else:
                lines.append(retrieved[0].text)
        else:
            lines.extend(c.text for c in retrieved[:3])

        preface = "Based on the fraud-detection system's own data and architecture:\n\n"
        return preface + "\n\n".join(lines)


_ANALYST_INSTANCE: RiskAnalystRAG | None = None


def get_analyst() -> RiskAnalystRAG:
    """Singleton so Streamlit doesn't rebuild the TF-IDF index on every rerun."""
    global _ANALYST_INSTANCE
    if _ANALYST_INSTANCE is None:
        _ANALYST_INSTANCE = RiskAnalystRAG()
    return _ANALYST_INSTANCE


if __name__ == "__main__":
    analyst = get_analyst()
    for q in [
        "Why does the system flag a transaction instead of just blocking it?",
        "How accurate is the model compared to the baseline?",
        "What's the most important feature for detecting fraud?",
        "Show me a case where the model got it wrong.",
    ]:
        print(f"\nQ: {q}")
        result = analyst.answer(q)
        print(f"A ({result['generator']}): {result['answer']}")
