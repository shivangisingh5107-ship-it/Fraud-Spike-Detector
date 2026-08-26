"""
Minimal test suite covering the parts of the system that are cheapest to
get subtly wrong and most consequential when they are: the decision
thresholds, feature computation edge cases, and RAG retrieval grounding.

Run:
    pytest test_core.py -v
"""

import numpy as np
import pandas as pd
import pytest

from decision_engine import decide, Action, BLOCK_THRESHOLD, REVIEW_THRESHOLD
from features import engineer_features, FEATURE_COLUMNS


# --------------------------------------------------------------------------
# decision_engine.py
# --------------------------------------------------------------------------

class TestDecisionEngine:
    def test_low_probability_allows(self):
        assert decide(0.0)["action"] == Action.ALLOW.value

    def test_high_probability_blocks(self):
        assert decide(1.0)["action"] == Action.BLOCK.value

    def test_mid_probability_reviews(self):
        mid = (REVIEW_THRESHOLD + BLOCK_THRESHOLD) / 2
        assert decide(mid)["action"] == Action.REVIEW.value

    def test_block_threshold_is_inclusive(self):
        # exactly at the threshold should block, not sit in review
        assert decide(BLOCK_THRESHOLD)["action"] == Action.BLOCK.value

    def test_review_threshold_is_inclusive(self):
        assert decide(REVIEW_THRESHOLD)["action"] == Action.REVIEW.value

    def test_just_below_review_threshold_allows(self):
        assert decide(REVIEW_THRESHOLD - 0.001)["action"] == Action.ALLOW.value

    def test_response_shape(self):
        result = decide(0.5)
        assert set(result.keys()) == {"action", "fraud_probability", "reason"}
        assert isinstance(result["reason"], str) and len(result["reason"]) > 0

    def test_never_raises_on_boundary_values(self):
        for p in [0.0, 1.0, REVIEW_THRESHOLD, BLOCK_THRESHOLD, 0.999999, 1e-9]:
            decide(p)  # should not raise


# --------------------------------------------------------------------------
# features.py
# --------------------------------------------------------------------------

def _toy_transactions(rows):
    """rows: list of (user_id, merchant_id, amount, timestamp, status, account_age_days)"""
    return pd.DataFrame(rows, columns=[
        "user_id", "merchant_id", "amount", "timestamp", "status", "account_age_days"
    ])


class TestFeatureEngineering:
    def test_single_transaction_user_has_no_nan_features(self):
        """A user with exactly one transaction has no history -- std is
        undefined, velocity window has one entry. Must not produce NaN,
        which would silently corrupt the model input downstream."""
        df = _toy_transactions([
            ("user_1", "merchant_1", 100.0, "2026-01-01 00:00:00", "success", 30),
        ])
        out = engineer_features(df)
        assert not out[FEATURE_COLUMNS].isna().any().any(), (
            "Single-transaction user produced NaN features"
        )

    def test_velocity_counts_only_prior_window(self):
        """Two transactions 10 minutes apart should NOT count toward each
        other's 5-minute velocity window."""
        df = _toy_transactions([
            ("user_1", "merchant_1", 50.0, "2026-01-01 00:00:00", "success", 30),
            ("user_1", "merchant_1", 50.0, "2026-01-01 00:10:00", "success", 30),
        ])
        out = engineer_features(df).sort_values("timestamp").reset_index(drop=True)
        assert out.loc[1, "txn_count_5min"] == 1  # only itself, not the 10-min-old one

    def test_burst_within_window_counted(self):
        """Three transactions within 2 minutes should all see each other
        in the 5-minute velocity window (as of the last one)."""
        df = _toy_transactions([
            ("user_1", "merchant_1", 10.0, "2026-01-01 00:00:00", "failed", 0),
            ("user_1", "merchant_1", 10.0, "2026-01-01 00:01:00", "failed", 0),
            ("user_1", "merchant_1", 10.0, "2026-01-01 00:02:00", "failed", 0),
        ])
        out = engineer_features(df).sort_values("timestamp").reset_index(drop=True)
        assert out.loc[2, "txn_count_5min"] == 3

    def test_new_account_flag_boundary(self):
        df = _toy_transactions([
            ("user_1", "merchant_1", 10.0, "2026-01-01 00:00:00", "success", 3),
            ("user_2", "merchant_1", 10.0, "2026-01-01 00:00:00", "success", 4),
        ])
        out = engineer_features(df)
        row3 = out[out.account_age_days == 3].iloc[0]
        row4 = out[out.account_age_days == 4].iloc[0]
        assert row3["is_new_account"] == 1
        assert row4["is_new_account"] == 0

    def test_fail_rate_bounded_zero_to_one(self):
        df = _toy_transactions([
            ("user_1", "merchant_1", 10.0, "2026-01-01 00:00:00", "failed", 0),
            ("user_1", "merchant_1", 10.0, "2026-01-01 00:00:10", "failed", 0),
            ("user_1", "merchant_1", 10.0, "2026-01-01 00:00:20", "success", 0),
        ])
        out = engineer_features(df)
        assert out["fail_rate_1h"].between(0, 1).all()

    def test_output_row_count_matches_input(self):
        df = _toy_transactions([
            ("user_1", "merchant_1", 10.0, "2026-01-01 00:00:00", "success", 30),
            ("user_2", "merchant_2", 20.0, "2026-01-01 00:05:00", "failed", 5),
            ("user_1", "merchant_1", 15.0, "2026-01-01 01:00:00", "success", 30),
        ])
        out = engineer_features(df)
        assert len(out) == len(df)


# --------------------------------------------------------------------------
# risk_analyst.py (RAG) -- only run if model artifacts exist, since these
# are integration-level tests over the trained pipeline.
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def analyst():
    try:
        from risk_analyst import RiskAnalystRAG
        return RiskAnalystRAG()
    except FileNotFoundError:
        pytest.skip("Model artifacts not built yet -- run the training pipeline first")


class TestRiskAnalystRAG:
    def test_retrieval_returns_chunks_for_relevant_query(self, analyst):
        results = analyst.retrieve("what are the decision thresholds", k=3)
        assert len(results) > 0

    def test_retrieval_empty_for_blank_query(self, analyst):
        assert analyst.retrieve("", k=3) == []

    def test_answer_is_grounded_not_empty(self, analyst):
        result = analyst.answer("How does the decision engine work?")
        assert len(result["answer"]) > 0
        assert result["generator"] in {"claude", "template", "fallback", "none"}

    def test_answer_without_api_key_uses_template(self, analyst, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        result = analyst.answer("What is the precision of the main model?")
        assert result["generator"] == "template"
        # every fallback answer should be traceable to at least one source
        assert len(result["sources"]) > 0


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
