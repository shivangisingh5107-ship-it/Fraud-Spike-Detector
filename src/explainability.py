"""
Explainability layer.

Fraud/risk tools must justify decisions, not just output a score. This
module provides two things:
  1. Global feature importance (permutation importance) -- which features
     matter most across the whole model
  2. Per-transaction explanation -- for a single flagged transaction, which
     of its features deviate most from normal behavior (used by the API
     and dashboard to show "why was this flagged")
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.inspection import permutation_importance
from features import FEATURE_COLUMNS


def global_feature_importance():
    model = joblib.load("../models/mlp_model.pkl")
    scaler = joblib.load("../models/mlp_scaler.pkl")
    test_df = pd.read_csv("../data/transactions_test_features.csv")

    X_test = pd.DataFrame(
        scaler.transform(test_df[FEATURE_COLUMNS]), columns=FEATURE_COLUMNS
    )
    y_test = test_df["label"]

    result = permutation_importance(
        model, X_test, y_test, n_repeats=10, random_state=42, scoring="f1"
    )

    importance_df = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False)

    print("Global Feature Importance (permutation, scored on F1):")
    print(importance_df.to_string(index=False))

    importance_df.to_csv("../outputs/feature_importance.csv", index=False)
    return importance_df


def explain_transaction(feature_row: dict, scaler, feature_means: dict, feature_stds: dict):
    """
    Given a single transaction's raw feature values, return the top
    contributing factors in plain language, based on how many standard
    deviations each feature is from the training population mean.
    """
    contributions = []
    for feat in FEATURE_COLUMNS:
        val = feature_row.get(feat, 0)
        mean = feature_means.get(feat, 0)
        std = feature_stds.get(feat, 1) or 1
        z = (val - mean) / std
        contributions.append((feat, z, val))

    contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    top = contributions[:3]

    explanations = []
    labels = {
        "txn_count_5min": "unusually high transaction velocity (5-min window)",
        "txn_count_1h": "unusually high transaction velocity (1-hour window)",
        "amount_zscore": "transaction amount very different from user's normal spend",
        "is_tiny_amount": "very small transaction amount (typical of card testing)",
        "fail_rate_1h": "high recent failure rate",
        "is_new_account": "brand-new account",
        "account_age_days": "account age",
        "merchant_new_user_burst_10min": "many new accounts hitting this merchant at once",
        "amount": "transaction amount",
    }
    for feat, z, val in top:
        direction = "high" if z > 0 else "low"
        explanations.append(f"{labels.get(feat, feat)} ({direction}, value={val:.2f}, z={z:.2f})")

    return explanations


if __name__ == "__main__":
    importance_df = global_feature_importance()

    train_df = pd.read_csv("../data/transactions_train_features.csv")
    feature_means = train_df[FEATURE_COLUMNS].mean().to_dict()
    feature_stds = train_df[FEATURE_COLUMNS].std().to_dict()

    joblib.dump(
        {"means": feature_means, "stds": feature_stds},
        "../models/feature_stats.pkl"
    )

    print("\nExample explanation for a sample flagged transaction:")
    sample = train_df[train_df.label == 1].iloc[0][FEATURE_COLUMNS].to_dict()
    scaler = joblib.load("../models/mlp_scaler.pkl")
    explanation = explain_transaction(sample, scaler, feature_means, feature_stds)
    for e in explanation:
        print(f"  - {e}")
