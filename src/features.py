"""
Feature engineering for the Fraud-Spike Detector.

Turns raw transaction rows into features that capture the *patterns* fraud
rings exhibit: velocity (txns per short window), amount anomalies, account
age, and failure clustering -- not just a single transaction in isolation.
"""

import pandas as pd
import numpy as np


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # --- Per-user rolling velocity features ---
    df = df.set_index("timestamp")
    velocity_5m = []
    velocity_1h = []
    for user, group in df.groupby("user_id"):
        v5 = group["amount"].rolling("5min").count()
        v1h = group["amount"].rolling("60min").count()
        velocity_5m.append(v5)
        velocity_1h.append(v1h)
    df["txn_count_5min"] = pd.concat(velocity_5m).sort_index()
    df["txn_count_1h"] = pd.concat(velocity_1h).sort_index()
    df = df.reset_index()

    # --- Amount anomaly features ---
    user_amount_mean = df.groupby("user_id")["amount"].transform("mean")
    user_amount_std = df.groupby("user_id")["amount"].transform("std").fillna(1.0)
    df["amount_zscore"] = (df["amount"] - user_amount_mean) / (user_amount_std + 1e-6)
    df["is_tiny_amount"] = (df["amount"] < 30).astype(int)

    # --- Failure clustering: rolling failure rate per user in last hour ---
    df["is_failed"] = (df["status"] == "failed").astype(int)
    df = df.set_index("timestamp")
    fail_rate_1h = []
    for user, group in df.groupby("user_id"):
        fr = group["is_failed"].rolling("60min").mean()
        fail_rate_1h.append(fr)
    df["fail_rate_1h"] = pd.concat(fail_rate_1h).sort_index()
    df = df.reset_index()

    # --- New account signal ---
    df["is_new_account"] = (df["account_age_days"] <= 3).astype(int)

    # --- Merchant-level burst: how many distinct new users hit this merchant
    #     in the same 10-minute window (bot signup wave signature) ---
    df = df.set_index("timestamp")
    merchant_new_user_burst = []
    for merchant, group in df.groupby("merchant_id"):
        new_users_window = group["is_new_account"].rolling("10min").sum()
        merchant_new_user_burst.append(new_users_window)
    df["merchant_new_user_burst_10min"] = pd.concat(merchant_new_user_burst).sort_index()
    df = df.reset_index()

    df[["txn_count_5min", "txn_count_1h", "amount_zscore", "fail_rate_1h",
        "merchant_new_user_burst_10min"]] = df[[
        "txn_count_5min", "txn_count_1h", "amount_zscore", "fail_rate_1h",
        "merchant_new_user_burst_10min"]].fillna(0)

    return df


FEATURE_COLUMNS = [
    "amount",
    "txn_count_5min",
    "txn_count_1h",
    "amount_zscore",
    "is_tiny_amount",
    "fail_rate_1h",
    "is_new_account",
    "account_age_days",
    "merchant_new_user_burst_10min",
]


if __name__ == "__main__":
    train = pd.read_csv("../data/transactions_train.csv")
    test = pd.read_csv("../data/transactions_test.csv")

    train_feat = engineer_features(train)
    test_feat = engineer_features(test)

    train_feat.to_csv("../data/transactions_train_features.csv", index=False)
    test_feat.to_csv("../data/transactions_test_features.csv", index=False)

    print("Feature engineering complete.")
    print(f"Train: {train_feat.shape}, Test: {test_feat.shape}")
    print(f"Feature columns: {FEATURE_COLUMNS}")
