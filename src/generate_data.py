"""
Synthetic transaction data generator for AI Risk Manager (Fraud-Spike Detector).

Generates a realistic-looking stream of payment transactions with three
injected fraud patterns:
  1. Card-testing burst   -> many tiny transactions, same card/user, rapid-fire
  2. Bot signup wave      -> many new accounts transacting within a short window
  3. Fail-then-success ring -> repeated failed attempts followed by a success,
                                clustered around a small set of cards/users

Everything is labeled, so you get clean ground truth for training + a
held-out test set for honest evaluation.

Usage:
    python generate_data.py
Outputs:
    ../data/transactions_train.csv
    ../data/transactions_test.csv   <-- DO NOT touch until final evaluation
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import uuid
import random

RNG_SEED = 42
random.seed(RNG_SEED)
np.random.seed(RNG_SEED)

N_NORMAL_USERS = 800
N_TRANSACTIONS_NORMAL = 6000
START_TIME = datetime(2026, 1, 1, 0, 0, 0)
SIM_DAYS = 14

MERCHANTS = [f"merchant_{i}" for i in range(1, 41)]
STATUSES = ["success", "failed"]


TRAIN_DAYS = 10  # first 10 days -> train, last 4 -> held-out test


def random_timestamp():
    offset_seconds = random.randint(0, SIM_DAYS * 24 * 3600)
    return START_TIME + timedelta(seconds=offset_seconds)


def random_timestamp_in_split(split="train"):
    """Ensure events land in a specific split so every pattern appears in both."""
    if split == "train":
        offset_seconds = random.randint(0, TRAIN_DAYS * 24 * 3600)
    else:
        offset_seconds = random.randint(TRAIN_DAYS * 24 * 3600, SIM_DAYS * 24 * 3600)
    return START_TIME + timedelta(seconds=offset_seconds)


def gen_normal_transactions(n_users=N_NORMAL_USERS, n_txn=N_TRANSACTIONS_NORMAL):
    """Generate baseline 'normal' user behavior."""
    users = [f"user_{uuid.uuid4().hex[:8]}" for _ in range(n_users)]
    rows = []
    for _ in range(n_txn):
        user = random.choice(users)
        amount = round(np.random.lognormal(mean=6.0, sigma=1.0), 2)  # skewed, realistic spend
        amount = min(amount, 50000)
        ts = random_timestamp()
        status = np.random.choice(STATUSES, p=[0.93, 0.07])  # normal failure rate ~7%
        rows.append({
            "transaction_id": uuid.uuid4().hex,
            "user_id": user,
            "merchant_id": random.choice(MERCHANTS),
            "amount": amount,
            "timestamp": ts,
            "status": status,
            "account_age_days": random.randint(30, 1200),
            "label": 0,  # not fraud
            "fraud_type": "none",
        })
    return rows


def gen_card_testing_burst(n_events=6, split="train"):
    """Many tiny transactions from same user in a tight time window."""
    rows = []
    for _ in range(n_events):
        user = f"user_{uuid.uuid4().hex[:8]}"
        burst_start = random_timestamp_in_split(split)
        n_burst = random.randint(15, 40)
        for i in range(n_burst):
            ts = burst_start + timedelta(seconds=random.randint(0, 90) * i / max(n_burst, 1) + random.uniform(0, 3))
            amount = round(random.uniform(1, 25), 2)  # tiny test amounts
            status = np.random.choice(STATUSES, p=[0.35, 0.65])  # mostly fail (testing stolen cards)
            rows.append({
                "transaction_id": uuid.uuid4().hex,
                "user_id": user,
                "merchant_id": random.choice(MERCHANTS),
                "amount": amount,
                "timestamp": ts,
                "status": status,
                "account_age_days": random.randint(0, 2),  # brand new account
                "label": 1,
                "fraud_type": "card_testing_burst",
            })
    return rows


def gen_bot_signup_wave(n_waves=4, split="train"):
    """Many brand-new accounts transacting within a short window, same merchant."""
    rows = []
    for _ in range(n_waves):
        wave_start = random_timestamp_in_split(split)
        merchant = random.choice(MERCHANTS)
        n_accounts = random.randint(20, 50)
        for _ in range(n_accounts):
            user = f"user_{uuid.uuid4().hex[:8]}"
            ts = wave_start + timedelta(seconds=random.randint(0, 600))
            amount = round(random.uniform(50, 400), 2)
            status = np.random.choice(STATUSES, p=[0.8, 0.2])
            rows.append({
                "transaction_id": uuid.uuid4().hex,
                "user_id": user,
                "merchant_id": merchant,
                "amount": amount,
                "timestamp": ts,
                "status": status,
                "account_age_days": 0,
                "label": 1,
                "fraud_type": "bot_signup_wave",
            })
    return rows


def gen_fail_then_success_ring(n_rings=5, split="train"):
    """Repeated failed attempts followed by a success, clustered on few cards/users."""
    rows = []
    for _ in range(n_rings):
        user = f"user_{uuid.uuid4().hex[:8]}"
        merchant = random.choice(MERCHANTS)
        start = random_timestamp_in_split(split)
        n_fails = random.randint(4, 10)
        for i in range(n_fails):
            ts = start + timedelta(seconds=i * random.randint(5, 20))
            rows.append({
                "transaction_id": uuid.uuid4().hex,
                "user_id": user,
                "merchant_id": merchant,
                "amount": round(random.uniform(500, 5000), 2),
                "timestamp": ts,
                "status": "failed",
                "account_age_days": random.randint(0, 10),
                "label": 1,
                "fraud_type": "fail_then_success_ring",
            })
        # final success
        rows.append({
            "transaction_id": uuid.uuid4().hex,
            "user_id": user,
            "merchant_id": merchant,
            "amount": round(random.uniform(500, 5000), 2),
            "timestamp": start + timedelta(seconds=n_fails * 15 + 10),
            "status": "success",
            "account_age_days": random.randint(0, 10),
            "label": 1,
            "fraud_type": "fail_then_success_ring",
        })
    return rows


def gen_hard_negative_legit_burst(n_events=10, split="train"):
    """Legitimate customers who *look* fraud-like but aren't:
    e.g. a flash-sale shopper making several quick small purchases,
    or a new user making a few normal-sized purchases quickly after signup.
    These are label 0 but share surface features with fraud, forcing the
    model to learn real patterns instead of a trivial velocity cutoff."""
    rows = []
    for _ in range(n_events):
        user = f"user_{uuid.uuid4().hex[:8]}"
        burst_start = random_timestamp_in_split(split)
        n_burst = random.randint(4, 10)
        merchant = random.choice(MERCHANTS)  # single merchant = flash sale shopper
        for i in range(n_burst):
            ts = burst_start + timedelta(seconds=random.randint(20, 180) * i)
            amount = round(random.uniform(20, 150), 2)  # small but not micro-testing amounts
            rows.append({
                "transaction_id": uuid.uuid4().hex,
                "user_id": user,
                "merchant_id": merchant,
                "amount": amount,
                "timestamp": ts,
                "status": "success",  # legit bursts mostly succeed
                "account_age_days": random.randint(1, 5),  # newish account, but real user
                "label": 0,
                "fraud_type": "none",
            })
    return rows


def gen_hard_negative_legit_retry(n_events=8, split="train"):
    """Legit customer whose card fails a couple of times (insufficient funds,
    bank OTP timeout) before a successful retry -- looks similar to a
    fail-then-success ring but is a single honest user, single merchant,
    low failure count, larger time gaps."""
    rows = []
    for _ in range(n_events):
        user = f"user_{uuid.uuid4().hex[:8]}"
        merchant = random.choice(MERCHANTS)
        start = random_timestamp_in_split(split)
        n_fails = random.randint(1, 3)  # fewer fails than the fraud ring pattern
        amount = round(random.uniform(500, 5000), 2)  # same amount each retry (real purchase)
        for i in range(n_fails):
            ts = start + timedelta(seconds=i * random.randint(60, 300))  # slower retries
            rows.append({
                "transaction_id": uuid.uuid4().hex,
                "user_id": user,
                "merchant_id": merchant,
                "amount": amount,
                "timestamp": ts,
                "status": "failed",
                "account_age_days": random.randint(30, 900),  # established account
                "label": 0,
                "fraud_type": "none",
            })
        rows.append({
            "transaction_id": uuid.uuid4().hex,
            "user_id": user,
            "merchant_id": merchant,
            "amount": amount,
            "timestamp": start + timedelta(seconds=n_fails * 180 + 60),
            "status": "success",
            "account_age_days": random.randint(30, 900),
            "label": 0,
            "fraud_type": "none",
        })
    return rows


def build_dataset():
    rows = []
    rows += gen_normal_transactions()

    # Split fraud generation explicitly across train/test so every pattern
    # appears in both, and increase volume for statistically meaningful eval.
    rows += gen_card_testing_burst(n_events=10, split="train")
    rows += gen_card_testing_burst(n_events=5, split="test")

    rows += gen_bot_signup_wave(n_waves=6, split="train")
    rows += gen_bot_signup_wave(n_waves=3, split="test")

    rows += gen_fail_then_success_ring(n_rings=9, split="train")
    rows += gen_fail_then_success_ring(n_rings=4, split="test")

    # Hard negatives -- legit transactions that share surface features with
    # fraud. Without these, precision/recall look artificially perfect.
    rows += gen_hard_negative_legit_burst(n_events=25, split="train")
    rows += gen_hard_negative_legit_burst(n_events=10, split="test")

    rows += gen_hard_negative_legit_retry(n_events=20, split="train")
    rows += gen_hard_negative_legit_retry(n_events=8, split="test")

    df = pd.DataFrame(rows)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def main():
    df = build_dataset()

    print(f"Total transactions: {len(df)}")
    print(f"Fraud transactions: {df['label'].sum()} ({df['label'].mean()*100:.2f}%)")
    print(df["fraud_type"].value_counts())

    # Time-based split: train on first 10 days, test (held-out) on last 4 days.
    # This mimics a realistic deployment scenario and avoids leakage.
    cutoff = START_TIME + timedelta(days=TRAIN_DAYS)
    train_df = df[df["timestamp"] < cutoff].reset_index(drop=True)
    test_df = df[df["timestamp"] >= cutoff].reset_index(drop=True)

    train_df.to_csv("../data/transactions_train.csv", index=False)
    test_df.to_csv("../data/transactions_test.csv", index=False)

    print(f"\nTrain set: {len(train_df)} rows -> ../data/transactions_train.csv")
    print(f"Test set (HELD OUT):  {len(test_df)} rows -> ../data/transactions_test.csv")
    print("\nDo not tune on the test set. Touch it only for final evaluation.")


if __name__ == "__main__":
    main()
