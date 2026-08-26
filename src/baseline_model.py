"""
Baseline fraud detector: Logistic Regression on hand-crafted features.

This exists purely as a comparison point. Every "our model beats baseline
by X%" claim in the pitch depends on this being a fair, honest baseline --
not a strawman.
"""

import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from features import FEATURE_COLUMNS


def train_baseline():
    train = pd.read_csv("../data/transactions_train_features.csv")

    X = train[FEATURE_COLUMNS]
    y = train["label"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    model.fit(X_scaled, y)

    joblib.dump(model, "../models/baseline_logreg.pkl")
    joblib.dump(scaler, "../models/baseline_scaler.pkl")

    print("Baseline trained and saved to ../models/")
    return model, scaler


if __name__ == "__main__":
    train_baseline()
