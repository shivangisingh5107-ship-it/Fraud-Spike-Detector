"""
Main fraud detector: Multi-Layer Perceptron (deep neural network).

This is the "real" model for the submission -- it learns non-linear
interactions between velocity, amount-anomaly, and account-age features
that the linear baseline can't capture (e.g. "tiny amount AND new account
AND high 5-min velocity" is a much stronger signal combined than any one
feature alone).

Note: built with scikit-learn's MLPClassifier to avoid a heavy PyTorch/TF
dependency for a project this size. If you want to swap in a PyTorch LSTM
over raw transaction sequences instead, see notebooks/pytorch_lstm_optional.py
for a starting point -- the feature-based MLP here is a legitimate, fully
working deep learning model on its own and is easier to explain and defend
in a 5-minute video.
"""

import pandas as pd
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from features import FEATURE_COLUMNS


def train_model():
    train = pd.read_csv("../data/transactions_train_features.csv")

    X = train[FEATURE_COLUMNS]
    y = train["label"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Simple architecture: two hidden layers is plenty for 9 features.
    # class imbalance handled by oversampling minority class during training.
    from sklearn.utils import resample
    import numpy as np

    X_df = pd.DataFrame(X_scaled, columns=FEATURE_COLUMNS)
    X_df["label"] = y.values

    majority = X_df[X_df.label == 0]
    minority = X_df[X_df.label == 1]
    minority_upsampled = resample(
        minority, replace=True, n_samples=len(majority) // 3, random_state=42
    )
    balanced = pd.concat([majority, minority_upsampled])

    X_bal = balanced[FEATURE_COLUMNS]
    y_bal = balanced["label"]

    model = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        max_iter=500,
        random_state=42,
        early_stopping=True,
    )
    model.fit(X_bal, y_bal)

    joblib.dump(model, "../models/mlp_model.pkl")
    joblib.dump(scaler, "../models/mlp_scaler.pkl")

    print("MLP model trained and saved to ../models/")
    return model, scaler


if __name__ == "__main__":
    train_model()
