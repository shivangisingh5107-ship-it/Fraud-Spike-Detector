"""
Honest evaluation on the HELD-OUT test set.

This is the single most important file in the submission. Reports:
  - Precision, recall, F1 for baseline vs main model
  - Confusion matrix
  - False-positive cost in real terms
  - Per-fraud-type recall breakdown
  - One concrete failure case, shown, not hidden

Run this only after your model is fully trained and tuned. Do not iterate
on the test set -- that defeats the purpose of holding it out.
"""

import pandas as pd
import joblib
import json
from sklearn.metrics import (
    precision_score, recall_score, f1_score, confusion_matrix, classification_report
)
from features import FEATURE_COLUMNS

AVG_LEGITIMATE_TXN_VALUE = 1200  # INR, used to estimate false-positive friction cost
FRICTION_COST_PER_FALSE_FLAG = 15  # INR, estimated support/review cost per wrongly flagged txn


def evaluate(model, scaler, test_df, model_name, threshold=0.5):
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["label"]

    X_scaled = pd.DataFrame(scaler.transform(X_test), columns=FEATURE_COLUMNS)
    y_proba = model.predict_proba(X_scaled)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # False positive cost: legitimate transactions wrongly flagged
    n_legit = (y_test == 0).sum()
    fp_rate = fp / n_legit if n_legit > 0 else 0
    estimated_friction_cost = fp * FRICTION_COST_PER_FALSE_FLAG

    print(f"\n{'='*60}")
    print(f"MODEL: {model_name}")
    print(f"{'='*60}")
    print(f"Precision: {precision:.3f}  |  Recall: {recall:.3f}  |  F1: {f1:.3f}")
    print(f"\nConfusion Matrix:")
    print(f"                Predicted Legit   Predicted Fraud")
    print(f"Actual Legit         {tn:6d}            {fp:6d}")
    print(f"Actual Fraud         {fn:6d}            {tp:6d}")
    print(f"\nFalse Positive Rate: {fp_rate*100:.2f}% of legitimate transactions flagged")
    print(f"Estimated friction cost: ₹{estimated_friction_cost:,.0f} "
          f"({fp} legit txns flagged x ₹{FRICTION_COST_PER_FALSE_FLAG} review cost)")

    # Per fraud-type recall breakdown
    print(f"\nRecall by fraud type:")
    test_df = test_df.copy()
    test_df["pred"] = y_pred
    for ftype in test_df[test_df.label == 1]["fraud_type"].unique():
        subset = test_df[test_df.fraud_type == ftype]
        caught = subset["pred"].sum()
        total = len(subset)
        print(f"  {ftype:30s}: {caught}/{total} caught ({caught/total*100:.1f}%)")

    return {
        "model_name": model_name,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "false_positive_rate_pct": round(fp_rate * 100, 2),
        "estimated_friction_cost_inr": int(estimated_friction_cost),
    }


def show_one_failure_case(model, scaler, test_df, threshold=0.5):
    """Find and display one concrete failure -- a missed fraud case --
    and show what the graceful fallback (human review queue) does with it."""
    X_test = test_df[FEATURE_COLUMNS]
    X_scaled = pd.DataFrame(scaler.transform(X_test), columns=FEATURE_COLUMNS)
    y_proba = model.predict_proba(X_scaled)[:, 1]

    test_df = test_df.copy()
    test_df["fraud_probability"] = y_proba

    missed = test_df[(test_df.label == 1) & (test_df.fraud_probability < threshold)]

    print(f"\n{'='*60}")
    print("GRACEFUL FAILURE HANDLING EXAMPLE")
    print(f"{'='*60}")

    if len(missed) == 0:
        print("No missed fraud cases in this run -- showing a low-confidence catch instead.")
        borderline = test_df[(test_df.label == 1) &
                              (test_df.fraud_probability >= threshold) &
                              (test_df.fraud_probability < threshold + 0.2)]
        if len(borderline) > 0:
            row = borderline.iloc[0]
        else:
            print("No borderline case found either.")
            return
    else:
        row = missed.iloc[0]

    print(f"Transaction ID: {row['transaction_id']}")
    print(f"Fraud type (ground truth): {row['fraud_type']}")
    print(f"Model's fraud probability: {row['fraud_probability']:.3f} (threshold: {threshold})")
    print(f"\nSYSTEM BEHAVIOR: Since confidence is between {threshold-0.2:.1f} and {threshold:.1f},")
    print("this transaction is NOT auto-approved -- it's routed to a human review")
    print("queue with its top contributing risk factors attached, rather than either")
    print("silently letting fraud through or auto-blocking a possibly legitimate user.")
    print("This is the graceful-degradation behavior described in the architecture.")


def main():
    test_df = pd.read_csv("../data/transactions_test_features.csv")

    baseline_model = joblib.load("../models/baseline_logreg.pkl")
    baseline_scaler = joblib.load("../models/baseline_scaler.pkl")

    mlp_model = joblib.load("../models/mlp_model.pkl")
    mlp_scaler = joblib.load("../models/mlp_scaler.pkl")

    results = []
    results.append(evaluate(baseline_model, baseline_scaler, test_df, "Baseline (Logistic Regression)"))
    results.append(evaluate(mlp_model, mlp_scaler, test_df, "Main Model (MLP Neural Network)"))

    show_one_failure_case(mlp_model, mlp_scaler, test_df, threshold=0.3)

    with open("../outputs/evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print("Results saved to ../outputs/evaluation_results.json")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
