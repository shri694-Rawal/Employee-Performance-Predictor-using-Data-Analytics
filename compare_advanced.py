#!/usr/bin/env python
"""
Advanced model comparison: XGBoost, Voting Ensemble, and GradientBoosting.
Run this to see the best accuracy improvements.
"""

import os
import sys
import pandas as pd
import joblib
import subprocess

DATA_PATH = os.path.join("data", "employee_data.csv")
BEST_MODEL_PATH = os.path.join("models", "best_model.pkl")


def install_xgboost():
    """Install XGBoost if not available."""
    try:
        import xgboost
    except ImportError:
        print("Installing XGBoost (required for best performance)...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "xgboost", "-q"])
        print("XGBoost installed successfully!\n")


def main():
    install_xgboost()
    
    from src.advanced_models import (
        train_xgboost_model,
        train_voting_ensemble,
        evaluate_model,
    )
    from src.model_optimization import train_gradient_boosting

    if not os.path.exists(DATA_PATH):
        print(f"Error: Dataset not found at {DATA_PATH}.")
        print("Run 'python main.py --generate' first.")
        return

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded dataset with {len(df)} rows\n")
    print("=" * 70)

    results = []

    # Train GradientBoosting
    print("[1/3] Training GradientBoosting (baseline)...")
    print("=" * 70)
    gb_model, X_train_gb, X_test_gb, y_train_gb, y_test_gb = train_gradient_boosting(df)
    gb_acc, gb_f1 = evaluate_model(gb_model, X_test_gb, y_test_gb, "GradientBoosting (Baseline)")
    results.append(("GradientBoosting", gb_acc, gb_f1))

    # Train XGBoost
    print("\n[2/3] Training XGBoost with Feature Engineering...")
    print("=" * 70)
    try:
        xgb_model, X_train_xgb, X_test_xgb, y_train_xgb, y_test_xgb = train_xgboost_model(df)
        xgb_acc, xgb_f1 = evaluate_model(xgb_model, X_test_xgb, y_test_xgb, "XGBoost (Advanced)")
        results.append(("XGBoost", xgb_acc, xgb_f1))
    except Exception as e:
        print(f"XGBoost training failed: {e}")
        print("Continuing with other models...\n")

    # Train Voting Ensemble
    print("\n[3/3] Training Voting Ensemble (best)...")
    print("=" * 70)
    try:
        voting_model, X_train_vc, X_test_vc, y_train_vc, y_test_vc = train_voting_ensemble(df)
        vc_acc, vc_f1 = evaluate_model(voting_model, X_test_vc, y_test_vc, "Voting Ensemble (Best)")
        results.append(("Voting Ensemble", vc_acc, vc_f1))
    except Exception as e:
        print(f"Voting Ensemble training failed: {e}")
        print("Continuing...\n")

    # Summary
    print("\n" + "=" * 70)
    print("PERFORMANCE COMPARISON")
    print("=" * 70)
    results_df = pd.DataFrame(results, columns=["Model", "Accuracy", "Macro F1"])
    results_df["Accuracy (%)"] = (results_df["Accuracy"] * 100).round(2)
    results_df["F1 Score"] = results_df["Macro F1"].round(4)
    print(results_df[["Model", "Accuracy (%)", "F1 Score"]].to_string(index=False))
    
    best_idx = results_df["Accuracy"].idxmax()
    best_model_name = results_df.loc[best_idx, "Model"]
    best_accuracy = results_df.loc[best_idx, "Accuracy"]
    
    print("\n" + "=" * 70)
    print(f"🏆 BEST MODEL: {best_model_name}")
    print(f"   Accuracy: {best_accuracy * 100:.2f}%")
    print("=" * 70)

    # Save best model
    if best_model_name == "GradientBoosting":
        best_model = gb_model
    elif best_model_name == "XGBoost":
        best_model = xgb_model
    else:
        best_model = voting_model

    joblib.dump(best_model, BEST_MODEL_PATH)
    print(f"\n✅ Best model saved to {BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()
