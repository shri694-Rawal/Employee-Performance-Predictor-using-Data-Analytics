#!/usr/bin/env python
"""
Model optimization script: compare baseline vs. tuned Random Forest vs. Gradient Boosting.
Run this to see accuracy improvements.
"""

import os
import pandas as pd
import joblib

from src.model_optimization import (
    train_tuned_random_forest,
    train_gradient_boosting,
    evaluate_and_compare,
)

DATA_PATH = os.path.join("data", "employee_data.csv")
OPTIMIZED_MODEL_PATH = os.path.join("models", "optimized_model.pkl")


def main():
    if not os.path.exists(DATA_PATH):
        print(f"Error: Dataset not found at {DATA_PATH}.")
        print("Run 'python main.py --generate' first.")
        return

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded dataset with {len(df)} rows")
    print("=" * 70)

    # Train tuned RandomForest
    print("\n[1/2] Training Tuned RandomForest with Hyperparameter Tuning...")
    print("=" * 70)
    rf_model, X_train_rf, X_test_rf, y_train_rf, y_test_rf = train_tuned_random_forest(df)

    # Train GradientBoosting
    print("\n[2/2] Training GradientBoosting Model...")
    print("=" * 70)
    gb_model, X_train_gb, X_test_gb, y_train_gb, y_test_gb = train_gradient_boosting(df)

    # Compare both models
    models = {
        "Tuned RandomForest": rf_model,
        "GradientBoosting": gb_model,
    }
    
    # Note: using rf test set for comparison (both are stratified the same way)
    evaluate_and_compare(models, X_test_rf, y_test_rf)

    # Save the best model
    print("\nSaving tuned RandomForest model...")
    joblib.dump(rf_model, OPTIMIZED_MODEL_PATH)
    print(f"Optimized model saved to {OPTIMIZED_MODEL_PATH}")


if __name__ == "__main__":
    main()
