import argparse
import os
import pandas as pd

from src.data_generator import generate_synthetic_employee_data
from src.model_pipeline import (
    evaluate_model,
    get_permutation_importance,
    load_model,
    save_model,
    train_employee_performance_model,
)
from src.visualization import (
    plot_confusion_matrix,
    plot_correlation_matrix,
    plot_feature_importance,
    plot_label_distribution,
)

DATA_PATH = os.path.join("data", "employee_data.csv")
MODEL_PATH = os.path.join("models", "employee_perf_pipeline.pkl")


def ensure_directories():
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("images", exist_ok=True)


def generate_data(n_samples: int = 1200, random_state: int = 42) -> pd.DataFrame:
    df = generate_synthetic_employee_data(n_samples=n_samples, random_state=random_state)
    df.to_csv(DATA_PATH, index=False)
    print(f"Generated synthetic dataset with {len(df)} rows at {DATA_PATH}")
    return df


def train_pipeline():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run --generate first."
        )

    df = pd.read_csv(DATA_PATH)
    model, X_train, X_test, y_train, y_test = train_employee_performance_model(df)
    save_model(model, MODEL_PATH)
    eval_report = evaluate_model(model, X_test, y_test)

    importance = get_permutation_importance(model, X_test, y_test)
    plot_label_distribution(df)
    plot_correlation_matrix(df)
    plot_feature_importance(importance)
    plot_confusion_matrix(eval_report["confusion_matrix"])

    return model, eval_report, importance


def predict_sample(model):
    sample_record = {
        "age": 29,
        "gender": "Female",
        "education_level": "Master",
        "experience_years": 6.0,
        "department": "IT",
        "job_level": "Mid",
        "manager_tenure_years": 2.0,
        "projects_count": 5,
        "avg_task_delay_days": 1.0,
        "on_time_delivery_rate": 0.91,
        "bug_count": 3,
        "code_review_score": 4.2,
        "qa_defect_density": 2.8,
        "story_points_completed": 34,
        "billable_hours_ratio": 0.82,
        "training_hours": 22,
        "certifications_count": 1,
        "hackathon_participation": 0,
        "sick_days": 1,
        "unplanned_absences": 0,
        "avg_login_hours": 8.3,
        "peer_feedback_score": 4.0,
        "manager_feedback_score": 4.1,
        "promotions_in_2y": 0,
        "salary_percentile_band": "Middle",
        "performance_score": 75.0,
    }

    print("\nSample employee record used for prediction:\n")
    print(pd.DataFrame([sample_record]).T)
    prediction = model.predict(pd.DataFrame([sample_record]))[0]
    proba = model.predict_proba(pd.DataFrame([sample_record]))[0]
    classes = model.named_steps["classifier"].classes_

    probability_map = dict(zip(classes, [round(float(x), 3) for x in proba]))
    print("\nPredicted performance band:", prediction)
    print("Prediction probabilities:", probability_map)


def main():
    parser = argparse.ArgumentParser(
        description="Employee Performance Predictor using Public and Synthetic HR Data"
    )
    parser.add_argument("--generate", action="store_true", help="Generate synthetic employee data")
    parser.add_argument("--train", action="store_true", help="Train the model pipeline (baseline)")
    parser.add_argument("--optimize", action="store_true", help="Train optimized models (XGBoost + Ensemble)")
    parser.add_argument("--predict", action="store_true", help="Run a sample prediction")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run generation, training, evaluation, and prediction in one flow",
    )
    args = parser.parse_args()

    ensure_directories()

    if args.generate or args.all:
        generate_data()

    if args.train or args.all:
        model, eval_report, importance = train_pipeline()

    if args.optimize:
        print("\n🚀 Running advanced model optimization...")
        print("This trains GradientBoosting, XGBoost, and Voting Ensemble.")
        os.system(".\\compare_advanced.py" if os.name == 'nt' else "./compare_advanced.py")
        MODEL_PATH_OVERRIDE = os.path.join("models", "best_model.pkl")
        if os.path.exists(MODEL_PATH_OVERRIDE):
            globals()["MODEL_PATH"] = MODEL_PATH_OVERRIDE

    if args.predict or args.all:
        # Try best model first, fall back to original
        model_to_use = os.path.join("models", "best_model.pkl") if os.path.exists(os.path.join("models", "best_model.pkl")) else MODEL_PATH
        if not os.path.exists(model_to_use):
            raise FileNotFoundError(
                f"Saved model not found. Run --train or --optimize first."
            )
        model = load_model(model_to_use)
        predict_sample(model)

    if not (args.generate or args.train or args.predict or args.all or args.optimize):
        parser.print_help()


if __name__ == "__main__":
    main()
