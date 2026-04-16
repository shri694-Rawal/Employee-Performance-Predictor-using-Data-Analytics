import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, accuracy_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.inspection import permutation_importance


def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    """Build the preprocessing transformer for numeric and categorical features."""
    X = df.copy()
    X = X.drop(columns=["employee_id", "perf_band_next"], errors="ignore")
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X.select_dtypes(include=["int64", "float64", "int32"]).columns.tolist()

    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            ("numeric", num_pipe, num_cols),
            ("categorical", cat_pipe, cat_cols),
        ]
    )
    return preprocessor


def train_employee_performance_model(
    df: pd.DataFrame, random_state: int = 42, test_size: float = 0.2
):
    """Train the RandomForest classification pipeline and return evaluation data."""
    df = df.copy()
    target = "perf_band_next"
    X = df.drop(columns=[target, "employee_id"], errors="ignore")
    y = df[target]

    preprocessor = build_preprocessor(df)
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=12,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    pipeline.fit(X_train, y_train)
    return pipeline, X_train, X_test, y_train, y_test


def evaluate_model(pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute and print evaluation metrics for the hold-out test set."""
    y_pred = pipeline.predict(X_test)
    report = classification_report(y_test, y_pred, digits=3, output_dict=True)
    pretty_report = classification_report(y_test, y_pred, digits=3)
    conf_mat = confusion_matrix(y_test, y_pred, labels=["Low", "Medium", "High"])
    accuracy = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")

    print("Evaluation summary")
    print("------------------")
    print(f"Accuracy: {accuracy:.3f}")
    print(f"Macro F1-score: {f1_macro:.3f}\n")
    print("Classification report:\n")
    print(pretty_report)
    print("Confusion matrix:\n")
    print(conf_mat)

    return {
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "classification_report": report,
        "confusion_matrix": conf_mat,
    }


def get_permutation_importance(pipeline, X_test: pd.DataFrame, y_test: pd.Series):
    """Return a sorted series of feature importances from permutation importance."""
    result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="f1_macro",
        n_repeats=8,
        random_state=42,
        n_jobs=-1,
    )

    feature_names = X_test.columns.tolist()
    importance = pd.Series(result.importances_mean, index=feature_names)
    importance = importance.sort_values(ascending=False)
    return importance


def save_model(pipeline, path: str) -> None:
    """Persist the trained pipeline to disk."""
    joblib.dump(pipeline, path)
    print(f"Model saved to {path}")


def load_model(path: str):
    """Load a trained pipeline from disk."""
    return joblib.load(path)


def predict_single_employee(pipeline, employee_record: dict) -> dict:
    """Predict a performance band for a single employee example."""
    row = pd.DataFrame([employee_record])
    prediction = pipeline.predict(row)[0]
    proba = pipeline.predict_proba(row)[0]
    classes = pipeline.named_steps["classifier"].classes_
    probabilities = dict(zip(classes, np.round(proba, 3)))
    return {"predicted_band": prediction, "probabilities": probabilities}
