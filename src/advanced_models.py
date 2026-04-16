import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    """Build standard preprocessor."""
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


def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    """Create interaction and derived features for better predictions."""
    X = X.copy()
    
    # Interaction features
    if "on_time_delivery_rate" in X.columns and "code_review_score" in X.columns:
        X["delivery_quality"] = X["on_time_delivery_rate"] * X["code_review_score"]
    
    if "training_hours" in X.columns and "certifications_count" in X.columns:
        X["engagement_score"] = X["training_hours"] + X["certifications_count"] * 10
    
    if "story_points_completed" in X.columns and "code_review_score" in X.columns:
        X["productivity_quality"] = X["story_points_completed"] * X["code_review_score"]
    
    if "peer_feedback_score" in X.columns and "manager_feedback_score" in X.columns:
        X["feedback_avg"] = (X["peer_feedback_score"] + X["manager_feedback_score"]) / 2
    
    if "sick_days" in X.columns and "unplanned_absences" in X.columns:
        X["absence_rate"] = X["sick_days"] + X["unplanned_absences"]
    
    return X


def train_xgboost_model(df: pd.DataFrame, random_state: int = 42):
    """Train XGBoost model with feature engineering."""
    if not XGBOOST_AVAILABLE:
        raise ImportError("XGBoost not installed. Run: pip install xgboost")

    df = df.copy()
    target = "perf_band_next"
    X = df.drop(columns=[target, "employee_id"], errors="ignore")
    X = engineer_features(X)
    y = df[target]

    preprocessor = build_preprocessor(df)
    
    model = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=400,
                    learning_rate=0.05,
                    max_depth=7,
                    min_child_weight=3,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=random_state,
                    eval_metric="mlogloss",
                    verbosity=0,
                ),
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    model.fit(X_train, y_train)
    return model, X_train, X_test, y_train, y_test


def train_voting_ensemble(df: pd.DataFrame, random_state: int = 42):
    """Train a voting ensemble combining multiple algorithms."""
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    
    df = df.copy()
    target = "perf_band_next"
    X = df.drop(columns=[target, "employee_id"], errors="ignore")
    X = engineer_features(X)
    y = df[target]

    preprocessor = build_preprocessor(df)
    
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    
    gb = GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=3,
        subsample=0.8,
        random_state=random_state,
    )
    
    estimators = [("rf", rf), ("gb", gb)]
    
    if XGBOOST_AVAILABLE:
        try:
            xgb = XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=7,
                random_state=random_state,
                eval_metric="mlogloss",
                verbosity=0,
            )
            estimators.append(("xgb", xgb))
        except Exception:
            pass

    voting_clf = VotingClassifier(
        estimators=estimators,
        voting="soft",
    )

    model = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", voting_clf),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    print("Training ensemble (this may take 2-3 minutes)...")
    model.fit(X_train, y_train)
    return model, X_train, X_test, y_train, y_test


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series, model_name: str):
    """Evaluate and print model metrics."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")

    print(f"\n{model_name}")
    print("-" * 70)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1-score: {f1_macro:.4f}\n")
    print(classification_report(y_test, y_pred, digits=4))
    
    return accuracy, f1_macro
