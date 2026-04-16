import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, PolynomialFeatures


def build_advanced_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    """Build an enhanced preprocessing transformer with feature scaling options."""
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


def train_tuned_random_forest(df: pd.DataFrame, random_state: int = 42):
    """Train RandomForest with hyperparameter tuning using GridSearchCV."""
    df = df.copy()
    target = "perf_band_next"
    X = df.drop(columns=[target, "employee_id"], errors="ignore")
    y = df[target]

    preprocessor = build_advanced_preprocessor(df)
    
    base_model = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    param_grid = {
        "classifier__n_estimators": [200, 300, 400],
        "classifier__max_depth": [10, 12, 15, None],
        "classifier__min_samples_leaf": [1, 2, 3],
        "classifier__min_samples_split": [2, 5],
        "classifier__max_features": ["sqrt", "log2"],
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    
    print("Starting GridSearchCV for RandomForest... (this may take 2-3 minutes)")
    print("-" * 60)
    
    grid_search = GridSearchCV(
        base_model,
        param_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
        verbose=1,
    )
    
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    print(f"\nBest CV F1_macro: {grid_search.best_score_:.4f}")
    print(f"Best parameters: {grid_search.best_params_}")
    
    return best_model, X_train, X_test, y_train, y_test


def train_gradient_boosting(df: pd.DataFrame, random_state: int = 42):
    """Train GradientBoosting model for comparison."""
    df = df.copy()
    target = "perf_band_next"
    X = df.drop(columns=[target, "employee_id"], errors="ignore")
    y = df[target]

    preprocessor = build_advanced_preprocessor(df)
    
    model = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "classifier",
                GradientBoostingClassifier(
                    n_estimators=300,
                    learning_rate=0.05,
                    max_depth=6,
                    min_samples_leaf=3,
                    subsample=0.8,
                    random_state=random_state,
                ),
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    model.fit(X_train, y_train)
    return model, X_train, X_test, y_train, y_test


def evaluate_and_compare(models_dict: dict, X_test: pd.DataFrame, y_test: pd.Series):
    """Evaluate multiple models and compare their performance."""
    print("\n" + "=" * 70)
    print("MODEL COMPARISON RESULTS")
    print("=" * 70)
    
    results = []
    for model_name, model in models_dict.items():
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro")
        
        results.append({
            "Model": model_name,
            "Accuracy": f"{accuracy:.4f}",
            "Macro F1": f"{f1_macro:.4f}",
        })
        
        print(f"\n{model_name}")
        print("-" * 70)
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro F1-score: {f1_macro:.4f}\n")
        print(classification_report(y_test, y_pred, digits=4))
    
    results_df = pd.DataFrame(results)
    print("\n" + "=" * 70)
    print("SUMMARY COMPARISON")
    print("=" * 70)
    print(results_df.to_string(index=False))
    print("=" * 70)
    
    return results_df
