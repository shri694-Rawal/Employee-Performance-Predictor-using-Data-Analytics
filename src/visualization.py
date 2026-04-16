import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_label_distribution(df: pd.DataFrame, output_path: str = "outputs/label_distribution.png"):
    """Plot and save the class balance for performance bands."""
    counts = df["perf_band_next"].value_counts().reindex(["Low", "Medium", "High"])
    plt.figure(figsize=(8, 5))
    sns.barplot(x=counts.index, y=counts.values, palette="coolwarm")
    plt.title("Performance Band Distribution")
    plt.xlabel("Performance Band")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved label distribution chart to {output_path}")


def plot_correlation_matrix(df: pd.DataFrame, output_path: str = "outputs/correlation_matrix.png"):
    """Plot and save a correlation heatmap for numeric features."""
    numeric = df.select_dtypes(include=["int64", "float64"]).drop(columns=["performance_score"], errors="ignore")
    corr = numeric.corr()
    plt.figure(figsize=(14, 12))
    sns.heatmap(corr, annot=False, cmap="vlag", center=0, linewidths=0.5)
    plt.title("Numeric Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved correlation matrix to {output_path}")


def plot_confusion_matrix(confusion_matrix, output_path: str = "outputs/confusion_matrix.png"):
    """Plot and save confusion matrix heatmap."""
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        confusion_matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Low", "Medium", "High"],
        yticklabels=["Low", "Medium", "High"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved confusion matrix chart to {output_path}")


def plot_feature_importance(importance_series: pd.Series, output_path: str = "outputs/feature_importance.png", top_n: int = 15):
    """Plot and save top feature importances."""
    top_features = importance_series.head(top_n)
    plt.figure(figsize=(10, 7))
    sns.barplot(x=top_features.values[::-1], y=top_features.index[::-1], palette="mako")
    plt.title("Top Feature Importances")
    plt.xlabel("Permutation Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved feature importance chart to {output_path}")
