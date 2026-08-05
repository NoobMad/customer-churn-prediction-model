"""
model_evaluation.py
Evaluates trained models with classification metrics, confusion matrix,
ROC-AUC curves, and feature importance charts.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, roc_auc_score,
)


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """Compute and print classification metrics.

    Returns a dict with accuracy, precision, recall, f1, roc_auc.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob) if y_prob is not None else None,
    }

    print(f"\n{'='*50}")
    print(f"  {model_name} — Evaluation Results")
    print(f"{'='*50}")
    for k, v in metrics.items():
        if k != "Model" and v is not None:
            print(f"  {k:12s}: {v:.4f}")
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred, target_names=['No Churn', 'Churn'])}")

    return metrics


def plot_confusion_matrix(model, X_test, y_test, model_name="Model", output_dir="outputs"):
    """Plot and save a confusion matrix heatmap."""
    os.makedirs(output_dir, exist_ok=True)
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Churn", "Churn"],
                yticklabels=["No Churn", "Churn"], ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=14, fontweight="bold")
    plt.tight_layout()

    path = os.path.join(output_dir, f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Confusion matrix saved: {path}")
    return path


def plot_roc_curves(models_dict, X_test, y_test, output_dir="outputs"):
    """Plot ROC curves for multiple models on the same axes.

    Parameters
    ----------
    models_dict : dict
        {model_name: fitted_model}
    """
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#2563eb", "#dc2626", "#16a34a", "#f59e0b"]

    for idx, (name, model) in enumerate(models_dict.items()):
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc = roc_auc_score(y_test, y_prob)
            ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})",
                    color=colors[idx % len(colors)], linewidth=2)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve Comparison", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()

    path = os.path.join(output_dir, "roc_curves.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[INFO] ROC curves saved: {path}")
    return path


def plot_feature_importance(fi_df, model_name="Random Forest", output_dir="outputs"):
    """Plot a horizontal bar chart of feature importances.

    Parameters
    ----------
    fi_df : pd.DataFrame with columns ['Feature', 'Importance']
    """
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    fi_sorted = fi_df.sort_values("Importance", ascending=True)
    ax.barh(fi_sorted["Feature"], fi_sorted["Importance"], color="#2563eb", edgecolor="white")
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title(f"Top Feature Importances — {model_name}", fontsize=14, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    path = os.path.join(output_dir, f"feature_importance_{model_name.lower().replace(' ', '_')}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Feature importance chart saved: {path}")
    return path


def compare_models(metrics_list, output_dir="outputs"):
    """Create a comparison table from a list of metrics dicts and save as CSV.

    Returns a DataFrame.
    """
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(metrics_list)
    df = df.set_index("Model")

    path = os.path.join(output_dir, "model_comparison.csv")
    df.to_csv(path)
    print(f"\n{'='*60}")
    print("  Model Comparison")
    print(f"{'='*60}")
    print(df.to_string())
    print(f"\n[INFO] Comparison table saved: {path}")
    return df
