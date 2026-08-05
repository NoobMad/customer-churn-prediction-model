"""
main.py
End-to-end Customer Churn Prediction Pipeline
==============================================
Runs the complete workflow:
  1. Data generation & loading
  2. Preprocessing & feature engineering
  3. SMOTE oversampling
  4. Model training (Logistic Regression + Random Forest)
  5. Evaluation & comparison
  6. Customer segmentation & recommendations
  7. EDA visualizations

All outputs (plots, models, reports) are saved to the outputs/ and models/ directories.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.data_preprocessing import load_data, clean_data, encode_features, split_data
from src.feature_engineering import create_derived_features, scale_numeric_features, get_feature_importance
from src.model_training import apply_smote, train_logistic_regression, train_random_forest, save_model
from src.model_evaluation import (
    evaluate_model, plot_confusion_matrix, plot_roc_curves,
    plot_feature_importance, compare_models,
)
from src.customer_segmentation import (
    prepare_segmentation_data, find_optimal_k, run_kmeans,
    profile_segments, generate_recommendations, plot_clusters_2d,
)

# Directories
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

DATA_PATH = os.path.join(DATA_DIR, "telco_churn.csv")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 0 — Generate dataset if not present
# ──────────────────────────────────────────────────────────────────────────────
def step_generate_data():
    if not os.path.exists(DATA_PATH):
        print("\n" + "=" * 60)
        print("  STEP 0: Generating Synthetic Dataset")
        print("=" * 60)
        from generate_dataset import generate_telco_churn_dataset
        generate_telco_churn_dataset(output_path=DATA_PATH)
    else:
        print(f"[INFO] Dataset already exists: {DATA_PATH}")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 1 — EDA Visualizations
# ──────────────────────────────────────────────────────────────────────────────
def step_eda(df):
    print("\n" + "=" * 60)
    print("  STEP 1: Exploratory Data Analysis")
    print("=" * 60)

    # Churn distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    churn_counts = df["Churn"].value_counts()
    colors = ["#2563eb", "#dc2626"]
    axes[0].bar(churn_counts.index, churn_counts.values, color=colors, edgecolor="white")
    axes[0].set_title("Churn Distribution", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Churn")
    axes[0].set_ylabel("Count")
    for i, (idx, val) in enumerate(churn_counts.items()):
        axes[0].text(i, val + 30, str(val), ha="center", fontweight="bold", fontsize=11)

    # Churn rate pie
    axes[1].pie(churn_counts.values, labels=churn_counts.index, autopct="%1.1f%%",
                colors=colors, startangle=90, textprops={"fontsize": 12})
    axes[1].set_title("Churn Rate", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "churn_distribution.png"), dpi=150)
    plt.close(fig)

    # Churn by Contract
    fig, ax = plt.subplots(figsize=(8, 5))
    ct = pd.crosstab(df["Contract"], df["Churn"], normalize="index") * 100
    ct.plot(kind="bar", stacked=True, color=colors, edgecolor="white", ax=ax)
    ax.set_title("Churn Rate by Contract Type", fontsize=14, fontweight="bold")
    ax.set_ylabel("Percentage (%)")
    ax.set_xlabel("Contract Type")
    ax.legend(title="Churn", fontsize=10)
    plt.xticks(rotation=0)
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "churn_by_contract.png"), dpi=150)
    plt.close(fig)

    # Monthly charges distribution by churn
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, color in zip(["No", "Yes"], colors):
        subset = df[df["Churn"] == label]["MonthlyCharges"]
        ax.hist(subset, bins=30, alpha=0.6, color=color, label=f"Churn={label}", edgecolor="white")
    ax.set_title("Monthly Charges Distribution by Churn", fontsize=14, fontweight="bold")
    ax.set_xlabel("Monthly Charges ($)")
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=11)
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "monthly_charges_by_churn.png"), dpi=150)
    plt.close(fig)

    # Tenure distribution by churn
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, color in zip(["No", "Yes"], colors):
        subset = df[df["Churn"] == label]["tenure"]
        ax.hist(subset, bins=30, alpha=0.6, color=color, label=f"Churn={label}", edgecolor="white")
    ax.set_title("Tenure Distribution by Churn", fontsize=14, fontweight="bold")
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=11)
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "tenure_by_churn.png"), dpi=150)
    plt.close(fig)

    # Correlation heatmap (numeric features)
    df_temp = df.copy()
    df_temp["Churn_num"] = df_temp["Churn"].map({"Yes": 1, "No": 0}) if df_temp["Churn"].dtype == object else df_temp["Churn"]
    df_temp["TotalCharges"] = pd.to_numeric(df_temp["TotalCharges"], errors="coerce")
    numeric_cols = df_temp.select_dtypes(include=[np.number]).columns
    corr = df_temp[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, cmap="RdBu_r", center=0, fmt=".2f",
                square=True, linewidths=0.5, ax=ax)
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close(fig)

    # Churn by Internet Service
    fig, ax = plt.subplots(figsize=(8, 5))
    ct2 = pd.crosstab(df["InternetService"], df["Churn"], normalize="index") * 100
    ct2.plot(kind="bar", stacked=True, color=colors, edgecolor="white", ax=ax)
    ax.set_title("Churn Rate by Internet Service", fontsize=14, fontweight="bold")
    ax.set_ylabel("Percentage (%)")
    ax.set_xlabel("Internet Service")
    ax.legend(title="Churn", fontsize=10)
    plt.xticks(rotation=0)
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "churn_by_internet_service.png"), dpi=150)
    plt.close(fig)

    print("[INFO] EDA visualizations saved to outputs/")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 2 — Preprocessing
# ──────────────────────────────────────────────────────────────────────────────
def step_preprocess():
    print("\n" + "=" * 60)
    print("  STEP 2: Data Preprocessing")
    print("=" * 60)
    df = load_data(DATA_PATH)
    df = clean_data(df)
    df = create_derived_features(df)
    df, encoders = encode_features(df)

    # Drop non-numeric columns that may have been created (tenure_group is categorical)
    if "tenure_group" in df.columns:
        df = pd.get_dummies(df, columns=["tenure_group"], drop_first=True)
        df.columns = [str(c) for c in df.columns]

    X_train, X_test, y_train, y_test = split_data(df)

    # Scale numeric features
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    X_train_scaled, X_test_scaled, scaler = scale_numeric_features(X_train, X_test, numeric_cols)

    return X_train_scaled, X_test_scaled, y_train, y_test, encoders, scaler


# ──────────────────────────────────────────────────────────────────────────────
# STEP 3 — Model Training with SMOTE
# ──────────────────────────────────────────────────────────────────────────────
def step_train(X_train, y_train):
    print("\n" + "=" * 60)
    print("  STEP 3: Model Training (SMOTE + GridSearchCV)")
    print("=" * 60)

    # Apply SMOTE
    X_train_sm, y_train_sm = apply_smote(X_train, y_train)

    # Train Logistic Regression
    print("\n--- Logistic Regression ---")
    lr_model = train_logistic_regression(X_train_sm, y_train_sm)
    save_model(lr_model, os.path.join(MODEL_DIR, "logistic_regression.pkl"))

    # Train Random Forest
    print("\n--- Random Forest ---")
    rf_model = train_random_forest(X_train_sm, y_train_sm)
    save_model(rf_model, os.path.join(MODEL_DIR, "random_forest.pkl"))

    return lr_model, rf_model


# ──────────────────────────────────────────────────────────────────────────────
# STEP 4 — Evaluation
# ──────────────────────────────────────────────────────────────────────────────
def step_evaluate(lr_model, rf_model, X_test, y_test, X_train):
    print("\n" + "=" * 60)
    print("  STEP 4: Model Evaluation")
    print("=" * 60)

    lr_metrics = evaluate_model(lr_model, X_test, y_test, "Logistic Regression")
    rf_metrics = evaluate_model(rf_model, X_test, y_test, "Random Forest")

    # Confusion matrices
    plot_confusion_matrix(lr_model, X_test, y_test, "Logistic Regression", OUTPUT_DIR)
    plot_confusion_matrix(rf_model, X_test, y_test, "Random Forest", OUTPUT_DIR)

    # ROC curves
    plot_roc_curves(
        {"Logistic Regression": lr_model, "Random Forest": rf_model},
        X_test, y_test, OUTPUT_DIR
    )

    # Feature importance (RF)
    feature_names = X_train.columns.tolist() if hasattr(X_train, "columns") else [f"f{i}" for i in range(X_train.shape[1])]
    fi_df = get_feature_importance(rf_model, feature_names, top_n=15)
    plot_feature_importance(fi_df, "Random Forest", OUTPUT_DIR)

    # Feature importance (LR)
    fi_lr = get_feature_importance(lr_model, feature_names, top_n=15)
    plot_feature_importance(fi_lr, "Logistic Regression", OUTPUT_DIR)

    # Comparison table
    comparison = compare_models([lr_metrics, rf_metrics], OUTPUT_DIR)

    return lr_metrics, rf_metrics, comparison


# ──────────────────────────────────────────────────────────────────────────────
# STEP 5 — Customer Segmentation
# ──────────────────────────────────────────────────────────────────────────────
def step_segment():
    print("\n" + "=" * 60)
    print("  STEP 5: Customer Segmentation")
    print("=" * 60)

    # Load original data for segmentation (pre-encoding)
    df_raw = load_data(DATA_PATH)
    df_raw = clean_data(df_raw)
    # Restore Churn to string for filtering
    if df_raw["Churn"].dtype != object:
        df_raw["Churn"] = df_raw["Churn"].map({1: "Yes", 0: "No"})

    seg_features = ["tenure", "MonthlyCharges"]
    X_seg, seg_scaler, df_churn = prepare_segmentation_data(df_raw, seg_features)

    # Optimal k analysis
    k_results = find_optimal_k(X_seg, k_range=range(2, 9), output_dir=OUTPUT_DIR)
    print("\nSilhouette scores by k:")
    for k, v in k_results.items():
        print(f"  k={k}: silhouette={v['silhouette']:.4f}")

    # Run K-Means with k=3
    labels, km_model, sil_score = run_kmeans(X_seg, n_clusters=3)

    # Profile segments
    profiles = profile_segments(df_churn, labels, seg_features)

    # Campaign recommendations
    recommendations = generate_recommendations(profiles)

    # Cluster visualization
    plot_clusters_2d(X_seg, labels, OUTPUT_DIR)

    # Save segmentation model and scaler
    save_model(km_model, os.path.join(MODEL_DIR, "kmeans_segmentation.pkl"))
    save_model(seg_scaler, os.path.join(MODEL_DIR, "seg_scaler.pkl"))

    return sil_score, profiles, recommendations


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "█" * 60)
    print("  CUSTOMER CHURN PREDICTION MODEL")
    print("  End-to-End Machine Learning Pipeline")
    print("█" * 60)

    # Step 0: Generate data
    step_generate_data()

    # Step 1: EDA
    df_raw = load_data(DATA_PATH)
    step_eda(df_raw)

    # Step 2: Preprocess
    X_train, X_test, y_train, y_test, encoders, scaler = step_preprocess()
    
    # Save preprocessing objects for the web app
    save_model(encoders, os.path.join(MODEL_DIR, "encoders.pkl"))
    save_model(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

    # Step 3: Train
    lr_model, rf_model = step_train(X_train, y_train)

    # Step 4: Evaluate
    lr_metrics, rf_metrics, comparison = step_evaluate(lr_model, rf_model, X_test, y_test, X_train)

    # Step 5: Segment
    sil_score, profiles, recommendations = step_segment()

    # ── Final Summary ──
    print("\n" + "█" * 60)
    print("  PIPELINE COMPLETE — SUMMARY")
    print("█" * 60)
    print(f"\n  📊 Random Forest Accuracy:  {rf_metrics['Accuracy']:.4f}")
    print(f"  📊 Random Forest F1-Score:  {rf_metrics['F1-Score']:.4f}")
    print(f"  📊 Random Forest ROC-AUC:   {rf_metrics['ROC-AUC']:.4f}")
    print(f"  📊 Logistic Regression Acc:  {lr_metrics['Accuracy']:.4f}")
    print(f"  📊 Logistic Regression F1:   {lr_metrics['F1-Score']:.4f}")
    print(f"  📊 Silhouette Score (k=3):   {sil_score:.4f}")
    print(f"\n  📁 Models saved to:          {MODEL_DIR}/")
    print(f"  📁 Outputs saved to:         {OUTPUT_DIR}/")
    print(f"\n  ✅ All tasks completed successfully!")
    print("█" * 60 + "\n")


if __name__ == "__main__":
    main()
