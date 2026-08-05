"""
data_preprocessing.py
Handles loading, cleaning, encoding, and splitting the telecom churn dataset.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def load_data(filepath):
    """Load the telecom churn CSV and return a DataFrame."""
    df = pd.read_csv(filepath)
    print(f"[INFO] Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def clean_data(df):
    """Handle missing values and fix data types.

    - Convert blank TotalCharges to NaN, then to float, and fill with median.
    - Drop customerID (not a feature).
    """
    df = df.copy()

    # TotalCharges contains some blank strings in the real Kaggle data
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    median_tc = df["TotalCharges"].median()
    df["TotalCharges"].fillna(median_tc, inplace=True)

    # Drop customerID — not predictive
    if "customerID" in df.columns:
        df.drop("customerID", axis=1, inplace=True)

    print(f"[INFO] Cleaned dataset: {df.isnull().sum().sum()} remaining nulls")
    return df


def encode_features(df):
    """Encode categorical features.

    - Binary features → LabelEncoder (0/1).
    - Multi-class features → One-Hot Encoding.
    - Target 'Churn' → 1 (Yes) / 0 (No).

    Returns the encoded DataFrame and a dict of fitted encoders.
    """
    df = df.copy()

    # Encode target
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # Binary columns (two unique values)
    binary_cols = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
    label_encoders = {}
    for col in binary_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    # Multi-class categorical columns → one-hot
    multi_cat_cols = [
        "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
        "Contract", "PaymentMethod",
    ]
    df = pd.get_dummies(df, columns=multi_cat_cols, drop_first=True)

    # Ensure all column names are strings (pandas get_dummies can create bool columns)
    df.columns = [str(c) for c in df.columns]

    print(f"[INFO] Encoded dataset: {df.shape[1]} features")
    return df, label_encoders


def split_data(df, target_col="Churn", test_size=0.2, random_state=42):
    """Split into train/test sets with stratification on the target.

    Returns X_train, X_test, y_train, y_test.
    """
    X = df.drop(target_col, axis=1)
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"[INFO] Train set: {X_train.shape[0]} samples | Test set: {X_test.shape[0]} samples")
    print(f"[INFO] Churn rate — Train: {y_train.mean():.3f} | Test: {y_test.mean():.3f}")
    return X_train, X_test, y_train, y_test


def preprocess_pipeline(filepath):
    """Run the full preprocessing pipeline.

    Returns X_train, X_test, y_train, y_test, encoders.
    """
    df = load_data(filepath)
    df = clean_data(df)
    df, encoders = encode_features(df)
    X_train, X_test, y_train, y_test = split_data(df)
    return X_train, X_test, y_train, y_test, encoders
