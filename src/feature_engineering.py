"""
feature_engineering.py
Creates derived features and performs feature scaling and importance analysis.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def create_derived_features(df):
    """Create new features from existing columns.

    New features:
        - AvgMonthlySpend : TotalCharges / tenure  (guarded against div-by-zero)
        - tenure_group    : Bucketed tenure periods
        - num_services    : Count of subscribed services
        - has_security_backup : 1 if customer has both OnlineSecurity and OnlineBackup
    """
    df = df.copy()

    # Average monthly spend
    df["AvgMonthlySpend"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / df["tenure"],
        df["MonthlyCharges"]
    )

    # Tenure groups
    bins = [0, 12, 24, 48, 60, 72, np.inf]
    labels = ["0-12", "13-24", "25-48", "49-60", "61-72", "72+"]
    df["tenure_group"] = pd.cut(df["tenure"], bins=bins, labels=labels, right=True)

    # Count of subscribed services
    service_cols_binary = [
        "PhoneService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    # Handle both pre-encoded (0/1) and string ("Yes"/"No") formats
    for col in service_cols_binary:
        if col in df.columns:
            if df[col].dtype == object:
                df[col + "_flag"] = (df[col] == "Yes").astype(int)
            else:
                df[col + "_flag"] = df[col]

    flag_cols = [c for c in df.columns if c.endswith("_flag")]
    df["num_services"] = df[flag_cols].sum(axis=1)
    df.drop(columns=flag_cols, inplace=True)

    # Combined security + backup flag
    if "OnlineSecurity" in df.columns and "OnlineBackup" in df.columns:
        if df["OnlineSecurity"].dtype == object:
            df["has_security_backup"] = (
                (df["OnlineSecurity"] == "Yes") & (df["OnlineBackup"] == "Yes")
            ).astype(int)
        else:
            df["has_security_backup"] = (
                (df["OnlineSecurity"] == 1) & (df["OnlineBackup"] == 1)
            ).astype(int)

    print(f"[INFO] Created derived features. Shape: {df.shape}")
    return df


def scale_numeric_features(X_train, X_test, numeric_cols=None):
    """Apply StandardScaler to numeric columns.

    Parameters
    ----------
    X_train, X_test : pd.DataFrame
    numeric_cols : list or None
        If None, auto-detect numeric columns.

    Returns
    -------
    X_train_scaled, X_test_scaled, scaler
    """
    if numeric_cols is None:
        numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()

    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])

    print(f"[INFO] Scaled {len(numeric_cols)} numeric features")
    return X_train_scaled, X_test_scaled, scaler


def get_feature_importance(model, feature_names, top_n=15):
    """Extract feature importances from a fitted model.

    Works with tree-based models (feature_importances_) and linear models (coef_).

    Returns a sorted DataFrame.
    """
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0]) if model.coef_.ndim > 1 else np.abs(model.coef_)
    else:
        raise ValueError("Model does not expose feature importances or coefficients.")

    fi_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values("Importance", ascending=False).head(top_n).reset_index(drop=True)

    return fi_df
