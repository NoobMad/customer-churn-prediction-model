"""
model_training.py
Trains Logistic Regression and Random Forest classifiers with SMOTE
for handling class imbalance, and hyperparameter tuning via GridSearchCV.
"""

import os
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline


def apply_smote(X_train, y_train, random_state=42):
    """Oversample the minority class (churn=1) using SMOTE.

    Returns resampled X_train, y_train.
    """
    smote = SMOTE(random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    print(f"[INFO] SMOTE applied — Before: {len(y_train)} | After: {len(y_resampled)}")
    print(f"       Class distribution after SMOTE: {dict(zip(*np.unique(y_resampled, return_counts=True)))}")
    return X_resampled, y_resampled


def train_logistic_regression(X_train, y_train, random_state=42):
    """Train a Logistic Regression model with hyperparameter tuning.

    Uses GridSearchCV over C and penalty parameters.
    Returns the best fitted model.
    """
    param_grid = {
        "C": [0.01, 0.1, 1, 10],
        "penalty": ["l2"],
        "solver": ["lbfgs"],
        "max_iter": [1000],
    }

    lr = LogisticRegression(random_state=random_state)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    grid = GridSearchCV(lr, param_grid, cv=cv, scoring="f1", n_jobs=-1, verbose=0)
    grid.fit(X_train, y_train)

    best = grid.best_estimator_
    print(f"[INFO] Logistic Regression — Best params: {grid.best_params_}")
    print(f"       Best CV F1: {grid.best_score_:.4f}")
    return best


def train_random_forest(X_train, y_train, random_state=42):
    """Train a Random Forest classifier with hyperparameter tuning.

    Uses GridSearchCV over n_estimators, max_depth, and min_samples_split.
    Returns the best fitted model.
    """
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [10, 15, 20, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    }

    rf = RandomForestClassifier(random_state=random_state, class_weight="balanced")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    grid = GridSearchCV(rf, param_grid, cv=cv, scoring="f1", n_jobs=-1, verbose=0)
    grid.fit(X_train, y_train)

    best = grid.best_estimator_
    print(f"[INFO] Random Forest — Best params: {grid.best_params_}")
    print(f"       Best CV F1: {grid.best_score_:.4f}")
    return best


def save_model(model, filepath):
    """Persist a trained model to disk using joblib."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"[INFO] Model saved to {filepath}")


def load_model(filepath):
    """Load a persisted model from disk."""
    model = joblib.load(filepath)
    print(f"[INFO] Model loaded from {filepath}")
    return model
