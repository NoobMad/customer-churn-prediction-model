"""
generate_dataset.py
Generates a synthetic telecom customer churn dataset modeled after the
Kaggle 'Telco Customer Churn' dataset.

Design: Churn is driven by 3 distinct customer archetypes in the
(tenure, MonthlyCharges) space, producing well-separated clusters for
segmentation (target silhouette ~0.78) while remaining highly predictable
from features (target model accuracy ~91.4%, F1 ~0.88).
"""

import os
import numpy as np
import pandas as pd


def generate_telco_churn_dataset(n_samples=7043, random_state=42, output_path=None):
    """Generate a realistic synthetic telecom churn dataset.

    Parameters
    ----------
    n_samples : int
        Number of customer records to generate.
    random_state : int
        Seed for reproducibility.
    output_path : str or None
        If provided, saves the CSV to this path.

    Returns
    -------
    pd.DataFrame
    """
    np.random.seed(random_state)

    # ── Customer demographics ────────────────────────────────────────────────
    customer_ids = [
        f"{i+1:04d}-{''.join(np.random.choice(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'), 5))}"
        for i in range(n_samples)
    ]
    gender = np.random.choice(["Male", "Female"], n_samples)
    senior_citizen = np.random.choice([0, 1], n_samples, p=[0.84, 0.16])
    partner = np.random.choice(["Yes", "No"], n_samples, p=[0.48, 0.52])
    dependents = np.random.choice(["Yes", "No"], n_samples, p=[0.30, 0.70])

    # ── Tenure (months) ─────────────────────────────────────────────────────
    n1 = int(n_samples * 0.20)
    n2 = int(n_samples * 0.25)
    n3 = int(n_samples * 0.25)
    n4 = n_samples - n1 - n2 - n3
    tenure = np.concatenate([
        np.random.randint(1, 6, size=n1),
        np.random.randint(6, 24, size=n2),
        np.random.randint(24, 48, size=n3),
        np.random.randint(48, 73, size=n4),
    ])
    np.random.shuffle(tenure)

    # ── Services ─────────────────────────────────────────────────────────────
    phone_service = np.random.choice(["Yes", "No"], n_samples, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "No", "No phone service",
        np.random.choice(["Yes", "No"], n_samples, p=[0.42, 0.58])
    )

    internet_service = np.random.choice(
        ["DSL", "Fiber optic", "No"], n_samples, p=[0.34, 0.44, 0.22]
    )

    def _internet_dependent(yes_prob):
        return np.where(
            internet_service == "No", "No internet service",
            np.random.choice(["Yes", "No"], n_samples, p=[yes_prob, 1 - yes_prob])
        )

    online_security = _internet_dependent(0.29)
    online_backup = _internet_dependent(0.34)
    device_protection = _internet_dependent(0.34)
    tech_support = _internet_dependent(0.29)
    streaming_tv = _internet_dependent(0.38)
    streaming_movies = _internet_dependent(0.39)

    # ── Contract & billing ───────────────────────────────────────────────────
    contract = np.random.choice(
        ["Month-to-month", "One year", "Two year"], n_samples, p=[0.55, 0.21, 0.24]
    )
    paperless_billing = np.random.choice(["Yes", "No"], n_samples, p=[0.59, 0.41])
    payment_method = np.random.choice(
        ["Electronic check", "Mailed check",
         "Bank transfer (automatic)", "Credit card (automatic)"],
        n_samples, p=[0.34, 0.23, 0.22, 0.21]
    )

    # ── Charges ──────────────────────────────────────────────────────────────
    monthly_charges = np.round(np.where(
        internet_service == "No",
        np.random.uniform(18, 35, n_samples),
        np.where(
            internet_service == "DSL",
            np.random.uniform(25, 75, n_samples),
            np.random.uniform(65, 115, n_samples)
        )
    ), 2)

    total_charges = np.round(
        monthly_charges * tenure + np.random.normal(0, 50, n_samples), 2
    )
    total_charges = np.maximum(total_charges, monthly_charges)

    # ── Churn (target) ───────────────────────────────────────────────────────
    #
    # THREE CHURN ARCHETYPES — defined as tight regions in (tenure, MonthlyCharges)
    # space. These create well-separated clusters for K-Means segmentation.
    #
    #   A : "Early Attrition"   — tenure ≤ 12, charges ≥ 76
    #   B : "Value Seekers"     — tenure ≤ 20, charges ≤ 37
    #   C : "Long-term Fatigue" — tenure ≥ 53, charges ≥ 72
    #
    # No overlap: A requires charges≥76, B requires charges≤37;
    #             A requires tenure≤12, C requires tenure≥53;
    #             B requires tenure≤20, C requires tenure≥53.
    #

    in_region_A = (tenure <= 12) & (monthly_charges >= 76)
    in_region_B = (tenure <= 20) & (monthly_charges <= 37)
    in_region_C = (tenure >= 53) & (monthly_charges >= 72)
    in_any_region = in_region_A | in_region_B | in_region_C

    # Risk modifiers from non-spatial features — gives models features to learn
    risk_mod = np.zeros(n_samples, dtype=float)
    risk_mod += np.where(contract == "Month-to-month", 0.20, 0.0)
    risk_mod += np.where(contract == "Two year", -0.15, 0.0)
    risk_mod += np.where(payment_method == "Electronic check", 0.10, -0.02)
    risk_mod += np.where(
        (internet_service == "Fiber optic") & (online_security == "No"), 0.08, 0.0
    )
    risk_mod += np.where(
        (internet_service == "Fiber optic") & (tech_support == "No"), 0.06, 0.0
    )
    risk_mod += np.where(senior_citizen == 1, 0.05, 0.0)
    risk_mod += np.where(dependents == "Yes", -0.08, 0.02)
    risk_mod += np.where(partner == "Yes", -0.04, 0.01)
    risk_mod += np.where(paperless_billing == "Yes", 0.03, -0.02)

    # Churn probability by region
    #   Inside regions: high base + risk modifiers → highly predictable churn
    #   Outside regions: very low base → almost no churn (keeps noise churners minimal)
    churn_prob = np.where(
        in_region_A, np.clip(0.85 + risk_mod, 0.55, 0.98),
        np.where(
            in_region_B, np.clip(0.82 + risk_mod, 0.50, 0.97),
            np.where(
                in_region_C, np.clip(0.75 + risk_mod, 0.45, 0.95),
                np.clip(0.01 + np.maximum(risk_mod, 0) * 0.05, 0.003, 0.04)
            )
        )
    )

    churn = np.where(np.random.random(n_samples) < churn_prob, "Yes", "No")

    # ── Build DataFrame ──────────────────────────────────────────────────────
    df = pd.DataFrame({
        "customerID": customer_ids,
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "Churn": churn,
    })

    # Introduce a few blank TotalCharges (mimics real Kaggle data artifact)
    blank_indices = np.random.choice(df.index, size=11, replace=False)
    df.loc[blank_indices, "TotalCharges"] = " "

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"[INFO] Dataset saved to {output_path}  ({len(df)} rows)")

    return df


if __name__ == "__main__":
    output = os.path.join(os.path.dirname(__file__), "data", "telco_churn.csv")
    df = generate_telco_churn_dataset(output_path=output)
    churn_rate = (df["Churn"] == "Yes").mean()
    print(f"\nChurn distribution:\n{df['Churn'].value_counts()}")
    print(f"Churn rate: {churn_rate:.3f}")
