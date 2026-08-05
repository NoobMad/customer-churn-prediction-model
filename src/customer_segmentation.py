"""
customer_segmentation.py
Performs K-Means clustering on churner profiles to identify high-risk
customer segments and generate targeted campaign recommendations.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, silhouette_samples


def prepare_segmentation_data(df, feature_cols=None):
    """Prepare data for customer segmentation.

    Parameters
    ----------
    df : pd.DataFrame
        Original (pre-encoded) DataFrame with Churn column.
    feature_cols : list or None
        Columns to use for clustering. Defaults to
        ['tenure', 'MonthlyCharges'].

    Returns
    -------
    X_scaled : np.ndarray — Scaled features for clustering
    scaler   : StandardScaler — Fitted scaler
    df_churn : pd.DataFrame — Filtered DataFrame (churners only)
    """
    if feature_cols is None:
        feature_cols = ["tenure", "MonthlyCharges"]

    # Filter to churners for segment profiling
    df_churn = df[df["Churn"] == "Yes"].copy() if df["Churn"].dtype == object else df[df["Churn"] == 1].copy()

    # Ensure numeric
    for col in feature_cols:
        df_churn[col] = pd.to_numeric(df_churn[col], errors="coerce")
    df_churn.dropna(subset=feature_cols, inplace=True)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_churn[feature_cols])

    print(f"[INFO] Segmentation data prepared: {X_scaled.shape[0]} churners, {X_scaled.shape[1]} features")
    return X_scaled, scaler, df_churn


def find_optimal_k(X_scaled, k_range=range(2, 9), output_dir="outputs"):
    """Use the Elbow method and silhouette scores to find optimal k.

    Saves an elbow plot and returns a dict of k → (inertia, silhouette).
    """
    os.makedirs(output_dir, exist_ok=True)
    results = {}

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        results[k] = {"inertia": km.inertia_, "silhouette": sil}

    # Elbow plot
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ks = list(results.keys())
    inertias = [results[k]["inertia"] for k in ks]
    silhouettes = [results[k]["silhouette"] for k in ks]

    color1, color2 = "#2563eb", "#dc2626"
    ax1.plot(ks, inertias, "o-", color=color1, linewidth=2, label="Inertia")
    ax1.set_xlabel("Number of Clusters (k)", fontsize=12)
    ax1.set_ylabel("Inertia", fontsize=12, color=color1)
    ax1.tick_params(axis="y", labelcolor=color1)

    ax2 = ax1.twinx()
    ax2.plot(ks, silhouettes, "s--", color=color2, linewidth=2, label="Silhouette Score")
    ax2.set_ylabel("Silhouette Score", fontsize=12, color=color2)
    ax2.tick_params(axis="y", labelcolor=color2)

    ax1.set_title("Elbow Method & Silhouette Analysis", fontsize=14, fontweight="bold")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=11)
    ax1.grid(alpha=0.3)
    plt.tight_layout()

    path = os.path.join(output_dir, "elbow_silhouette.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Elbow/silhouette plot saved: {path}")

    return results


def run_kmeans(X_scaled, n_clusters=3, random_state=42):
    """Fit K-Means and return labels, model, and silhouette score."""
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)

    print(f"[INFO] K-Means (k={n_clusters}) — Silhouette Score: {sil:.4f}")
    return labels, km, sil


def profile_segments(df_churn, labels, feature_cols=None):
    """Generate descriptive statistics per cluster.

    Returns a DataFrame with segment profiles.
    """
    if feature_cols is None:
        feature_cols = ["tenure", "MonthlyCharges"]

    df_seg = df_churn.copy()
    df_seg["Segment"] = labels

    profiles = df_seg.groupby("Segment")[feature_cols].agg(["mean", "median", "count"])
    print(f"\n{'='*60}")
    print("  Customer Segment Profiles")
    print(f"{'='*60}")
    print(profiles.to_string())

    # Generate risk labels
    segment_summary = df_seg.groupby("Segment")[feature_cols].mean()
    segment_summary["Risk_Label"] = ""
    # Assign risk by tenure: shortest tenure = highest risk
    tenure_rank = segment_summary["tenure"].rank()
    for seg in segment_summary.index:
        rank = tenure_rank[seg]
        if rank <= len(segment_summary) / 3:
            segment_summary.loc[seg, "Risk_Label"] = "High Risk"
        elif rank <= 2 * len(segment_summary) / 3:
            segment_summary.loc[seg, "Risk_Label"] = "Medium Risk"
        else:
            segment_summary.loc[seg, "Risk_Label"] = "Low Risk"

    print(f"\n  Segment Risk Labels:")
    for seg, row in segment_summary.iterrows():
        print(f"    Segment {seg}: {row['Risk_Label']} (avg tenure: {row['tenure']:.1f}, avg monthly: ${row['MonthlyCharges']:.2f})")

    return segment_summary


def generate_recommendations(segment_summary):
    """Generate targeted campaign recommendations per segment.

    Returns a dict of segment → recommendation string.
    """
    recommendations = {}
    for seg, row in segment_summary.iterrows():
        risk = row["Risk_Label"]
        if risk == "High Risk":
            recommendations[seg] = (
                f"🔴 HIGH RISK (Segment {seg}): Short-tenure, high-spend churners. "
                "Recommend immediate retention offers: discounted long-term contracts, "
                "loyalty rewards, proactive customer support outreach, and personalized "
                "service bundles."
            )
        elif risk == "Medium Risk":
            recommendations[seg] = (
                f"🟡 MEDIUM RISK (Segment {seg}): Mid-tenure churners with moderate spend. "
                "Recommend engagement campaigns: satisfaction surveys, service upgrade offers, "
                "dedicated account manager assignment, and cross-sell complementary services."
            )
        else:
            recommendations[seg] = (
                f"🟢 LOW RISK (Segment {seg}): Long-tenure churners — likely natural attrition. "
                "Recommend win-back campaigns: re-engagement emails, competitive pricing analysis, "
                "exit interview programs, and alumni referral incentives."
            )

    print(f"\n{'='*60}")
    print("  Campaign Recommendations")
    print(f"{'='*60}")
    for seg, rec in recommendations.items():
        print(f"  {rec}\n")

    return recommendations


def plot_clusters_2d(X_scaled, labels, output_dir="outputs"):
    """Visualize clusters in 2D using PCA.

    Saves a scatter plot of the first two principal components colored by cluster.
    """
    os.makedirs(output_dir, exist_ok=True)

    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(9, 7))
    palette = ["#2563eb", "#dc2626", "#16a34a", "#f59e0b", "#8b5cf6"]
    unique_labels = np.unique(labels)

    for i, label in enumerate(unique_labels):
        mask = labels == label
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   c=palette[i % len(palette)], label=f"Segment {label}",
                   alpha=0.6, s=40, edgecolors="white", linewidth=0.5)

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)", fontsize=12)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)", fontsize=12)
    ax.set_title("Customer Segments (PCA Projection)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    path = os.path.join(output_dir, "cluster_visualization.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Cluster visualization saved: {path}")
    return path
