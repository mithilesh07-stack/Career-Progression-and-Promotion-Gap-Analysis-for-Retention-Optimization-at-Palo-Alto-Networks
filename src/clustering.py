"""Unsupervised career path clustering (K-Means + Hierarchical Ward validation)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

CLUSTER_FEATURES: List[str] = [
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
    "TrainingTimesLastYear",
    "JobLevel",
    "PromotionGapRatio",
    "RoleStagnationIndex",
    "TrainingIntensityScore",
    "ManagerStabilityRatio",
]

CLUSTER_ORDER: List[str] = [
    "Fast-Track / Actively Advancing",
    "Stable Long-Term Contributors",
    "Early-Career / Onboarding Explorers",
    "Early-Tenure Promotion-Stalled",
    "High-Risk Long-Tenure Stagnation",
]


@dataclass(frozen=True)
class ClusteringArtifacts:
    """Fitted clustering models, validation metrics, and cluster profile summary."""

    n_clusters: int
    kmeans_silhouette: float
    hierarchical_silhouette: float
    calinski_harabasz: float
    davies_bouldin: float
    kmeans_vs_ward_ari: float
    pca_variance_ratio: List[float]
    cluster_profiles: pd.DataFrame
    elbow_table: pd.DataFrame


def _label_clusters_from_centroids(clean_df: pd.DataFrame) -> Dict[int, str]:
    """Assign deterministic semantic labels based on cluster centroid properties."""
    stats = clean_df.groupby("RawCluster").agg(
        tenure=("YearsAtCompany", "mean"),
        promo_yrs=("YearsSinceLastPromotion", "mean"),
        promo_ratio=("PromotionGapRatio", "mean"),
        mgr_yrs=("YearsWithCurrManager", "mean"),
    )

    mapping: Dict[int, str] = {}
    remaining = set(stats.index.tolist())

    # 1. Early-Career / Onboarding Explorers: lowest tenure & manager tenure
    early_id = int(stats.loc[list(remaining), "tenure"].idxmin())
    mapping[early_id] = "Early-Career / Onboarding Explorers"
    remaining.remove(early_id)

    # 2. High-Risk Long-Tenure Stagnation: highest years since last promotion among remaining
    long_stag_id = int(stats.loc[list(remaining), "promo_yrs"].idxmax())
    mapping[long_stag_id] = "High-Risk Long-Tenure Stagnation"
    remaining.remove(long_stag_id)

    # 3. Stable Long-Term Contributors: highest remaining tenure (with recent promo vs stalled)
    stable_id = int(stats.loc[list(remaining), "tenure"].idxmax())
    mapping[stable_id] = "Stable Long-Term Contributors"
    remaining.remove(stable_id)

    # 4. Remaining two mid/early-tenure groups: higher PromotionGapRatio is Early-Tenure Promotion-Stalled
    rem_list = sorted(remaining)
    if len(rem_list) == 2:
        c_a, c_b = rem_list
        if stats.loc[c_a, "promo_ratio"] >= stats.loc[c_b, "promo_ratio"]:
            mapping[c_a] = "Early-Tenure Promotion-Stalled"
            mapping[c_b] = "Fast-Track / Actively Advancing"
        else:
            mapping[c_b] = "Early-Tenure Promotion-Stalled"
            mapping[c_a] = "Fast-Track / Actively Advancing"
    else:
        for cid in rem_list:
            mapping[cid] = "Fast-Track / Actively Advancing"

    return mapping


def fit_career_clusters(
    engineered_df: pd.DataFrame,
    n_clusters: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, ClusteringArtifacts]:
    """Fit K-Means on outlier-filtered career features and validate via Ward clustering."""
    df = engineered_df.copy()
    clean_mask = ~df["IsOutlier"]
    clean_df = df.loc[clean_mask].copy()

    scaler = StandardScaler()
    x_clean = scaler.fit_transform(clean_df[CLUSTER_FEATURES])

    # Elbow & silhouette diagnostics across k = 2..7
    elbow_rows = []
    for k in range(2, 8):
        km_k = KMeans(n_clusters=k, random_state=random_state, n_init=20)
        lbl_k = km_k.fit_predict(x_clean)
        ward_k = AgglomerativeClustering(n_clusters=k, linkage="ward")
        lbl_w = ward_k.fit_predict(x_clean)
        elbow_rows.append(
            {
                "k": k,
                "Inertia": round(float(km_k.inertia_), 1),
                "KMeansSilhouette": round(float(silhouette_score(x_clean, lbl_k)), 4),
                "WardSilhouette": round(float(silhouette_score(x_clean, lbl_w)), 4),
                "KMeansWardARI": round(float(adjusted_rand_score(lbl_k, lbl_w)), 4),
            }
        )
    elbow_df = pd.DataFrame(elbow_rows)

    # Primary K-Means & Validation Ward Hierarchical Clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=25)
    km_labels = kmeans.fit_predict(x_clean)

    ward = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    ward_labels = ward.fit_predict(x_clean)

    clean_df["RawCluster"] = km_labels
    clean_df["WardCluster"] = ward_labels
    label_map = _label_clusters_from_centroids(clean_df)

    # Assign semantic cluster labels to ALL records (projecting outliers to nearest centroid)
    x_all = scaler.transform(df[CLUSTER_FEATURES])
    all_raw_labels = kmeans.predict(x_all)
    df["RawCluster"] = all_raw_labels
    df["CareerCluster"] = df["RawCluster"].map(label_map)

    # Store Ward labels for clean rows and nearest-clean-centroid match for outliers
    df["WardCluster"] = -1
    df.loc[clean_mask, "WardCluster"] = ward_labels

    # 2D PCA projection for cluster visualization
    pca = PCA(n_components=2, random_state=random_state)
    pca.fit(x_clean)
    coords = pca.transform(x_all)
    df["PCA1"] = np.round(coords[:, 0], 4)
    df["PCA2"] = np.round(coords[:, 1], 4)

    clean_clustered = df.loc[clean_mask]
    profile_df = (
        clean_clustered.groupby("CareerCluster", as_index=False)
        .agg(
            Employees=("EmployeeID", "count"),
            SharePct=("EmployeeID", lambda s: len(s) / len(clean_clustered) * 100.0),
            AvgAge=("Age", "mean"),
            AvgJobLevel=("JobLevel", "mean"),
            AvgYearsAtCompany=("YearsAtCompany", "mean"),
            AvgYearsInRole=("YearsInCurrentRole", "mean"),
            AvgYearsSincePromo=("YearsSinceLastPromotion", "mean"),
            AvgYearsWithMgr=("YearsWithCurrManager", "mean"),
            AvgTrainingTimes=("TrainingTimesLastYear", "mean"),
            AvgPromoGapRatio=("PromotionGapRatio", "mean"),
            AvgRoleStagnation=("RoleStagnationIndex", "mean"),
            AvgTrainingIntensity=("TrainingIntensityScore", "mean"),
            AvgJobSatisfaction=("JobSatisfaction", "mean"),
            AttritionRatePct=("Attrition", lambda s: s.mean() * 100.0),
        )
    )
    profile_df["CareerCluster"] = pd.Categorical(
        profile_df["CareerCluster"], categories=CLUSTER_ORDER, ordered=True
    )
    profile_df = profile_df.sort_values("CareerCluster").reset_index(drop=True)

    artifacts = ClusteringArtifacts(
        n_clusters=n_clusters,
        kmeans_silhouette=round(float(silhouette_score(x_clean, km_labels)), 4),
        hierarchical_silhouette=round(float(silhouette_score(x_clean, ward_labels)), 4),
        calinski_harabasz=round(float(calinski_harabasz_score(x_clean, km_labels)), 2),
        davies_bouldin=round(float(davies_bouldin_score(x_clean, km_labels)), 4),
        kmeans_vs_ward_ari=round(float(adjusted_rand_score(km_labels, ward_labels)), 4),
        pca_variance_ratio=[round(float(v), 4) for v in pca.explained_variance_ratio_],
        cluster_profiles=profile_df,
        elbow_table=elbow_df,
    )
    return df, artifacts
