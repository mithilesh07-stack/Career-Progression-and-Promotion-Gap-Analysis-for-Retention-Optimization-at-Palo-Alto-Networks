"""Generate publication-quality 300-DPI charts for Palo Alto Networks reports and videos."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analytics import (
    department_role_heatmap,
    gap_tier_breakdown,
    manager_stability_breakdown,
    role_stagnation_breakdown,
    run_analysis_pipeline,
)

OUT_DIR = ROOT / "reports" / "figures"

PALETTE = {
    "navy": "#0F4C81",
    "teal": "#2A9D8F",
    "amber": "#E9A03B",
    "orange": "#F46D43",
    "coral": "#C0392B",
    "slate": "#475569",
    "light": "#E2E8F0",
}

CLUSTER_COLORS = {
    "Fast-Track / Actively Advancing": PALETTE["teal"],
    "Stable Long-Term Contributors": PALETTE["navy"],
    "Early-Career / Onboarding Explorers": PALETTE["amber"],
    "Early-Tenure Promotion-Stalled": PALETTE["orange"],
    "High-Risk Long-Tenure Stagnation": PALETTE["coral"],
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.family": "DejaVu Sans",
            "font.size": 10.0,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
        }
    )


def save_fig(fig: plt.Figure, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig1_cluster_distribution(df_clean: pd.DataFrame, profiles: pd.DataFrame, pca_var: list[float]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    prof = profiles.sort_values("Employees", ascending=True)
    colors = [CLUSTER_COLORS[str(c)] for c in prof["CareerCluster"]]
    bars = ax1.barh(prof["CareerCluster"].astype(str), prof["Employees"], color=colors, edgecolor="white")
    ax1.set_xlim(0, prof["Employees"].max() * 1.38)
    ax1.set_xlabel("Employee Count (Clean Cohort, n = 1,437)")
    ax1.set_title("Career Path Clusters & Attrition Rates")
    ax1.grid(axis="x", alpha=0.6)

    for bar, (_, r) in zip(bars, prof.iterrows()):
        w = bar.get_width()
        ax1.text(
            w + 8,
            bar.get_y() + bar.get_height() / 2,
            f"{int(w)} ({r['SharePct']:.1f}%) | Attr: {r['AttritionRatePct']:.1f}%",
            va="center",
            fontsize=8.8,
            color="#0F172A",
        )

    for label, color in CLUSTER_COLORS.items():
        sub = df_clean[df_clean["CareerCluster"] == label]
        ax2.scatter(
            sub["PCA1"],
            sub["PCA2"],
            s=18,
            alpha=0.68,
            color=color,
            label=label,
            edgecolors="none",
        )
    ax2.set_title(f"2D PCA Cluster Projection ({sum(pca_var)*100:.1f}% Variance Explained)")
    ax2.set_xlabel(f"PC1 — Tenure & Seniority ({pca_var[0]*100:.1f}%)")
    ax2.set_ylabel(f"PC2 — Stagnation vs Onboarding ({pca_var[1]*100:.1f}%)")
    ax2.grid(alpha=0.5)
    ax2.legend(frameon=True, fontsize=7.8, loc="upper right")

    fig.tight_layout(pad=2.0)
    save_fig(fig, "fig1_cluster_distribution.png")


def make_fig2_clustering_validation(elbow_df: pd.DataFrame, profiles: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0))

    ax1.plot(elbow_df["k"], elbow_df["KMeansSilhouette"], marker="o", lw=2.2, color=PALETTE["navy"], label="K-Means Silhouette")
    ax1.plot(elbow_df["k"], elbow_df["WardSilhouette"], marker="s", lw=2.0, linestyle="--", color=PALETTE["teal"], label="Ward Hierarchical Silhouette")
    ax1.plot(elbow_df["k"], elbow_df["KMeansWardARI"], marker="^", lw=2.0, color=PALETTE["amber"], label="K-Means vs Ward ARI")
    ax1.axvline(5, color=PALETTE["coral"], linestyle=":", lw=1.6, label="Selected k = 5 (ARI = 0.788)")
    ax1.set_title("Unsupervised Clustering Validation (k = 2..7)")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Metric Score")
    ax1.set_ylim(0.15, 0.90)
    ax1.grid(alpha=0.6)
    ax1.legend(frameon=True, fontsize=8.3)

    short_names = [
        "Fast-Track",
        "Stable Long",
        "Early Explore",
        "Early Stalled",
        "Long Stagnation",
    ]
    x = np.arange(len(profiles))
    w = 0.26
    ax2.bar(x - w, profiles["AvgYearsAtCompany"], width=w, color=PALETTE["navy"], label="Years at Company")
    ax2.bar(x, profiles["AvgYearsSincePromo"], width=w, color=PALETTE["coral"], label="Years Since Promo")
    ax2.bar(x + w, profiles["AvgYearsWithMgr"], width=w, color=PALETTE["teal"], label="Years With Manager")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, rotation=15, ha="right", fontsize=8.8)
    ax2.set_ylabel("Mean Years")
    ax2.set_title("Tenure, Promotion Gap & Manager Continuity by Cluster")
    ax2.grid(axis="y", alpha=0.6)
    ax2.legend(frameon=True, fontsize=8.5)

    fig.tight_layout(pad=2.0)
    save_fig(fig, "fig2_clustering_validation.png")


def make_fig3_promotion_gap_by_role(df_clean: pd.DataFrame) -> None:
    role_df = role_stagnation_breakdown(df_clean).sort_values("AvgPromoGapScore", ascending=True)
    tier_df = gap_tier_breakdown(df_clean)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    bars = ax1.barh(role_df["JobRole"], role_df["AvgPromoGapScore"], color=PALETTE["navy"], alpha=0.88)
    ax1.axvline(df_clean["PromotionGapNumeric"].mean(), color=PALETTE["coral"], linestyle="--", lw=1.6, label=f"Mean = {df_clean['PromotionGapNumeric'].mean():.1f}")
    ax1.set_xlim(0, 54)
    ax1.set_xlabel("Mean Promotion Gap Score (0-100)")
    ax1.set_title("Role-Level Promotion Gap Score")
    ax1.grid(axis="x", alpha=0.6)
    ax1.legend(frameon=True, fontsize=8.5)
    for bar, (_, r) in zip(bars, role_df.iterrows()):
        w = bar.get_width()
        ax1.text(w + 0.7, bar.get_y() + bar.get_height() / 2, f"{w:.1f} ({r['HighGapPct']:.0f}% High)", va="center", fontsize=8.3)

    tier_colors = [PALETTE["teal"], PALETTE["amber"], PALETTE["coral"]]
    x = np.arange(len(tier_df))
    b = ax2.bar(x, tier_df["Employees"], color=tier_colors, width=0.52)
    ax2.set_xticks(x)
    ax2.set_xticklabels(tier_df["PromotionGapScore"].astype(str))
    ax2.set_ylabel("Employee Headcount")
    ax2.set_ylim(0, tier_df["Employees"].max() * 1.18)
    ax2.set_title("Promotion Gap Risk Tiers & Attrition Rate")
    ax2.grid(axis="y", alpha=0.6)
    for bar, (_, r) in zip(b, tier_df.iterrows()):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 18,
            f"{int(h)} ({r['AttritionRatePct']:.1f}% attr.)",
            ha="center",
            fontsize=8.8,
        )

    fig.tight_layout(pad=2.0)
    save_fig(fig, "fig3_promotion_gap_by_role.png")


def make_fig4_retention_opportunity(df_clean: pd.DataFrame) -> None:
    active = df_clean[df_clean["Attrition"] == 0].copy()
    opp = active[active["IsRetentionOpportunity"]]
    other = active[~active["IsRetentionOpportunity"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    ax1.scatter(other["PromotionGapNumeric"], other["EngagementComposite"], s=18, color="#CBD5E1", alpha=0.7, label=f"Other Active Staff (n={len(other)})")
    ax1.scatter(opp["PromotionGapNumeric"], opp["EngagementComposite"], s=28, color=PALETTE["navy"], alpha=0.82, label=f"Retention Opportunity (n={len(opp)})")
    ax1.axvline(35.0, color=PALETTE["amber"], linestyle="--", lw=1.6, label="Med/High Gap Cutoff (35)")
    ax1.axhline(2.5, color=PALETTE["teal"], linestyle="--", lw=1.6, label="Engaged Cutoff (2.5)")
    ax1.set_title("Silent Stagnation Quadrant (Active Employees)")
    ax1.set_xlabel("Promotion Gap Score (0-100)")
    ax1.set_ylabel("Composite Engagement Score (1-4)")
    ax1.grid(alpha=0.5)
    ax1.legend(frameon=True, fontsize=8.0, loc="lower left")

    act = opp["SuggestedAction"].value_counts().sort_values(ascending=True)
    bars = ax2.barh(act.index, act.values, color=PALETTE["teal"])
    ax2.set_xlim(0, act.max() * 1.25)
    ax2.set_xlabel("Target Employees (Retention Opportunity Cohort)")
    ax2.set_title("Tailored Career Intervention Mix (n = 331)")
    ax2.grid(axis="x", alpha=0.6)
    for bar in bars:
        w = bar.get_width()
        ax2.text(w + 2, bar.get_y() + bar.get_height() / 2, f"{int(w)} ({w/len(opp)*100:.1f}%)", va="center", fontsize=8.8)

    fig.tight_layout(pad=2.0)
    save_fig(fig, "fig4_retention_opportunity_quadrant.png")


def make_fig5_manager_stability(df_clean: pd.DataFrame) -> None:
    mgr_df = manager_stability_breakdown(df_clean)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0))

    x = np.arange(len(mgr_df))
    bars = ax1.bar(x, mgr_df["AttritionRatePct"], color=[PALETTE["coral"], PALETTE["amber"], PALETTE["teal"], PALETTE["navy"]], width=0.55)
    ax1.set_xticks(x)
    ax1.set_xticklabels(mgr_df["ManagerStabilityIndicator"].astype(str), rotation=12, ha="right", fontsize=8.8)
    ax1.set_ylabel("Attrition Rate (%)")
    ax1.set_ylim(0, 40)
    ax1.set_title("Manager Stability vs. Employee Attrition (2.99x Contrast)")
    ax1.grid(axis="y", alpha=0.6)
    for bar, (_, r) in zip(bars, mgr_df.iterrows()):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%\n(Gap {r['AvgPromoGapScore']:.1f})", ha="center", fontsize=8.5)

    tenured = df_clean[df_clean["YearsAtCompany"] >= 2].copy()
    reset_grp = tenured.groupby("RecentManagerReset")["Attrition"].agg(["count", "mean"]).reset_index()
    reset_grp["Label"] = reset_grp["RecentManagerReset"].map({0: "Continuous Manager\n(1+ yr with mgr)", 1: "Recent Manager Reset\n(<1 yr with mgr)"})
    reset_grp["AttrPct"] = reset_grp["mean"] * 100.0

    b2 = ax2.bar(reset_grp["Label"], reset_grp["AttrPct"], color=[PALETTE["teal"], PALETTE["coral"]], width=0.45)
    ax2.set_ylim(0, 30)
    ax2.set_ylabel("Attrition Rate (%)")
    ax2.set_title("Manager Reset Shock Among Tenured Staff (>=2 Yrs Tenure)")
    ax2.grid(axis="y", alpha=0.6)
    for bar, (_, r) in zip(b2, reset_grp.iterrows()):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.2f}%\n(n={int(r['count'])})", ha="center", fontsize=9.0)

    fig.tight_layout(pad=2.0)
    save_fig(fig, "fig5_manager_stability_impact.png")


def make_fig6_role_stage_heatmap(df_clean: pd.DataFrame) -> None:
    heat = department_role_heatmap(df_clean, metric="PromotionGapNumeric")
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    sns.heatmap(
        heat,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Mean Promotion Gap Score (0-100)"},
        ax=ax,
    )
    ax.set_title("Team-Level Stagnation Heatmap: Job Role x Career Stage")
    ax.set_xlabel("Career Stage (Years at Palo Alto Networks)")
    ax.set_ylabel("Job Role")
    fig.tight_layout(pad=1.6)
    save_fig(fig, "fig6_role_stage_heatmap.png")


def main() -> None:
    setup_style()
    res = run_analysis_pipeline()
    df_clean = res.scored_clean
    make_fig1_cluster_distribution(df_clean, res.clustering.cluster_profiles, res.clustering.pca_variance_ratio)
    make_fig2_clustering_validation(res.clustering.elbow_table, res.clustering.cluster_profiles)
    make_fig3_promotion_gap_by_role(df_clean)
    make_fig4_retention_opportunity(df_clean)
    make_fig5_manager_stability(df_clean)
    make_fig6_role_stage_heatmap(df_clean)
    print(f"Generated 6 figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
