"""Pipeline runner, statistical correlations, and segment aggregations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd
from scipy import stats

from src.clustering import ClusteringArtifacts, fit_career_clusters
from src.data_loader import (
    CAREER_STAGE_ORDER,
    DEFAULT_DATA_PATH,
    MANAGER_BAND_ORDER,
    DatasetBundle,
    load_hr_data,
)
from src.scoring import GAP_TIER_ORDER, ScoringSummary, score_workforce


@dataclass(frozen=True)
class AnalysisPipelineResult:
    """End-to-end processed dataset and model validation artifacts."""

    bundle: DatasetBundle
    scored_all: pd.DataFrame
    scored_clean: pd.DataFrame
    clustering: ClusteringArtifacts
    scoring: ScoringSummary


def run_analysis_pipeline(
    data_path: Path | str = DEFAULT_DATA_PATH,
) -> AnalysisPipelineResult:
    """Execute ingestion, preprocessing, clustering, risk scoring, and opportunity tagging."""
    bundle = load_hr_data(data_path)
    clustered_df, cluster_artifacts = fit_career_clusters(bundle.engineered)
    scored_all, scoring_summary = score_workforce(clustered_df)
    scored_clean = scored_all.loc[~scored_all["IsOutlier"]].copy().reset_index(drop=True)
    return AnalysisPipelineResult(
        bundle=bundle,
        scored_all=scored_all,
        scored_clean=scored_clean,
        clustering=cluster_artifacts,
        scoring=scoring_summary,
    )


def compute_career_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson and Spearman correlation table for structural career drivers."""
    if len(df) < 5:
        return pd.DataFrame()

    pairs = [
        ("YearsAtCompany", "YearsSinceLastPromotion"),
        ("YearsAtCompany", "YearsInCurrentRole"),
        ("YearsWithCurrManager", "Attrition"),
        ("PromotionGapNumeric", "Attrition"),
        ("PromotionGapRatio", "JobSatisfaction"),
        ("TrainingTimesLastYear", "Attrition"),
        ("EngagementComposite", "Attrition"),
        ("JobLevel", "MonthlyIncome"),
    ]
    rows: List[Dict[str, object]] = []
    for x_col, y_col in pairs:
        if df[x_col].nunique() < 2 or df[y_col].nunique() < 2:
            continue
        r_val, p_val = stats.pearsonr(df[x_col], df[y_col])
        rho_val, sp_p = stats.spearmanr(df[x_col], df[y_col])
        rows.append(
            {
                "Metric X": x_col,
                "Metric Y": y_col,
                "Pearson r": round(float(r_val), 4),
                "Pearson p-value": round(float(p_val), 4),
                "Spearman rho": round(float(rho_val), 4),
                "Spearman p-value": round(float(sp_p), 4),
            }
        )
    return pd.DataFrame(rows)


def _aggregate_segment(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Aggregate core career progression, stagnation, and attrition metrics by group."""
    if df.empty:
        return pd.DataFrame()
    agg = (
        df.groupby(group_col, as_index=False)
        .agg(
            Employees=("EmployeeID", "count"),
            ActiveEmployees=("Attrition", lambda s: int((s == 0).sum())),
            AttritionRatePct=("Attrition", lambda s: round(float(s.mean() * 100.0), 2)),
            AvgTenureYrs=("YearsAtCompany", lambda s: round(float(s.mean()), 2)),
            AvgYearsSincePromo=("YearsSinceLastPromotion", lambda s: round(float(s.mean()), 2)),
            AvgPromoGapRatio=("PromotionGapRatio", lambda s: round(float(s.mean()), 3)),
            AvgRoleStagnation=("RoleStagnationIndex", lambda s: round(float(s.mean()), 3)),
            AvgPromoGapScore=("PromotionGapNumeric", lambda s: round(float(s.mean()), 1)),
            HighGapPct=("PromotionGapScore", lambda s: round(float((s == "High").mean() * 100.0), 1)),
            RetentionOpportunities=("IsRetentionOpportunity", "sum"),
            AvgTrainingTimes=("TrainingTimesLastYear", lambda s: round(float(s.mean()), 2)),
            AvgJobSatisfaction=("JobSatisfaction", lambda s: round(float(s.mean()), 2)),
        )
    )
    return agg


def department_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize stagnation and attrition across departments."""
    out = _aggregate_segment(df, "Department")
    return out.sort_values("AvgPromoGapScore", ascending=False).reset_index(drop=True)


def role_stagnation_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize stagnation, promotion gap, and retention opportunity by JobRole."""
    out = _aggregate_segment(df, "JobRole")
    return out.sort_values("AvgPromoGapScore", ascending=False).reset_index(drop=True)


def career_stage_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize metrics across ordered tenure-based career stages."""
    out = _aggregate_segment(df, "CareerStage")
    if out.empty:
        return out
    out["CareerStage"] = pd.Categorical(
        out["CareerStage"], categories=CAREER_STAGE_ORDER, ordered=True
    )
    return out.sort_values("CareerStage").reset_index(drop=True)


def manager_stability_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize manager continuity impact across manager-tenure bands."""
    out = _aggregate_segment(df, "ManagerStabilityIndicator")
    if out.empty:
        return out
    out["ManagerStabilityIndicator"] = pd.Categorical(
        out["ManagerStabilityIndicator"], categories=MANAGER_BAND_ORDER, ordered=True
    )
    return out.sort_values("ManagerStabilityIndicator").reset_index(drop=True)


def gap_tier_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Compare Low, Medium, and High Promotion Gap Score tiers."""
    out = _aggregate_segment(df, "PromotionGapScore")
    if out.empty:
        return out
    out["PromotionGapScore"] = pd.Categorical(
        out["PromotionGapScore"], categories=GAP_TIER_ORDER, ordered=True
    )
    return out.sort_values("PromotionGapScore").reset_index(drop=True)


def department_role_heatmap(df: pd.DataFrame, metric: str = "PromotionGapNumeric") -> pd.DataFrame:
    """Pivot table of mean metric by JobRole x CareerStage for team-level stagnation heatmaps."""
    if df.empty:
        return pd.DataFrame()
    pivot = df.pivot_table(
        index="JobRole",
        columns="CareerStage",
        values=metric,
        aggfunc="mean",
    )
    ordered_cols = [c for c in CAREER_STAGE_ORDER if c in pivot.columns]
    return pivot[ordered_cols].round(1)
