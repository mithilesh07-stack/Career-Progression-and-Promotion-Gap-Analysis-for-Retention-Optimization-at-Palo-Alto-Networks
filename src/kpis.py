"""Core Key Performance Indicators (KPIs) for Palo Alto Networks Career Progression."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass(frozen=True)
class CareerKPIs:
    """Structured container for the five core career progression & retention KPIs."""

    headcount: int
    active_headcount: int
    attrition_rate_pct: float
    dominant_cluster: str
    stagnation_cluster_share_pct: float
    avg_promotion_gap_score: float
    high_gap_share_pct: float
    avg_retention_opportunity_index: float
    retention_opportunity_count: int
    retention_opportunity_pct_active: float
    high_training_need_pct: float
    avg_training_times: float
    avg_manager_tenure: float
    new_manager_attrition_pct: Optional[float]
    anchored_manager_attrition_pct: Optional[float]
    manager_stability_multiplier: Optional[float]


def compute_career_kpis(df: pd.DataFrame) -> CareerKPIs:
    """Compute the five core career-progression KPIs from a (possibly filtered) DataFrame."""
    if df.empty:
        return CareerKPIs(
            headcount=0,
            active_headcount=0,
            attrition_rate_pct=0.0,
            dominant_cluster="N/A",
            stagnation_cluster_share_pct=0.0,
            avg_promotion_gap_score=0.0,
            high_gap_share_pct=0.0,
            avg_retention_opportunity_index=0.0,
            retention_opportunity_count=0,
            retention_opportunity_pct_active=0.0,
            high_training_need_pct=0.0,
            avg_training_times=0.0,
            avg_manager_tenure=0.0,
            new_manager_attrition_pct=None,
            anchored_manager_attrition_pct=None,
            manager_stability_multiplier=None,
        )

    headcount = int(len(df))
    active_df = df.loc[df["Attrition"] == 0]
    active_headcount = int(len(active_df))
    attrition_rate_pct = float(df["Attrition"].mean() * 100.0)

    dominant_cluster = str(df["CareerCluster"].mode().iloc[0])
    stagnation_clusters = {
        "Early-Tenure Promotion-Stalled",
        "High-Risk Long-Tenure Stagnation",
    }
    stagnation_cluster_share_pct = float(
        df["CareerCluster"].isin(stagnation_clusters).mean() * 100.0
    )

    avg_gap = float(df["PromotionGapNumeric"].mean())
    high_gap_share_pct = float((df["PromotionGapScore"] == "High").mean() * 100.0)

    if active_headcount > 0:
        avg_roi = float(active_df["RetentionOpportunityIndex"].mean())
        opp_count = int(active_df["IsRetentionOpportunity"].sum())
        opp_pct_active = float(opp_count / active_headcount * 100.0)
    else:
        avg_roi = 0.0
        opp_count = 0
        opp_pct_active = 0.0

    high_training_need_pct = float(
        (df["TrainingNeedIndicator"] == "High").mean() * 100.0
    )
    avg_training_times = float(df["TrainingTimesLastYear"].mean())
    avg_manager_tenure = float(df["YearsWithCurrManager"].mean())

    new_mgr = df.loc[df["YearsWithCurrManager"] < 1]
    anch_mgr = df.loc[df["YearsWithCurrManager"] >= 6]
    new_mgr_att = float(new_mgr["Attrition"].mean() * 100.0) if len(new_mgr) > 0 else None
    anch_mgr_att = (
        float(anch_mgr["Attrition"].mean() * 100.0) if len(anch_mgr) > 0 else None
    )
    if (
        new_mgr_att is not None
        and anch_mgr_att is not None
        and anch_mgr_att > 0
    ):
        multiplier = round(new_mgr_att / anch_mgr_att, 2)
    else:
        multiplier = None

    return CareerKPIs(
        headcount=headcount,
        active_headcount=active_headcount,
        attrition_rate_pct=round(attrition_rate_pct, 2),
        dominant_cluster=dominant_cluster,
        stagnation_cluster_share_pct=round(stagnation_cluster_share_pct, 1),
        avg_promotion_gap_score=round(avg_gap, 1),
        high_gap_share_pct=round(high_gap_share_pct, 1),
        avg_retention_opportunity_index=round(avg_roi, 1),
        retention_opportunity_count=opp_count,
        retention_opportunity_pct_active=round(opp_pct_active, 1),
        high_training_need_pct=round(high_training_need_pct, 1),
        avg_training_times=round(avg_training_times, 2),
        avg_manager_tenure=round(avg_manager_tenure, 2),
        new_manager_attrition_pct=round(new_mgr_att, 2) if new_mgr_att is not None else None,
        anchored_manager_attrition_pct=round(anch_mgr_att, 2) if anch_mgr_att is not None else None,
        manager_stability_multiplier=multiplier,
    )
