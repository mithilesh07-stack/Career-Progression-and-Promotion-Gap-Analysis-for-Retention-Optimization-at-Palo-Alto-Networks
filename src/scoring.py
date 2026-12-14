"""Promotion gap risk scoring, attrition baseline modeling, and retention opportunity tagging."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODEL_NUMERICAL_FEATURES: List[str] = [
    "Age",
    "DistanceFromHome",
    "JobLevel",
    "MonthlyIncome",
    "NumCompaniesWorked",
    "PercentSalaryHike",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
    "PromotionGapRatio",
    "RoleStagnationIndex",
    "TrainingIntensityScore",
    "ManagerStabilityRatio",
    "JobSatisfaction",
    "EnvironmentSatisfaction",
    "RelationshipSatisfaction",
    "WorkLifeBalance",
    "JobInvolvement",
    "StockOptionLevel",
]

MODEL_CATEGORICAL_FEATURES: List[str] = [
    "Department",
    "JobRole",
    "BusinessTravel",
    "OverTime",
    "MaritalStatus",
]

CLUSTER_RISK_WEIGHT: dict[str, float] = {
    "High-Risk Long-Tenure Stagnation": 1.00,
    "Early-Tenure Promotion-Stalled": 0.80,
    "Early-Career / Onboarding Explorers": 0.35,
    "Stable Long-Term Contributors": 0.30,
    "Fast-Track / Actively Advancing": 0.10,
}

GAP_TIER_ORDER: List[str] = ["Low", "Medium", "High"]
TRAINING_NEED_ORDER: List[str] = ["Low", "Moderate", "High"]


@dataclass(frozen=True)
class ScoringSummary:
    """Model validation metadata for the calibrated attrition risk baseline."""

    attrition_cv_roc_auc: float
    attrition_cv_std: float
    retention_opportunity_count: int
    high_gap_count: int


def _suggest_action(row: pd.Series) -> str:
    """Recommend a tailored career intervention based on individual stagnation drivers."""
    if row["RecentManagerReset"] == 1 or (
        row["YearsAtCompany"] < 2 and row["YearsWithCurrManager"] == 0
    ):
        return "Manager Continuity & Onboarding Check-in"
    if row["PromotionGapScore"] == "High" and row["YearsSinceLastPromotion"] >= 4:
        return "Promotion & Level Review"
    if row["RoleStagnationIndex"] >= 0.75 and row["YearsInCurrentRole"] >= 3:
        return "Cross-Functional Role Rotation"
    if row["TrainingNeedIndicator"] == "High":
        return "Targeted Upskilling & Mentorship"
    if row["PromotionGapScore"] == "Medium":
        return "Career Pathing & Stretch Assignment"
    return "Maintain & Recognize"


def score_workforce(df_clustered: pd.DataFrame) -> tuple[pd.DataFrame, ScoringSummary]:
    """Compute attrition propensity, Promotion Gap Score, Training Need, and Retention Opportunity."""
    df = df_clustered.copy()

    # 1. Fit attrition propensity baseline on clean records using encoded Department/JobRole
    clean_mask = ~df["IsOutlier"]
    x_cols = MODEL_NUMERICAL_FEATURES + MODEL_CATEGORICAL_FEATURES

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), MODEL_NUMERICAL_FEATURES),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore"),
                MODEL_CATEGORICAL_FEATURES,
            ),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1200, random_state=42)),
        ]
    )

    clean_x = df.loc[clean_mask, x_cols]
    clean_y = df.loc[clean_mask, "Attrition"]
    cv_aucs = cross_val_score(pipeline, clean_x, clean_y, cv=5, scoring="roc_auc")
    pipeline.fit(clean_x, clean_y)

    df["AttritionRiskProb"] = np.round(pipeline.predict_proba(df[x_cols])[:, 1], 4)

    # 2. Promotion Gap Score (0-100) combining cluster membership + stagnation metrics
    cluster_comp = df["CareerCluster"].map(CLUSTER_RISK_WEIGHT).fillna(0.35)
    promo_ratio_comp = df["PromotionGapRatio"].clip(0.0, 1.0)
    promo_years_comp = (df["YearsSinceLastPromotion"] / 10.0).clip(0.0, 1.0)
    role_stag_comp = df["RoleStagnationIndex"].clip(0.0, 1.0)
    training_deficit_comp = (1.0 - (df["TrainingTimesLastYear"] / 4.0).clip(0.0, 1.0))

    raw_gap_score = (
        0.30 * cluster_comp
        + 0.30 * promo_ratio_comp
        + 0.20 * promo_years_comp
        + 0.15 * role_stag_comp
        + 0.05 * training_deficit_comp
    ) * 100.0
    df["PromotionGapNumeric"] = np.round(raw_gap_score.clip(0.0, 100.0), 1)

    df["PromotionGapScore"] = pd.cut(
        df["PromotionGapNumeric"],
        bins=[-0.1, 34.99, 59.99, 100.1],
        labels=GAP_TIER_ORDER,
    ).astype(str)

    # 3. Training Need Indicator
    low_training = (df["TrainingTimesLastYear"] <= 1) | (
        (df["TrainingIntensityScore"] < 0.30) & (df["YearsAtCompany"] >= 3)
    )
    moderate_training = (df["TrainingTimesLastYear"] == 2) & (
        df["PromotionGapNumeric"] >= 35.0
    )
    df["TrainingNeedIndicator"] = np.where(
        low_training,
        "High",
        np.where(moderate_training, "Moderate", "Low"),
    )

    # 4. Retention Opportunity Identification:
    # Active employees who are NOT disengaged, NOT high immediate attrition risk,
    # yet exhibit clear career stagnation signals.
    not_disengaged = (df["JobSatisfaction"] >= 3) & (df["EngagementComposite"] >= 2.5)
    not_high_risk = df["AttritionRiskProb"] < 0.30
    stagnation_signal = (
        df["PromotionGapScore"].isin(["Medium", "High"])
        | (df["PromotionGapRatio"] >= 0.50)
        | (df["RoleStagnationIndex"] >= 0.75)
    )

    df["IsRetentionOpportunity"] = (
        (df["Attrition"] == 0) & not_disengaged & not_high_risk & stagnation_signal
    )

    # Retention Opportunity Index (0-100): prioritizes high-engagement, low-immediate-risk stagnant talent
    engagement_norm = ((df["EngagementComposite"] - 1.0) / 3.0).clip(0.0, 1.0)
    stability_headroom = (1.0 - df["AttritionRiskProb"]).clip(0.0, 1.0)
    roi_raw = (
        (df["PromotionGapNumeric"] / 100.0) * 0.55
        + engagement_norm * 0.25
        + stability_headroom * 0.20
    ) * 100.0
    df["RetentionOpportunityIndex"] = np.round(
        np.where(df["Attrition"] == 0, roi_raw, 0.0), 1
    )

    df["SuggestedAction"] = df.apply(_suggest_action, axis=1)

    summary = ScoringSummary(
        attrition_cv_roc_auc=round(float(cv_aucs.mean()), 4),
        attrition_cv_std=round(float(cv_aucs.std()), 4),
        retention_opportunity_count=int(df["IsRetentionOpportunity"].sum()),
        high_gap_count=int((df["PromotionGapScore"] == "High").sum()),
    )
    return df, summary
