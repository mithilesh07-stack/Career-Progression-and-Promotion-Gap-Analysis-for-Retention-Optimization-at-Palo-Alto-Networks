"""Data ingestion, schema validation, outlier flagging, and career feature engineering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = ROOT_DIR / "data" / "palo_alto_hr_attrition.csv"

REQUIRED_COLUMNS: List[str] = [
    "Age",
    "Attrition",
    "BusinessTravel",
    "DailyRate",
    "Department",
    "DistanceFromHome",
    "Education",
    "EducationField",
    "EnvironmentSatisfaction",
    "Gender",
    "HourlyRate",
    "JobInvolvement",
    "JobLevel",
    "JobRole",
    "JobSatisfaction",
    "MaritalStatus",
    "MonthlyIncome",
    "MonthlyRate",
    "NumCompaniesWorked",
    "OverTime",
    "PercentSalaryHike",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]

CAREER_STAGE_ORDER: List[str] = [
    "Early Career (0-2 yrs)",
    "Mid-Career Growth (3-6 yrs)",
    "Established (7-12 yrs)",
    "Senior / Veteran (13+ yrs)",
]

MANAGER_BAND_ORDER: List[str] = [
    "<1 yr (New/Changed)",
    "1-2 yrs",
    "3-5 yrs",
    "6+ yrs",
]

EDUCATION_LABELS = {
    1: "Below College",
    2: "College",
    3: "Bachelor",
    4: "Master",
    5: "Doctor",
}

MAX_CLEAN_COMPANY_TENURE = 25
MAX_CLEAN_TOTAL_EXPERIENCE = 35


@dataclass(frozen=True)
class DatasetBundle:
    """Validated HR dataset with engineered career-progression metrics."""

    raw: pd.DataFrame
    engineered: pd.DataFrame
    clean: pd.DataFrame
    outliers: pd.DataFrame


def _assign_career_stage(years_at_company: pd.Series) -> pd.Series:
    return pd.cut(
        years_at_company,
        bins=[-0.1, 2.0, 6.0, 12.0, 100.0],
        labels=CAREER_STAGE_ORDER,
    ).astype(str)


def _assign_manager_band(years_with_mgr: pd.Series) -> pd.Series:
    return pd.cut(
        years_with_mgr,
        bins=[-0.1, 0.9, 2.9, 5.9, 100.0],
        labels=MANAGER_BAND_ORDER,
    ).astype(str)


def engineer_career_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived career-stagnation, training, and manager-stability features."""
    out = df.copy()
    out.insert(0, "EmployeeID", [f"PAN-{i + 1:04d}" for i in range(len(out))])

    # Guard against division by zero for new hires (YearsAtCompany == 0)
    safe_tenure = out["YearsAtCompany"].clip(lower=1).astype(float)

    out["PromotionGapRatio"] = (out["YearsSinceLastPromotion"] / safe_tenure).round(4)
    out["RoleStagnationIndex"] = (out["YearsInCurrentRole"] / safe_tenure).round(4)
    out["TrainingIntensityScore"] = (out["TrainingTimesLastYear"] / safe_tenure).round(4)
    out["ManagerStabilityRatio"] = (out["YearsWithCurrManager"] / safe_tenure).round(4)

    out["ManagerStabilityIndicator"] = _assign_manager_band(out["YearsWithCurrManager"])
    out["RecentManagerReset"] = (
        (out["YearsAtCompany"] >= 2) & (out["YearsWithCurrManager"] == 0)
    ).astype(int)
    out["CareerStage"] = _assign_career_stage(out["YearsAtCompany"])

    out["EngagementComposite"] = (
        out[
            [
                "JobSatisfaction",
                "EnvironmentSatisfaction",
                "RelationshipSatisfaction",
                "JobInvolvement",
                "WorkLifeBalance",
            ]
        ]
        .mean(axis=1)
        .round(3)
    )
    out["EducationLabel"] = out["Education"].map(EDUCATION_LABELS).fillna("Unknown")
    out["AttritionLabel"] = np.where(out["Attrition"] == 1, "Left", "Active")
    out["OverTimeFlag"] = (out["OverTime"] == "Yes").astype(int)

    # Late-career edge-case flag (>25 yrs at company or >35 yrs total working years)
    out["IsOutlier"] = (
        (out["YearsAtCompany"] > MAX_CLEAN_COMPANY_TENURE)
        | (out["TotalWorkingYears"] > MAX_CLEAN_TOTAL_EXPERIENCE)
    )
    return out


def load_hr_data(data_path: Path | str = DEFAULT_DATA_PATH) -> DatasetBundle:
    """Load, validate, and engineer the Palo Alto Networks HR attrition dataset."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    raw = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if raw[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Dataset contains unexpected null values in required fields.")

    engineered = engineer_career_features(raw)
    clean = engineered.loc[~engineered["IsOutlier"]].copy().reset_index(drop=True)
    outliers = engineered.loc[engineered["IsOutlier"]].copy().reset_index(drop=True)

    return DatasetBundle(
        raw=raw,
        engineered=engineered,
        clean=clean,
        outliers=outliers,
    )
