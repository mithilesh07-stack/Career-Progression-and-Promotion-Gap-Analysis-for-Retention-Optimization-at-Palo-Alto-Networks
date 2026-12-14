"""Unit tests validating data ingestion, feature engineering, clustering, scoring, and KPIs."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analytics import (
    department_breakdown,
    manager_stability_breakdown,
    role_stagnation_breakdown,
    run_analysis_pipeline,
)
from src.clustering import CLUSTER_ORDER
from src.data_loader import load_hr_data
from src.kpis import compute_career_kpis


class CareerProgressionAnalyticsTests(unittest.TestCase):
    """Verify end-to-end correctness of the Palo Alto career progression pipeline."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.result = run_analysis_pipeline()

    def test_ingestion_and_outlier_split(self) -> None:
        bundle = load_hr_data()
        self.assertEqual(len(bundle.raw), 1470)
        self.assertEqual(len(bundle.engineered), 1470)
        self.assertEqual(len(bundle.clean) + len(bundle.outliers), 1470)
        self.assertEqual(len(bundle.clean), 1437)
        self.assertEqual(len(bundle.outliers), 33)

    def test_zero_tenure_division_safety(self) -> None:
        df = self.result.scored_all
        zero_tenure = df[df["YearsAtCompany"] == 0]
        self.assertEqual(len(zero_tenure), 44)
        self.assertFalse(zero_tenure[["PromotionGapRatio", "RoleStagnationIndex", "TrainingIntensityScore", "ManagerStabilityRatio"]].isna().any().any())
        self.assertTrue((zero_tenure["PromotionGapRatio"] >= 0).all())

    def test_clustering_quality_and_semantic_labels(self) -> None:
        art = self.result.clustering
        self.assertEqual(art.n_clusters, 5)
        self.assertGreater(art.kmeans_silhouette, 0.20)
        self.assertGreater(art.hierarchical_silhouette, 0.20)
        self.assertGreater(art.kmeans_vs_ward_ari, 0.70)
        labels = set(self.result.scored_clean["CareerCluster"].unique())
        self.assertEqual(labels, set(CLUSTER_ORDER))

    def test_retention_opportunity_criteria(self) -> None:
        df = self.result.scored_clean
        opps = df[df["IsRetentionOpportunity"]]
        self.assertGreater(len(opps), 200)
        # Must be active, satisfied, engaged, and low immediate flight risk
        self.assertTrue((opps["Attrition"] == 0).all())
        self.assertTrue((opps["JobSatisfaction"] >= 3).all())
        self.assertTrue((opps["EngagementComposite"] >= 2.5).all())
        self.assertTrue((opps["AttritionRiskProb"] < 0.30).all())
        # Must exhibit at least one stagnation signal
        has_signal = (
            opps["PromotionGapScore"].isin(["Medium", "High"])
            | (opps["PromotionGapRatio"] >= 0.50)
            | (opps["RoleStagnationIndex"] >= 0.75)
        )
        self.assertTrue(has_signal.all())

    def test_kpis_and_breakdowns(self) -> None:
        df = self.result.scored_clean
        kpis = compute_career_kpis(df)
        self.assertEqual(kpis.headcount, 1437)
        self.assertEqual(kpis.active_headcount, 1204)
        self.assertGreater(kpis.manager_stability_multiplier, 2.0)

        dept_df = department_breakdown(df)
        self.assertEqual(len(dept_df), 3)
        self.assertEqual(int(dept_df["Employees"].sum()), 1437)

        role_df = role_stagnation_breakdown(df)
        self.assertEqual(len(role_df), 9)

        mgr_df = manager_stability_breakdown(df)
        self.assertEqual(len(mgr_df), 4)

        empty_kpis = compute_career_kpis(df.iloc[0:0])
        self.assertEqual(empty_kpis.headcount, 0)
        self.assertIsNone(empty_kpis.manager_stability_multiplier)


if __name__ == "__main__":
    unittest.main()
