"""Palo Alto Networks Career Progression, Promotion Gap & Retention Optimization Dashboard."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analytics import (
    career_stage_breakdown,
    compute_career_correlations,
    department_breakdown,
    department_role_heatmap,
    gap_tier_breakdown,
    manager_stability_breakdown,
    role_stagnation_breakdown,
    run_analysis_pipeline,
)
from src.clustering import CLUSTER_ORDER
from src.data_loader import CAREER_STAGE_ORDER
from src.kpis import compute_career_kpis

REPORTS_DIR = ROOT / "reports"

CLUSTER_COLORS = {
    "Fast-Track / Actively Advancing": "#2A9D8F",
    "Stable Long-Term Contributors": "#0F4C81",
    "Early-Career / Onboarding Explorers": "#E9A03B",
    "Early-Tenure Promotion-Stalled": "#F46D43",
    "High-Risk Long-Tenure Stagnation": "#C0392B",
}

GAP_COLORS = {
    "Low": "#2A9D8F",
    "Medium": "#E9A03B",
    "High": "#C0392B",
}

st.set_page_config(
    page_title="Palo Alto Networks | Career Progression & Retention Intelligence",
    page_icon=":shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0F4C81;
        border-radius: 8px;
        padding: 14px 16px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        min-height: 118px;
    }
    .kpi-label {
        font-size: 0.75rem;
        font-weight: 700;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-size: 1.50rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 4px;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.77rem;
        color: #64748B;
        margin-top: 5px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_pipeline_result():
    return run_analysis_pipeline()


def render_kpi_card(label: str, value: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    result = get_pipeline_result()
    cl_art = result.clustering
    scoring = result.scoring

    st.title("Career Progression & Promotion Gap Intelligence — Palo Alto Networks")
    st.caption(
        "Proactive workforce retention analytics uncovering promotion stagnation, career-trajectory clusters, "
        "training deficits, and managerial continuity impact across 1,470 employee records."
    )

    # ------------------------------------------------------------------
    # Sidebar Controls (Department, Role, Career Stage, Gap Slider, Cluster)
    # ------------------------------------------------------------------
    st.sidebar.header("Workforce & Trajectory Filters")

    exclude_outliers = st.sidebar.toggle(
        "Exclude late-career outliers (n = 33)",
        value=True,
        help="Removes extreme late-career edge cases (>25 yrs at company or >35 yrs total experience) per preprocessing spec.",
    )
    base_df = result.scored_clean.copy() if exclude_outliers else result.scored_all.copy()

    active_only = st.sidebar.toggle(
        "Active employees only (Attrition = 0)",
        value=False,
        help="Focus exclusively on current active staff (1,233 total) for live retention planning.",
    )

    all_depts = sorted(base_df["Department"].unique().tolist())
    selected_depts = st.sidebar.multiselect(
        "Department",
        options=all_depts,
        default=all_depts,
    )

    role_pool = sorted(
        base_df.loc[base_df["Department"].isin(selected_depts), "JobRole"].unique().tolist()
    )
    selected_roles = st.sidebar.multiselect(
        "Job Role",
        options=role_pool,
        default=role_pool,
    )

    available_stages = [s for s in CAREER_STAGE_ORDER if s in base_df["CareerStage"].unique()]
    selected_stages = st.sidebar.multiselect(
        "Career Stage",
        options=available_stages,
        default=available_stages,
    )

    available_clusters = [c for c in CLUSTER_ORDER if c in base_df["CareerCluster"].unique()]
    selected_clusters = st.sidebar.multiselect(
        "Career Cluster Explorer",
        options=available_clusters,
        default=available_clusters,
    )

    gap_threshold = st.sidebar.slider(
        "Minimum Promotion Gap Score",
        min_value=0.0,
        max_value=95.0,
        value=0.0,
        step=2.5,
        help="Filter employees whose Promotion Gap Score meets or exceeds this threshold (High risk >= 60).",
    )

    filtered = base_df[
        base_df["Department"].isin(selected_depts)
        & base_df["JobRole"].isin(selected_roles)
        & base_df["CareerStage"].isin(selected_stages)
        & base_df["CareerCluster"].isin(selected_clusters)
        & (base_df["PromotionGapNumeric"] >= gap_threshold)
    ].copy()

    if active_only:
        filtered = filtered[filtered["Attrition"] == 0].copy()

    if filtered.empty:
        st.warning("No employee records match the current filter combination. Widen your sidebar filters.")
        return

    kpis = compute_career_kpis(filtered)

    # ------------------------------------------------------------------
    # Top KPI Strip (5 Required KPIs)
    # ------------------------------------------------------------------
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card(
            "Career Cluster",
            f"{kpis.stagnation_cluster_share_pct:.1f}% Stagnant",
            f"Mode: {kpis.dominant_cluster} (n={kpis.headcount:,})",
        )
    with c2:
        render_kpi_card(
            "Promotion Gap Score",
            f"{kpis.avg_promotion_gap_score:.1f} / 100",
            f"{kpis.high_gap_share_pct:.1f}% in High-Risk Gap tier (>=60)",
        )
    with c3:
        render_kpi_card(
            "Retention Opportunity Index",
            f"{kpis.avg_retention_opportunity_index:.1f} / 100",
            f"{kpis.retention_opportunity_count:,} engaged & stagnant active staff ({kpis.retention_opportunity_pct_active:.1f}%)",
        )
    with c4:
        render_kpi_card(
            "Training Need Indicator",
            f"{kpis.high_training_need_pct:.1f}% High Need",
            f"Avg {kpis.avg_training_times:.2f} trainings/yr across selection",
        )
    with c5:
        mult_txt = (
            f"{kpis.manager_stability_multiplier:.2f}x risk"
            if kpis.manager_stability_multiplier is not None
            else f"{kpis.avg_manager_tenure:.1f} yrs avg"
        )
        sub_txt = (
            f"<1yr mgr: {kpis.new_manager_attrition_pct:.1f}% vs 6+yr: {kpis.anchored_manager_attrition_pct:.1f}%"
            if kpis.new_manager_attrition_pct is not None and kpis.anchored_manager_attrition_pct is not None
            else f"Mean manager tenure: {kpis.avg_manager_tenure:.2f} yrs"
        )
        render_kpi_card("Manager Stability Impact", mult_txt, sub_txt)

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # Five Dashboard Tabs
    # ------------------------------------------------------------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Career Path Clustering",
            "Promotion Gap Monitor",
            "Retention Opportunity Panel",
            "Managerial Insight Dashboard",
            "Executive Summary & Reports",
        ]
    )

    # TAB 1: Career Path Clustering
    with tab1:
        st.subheader("Unsupervised Career Trajectory Segmentation (K-Means + Ward Validation)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("K-Means Silhouette (k=5)", f"{cl_art.kmeans_silhouette:.4f}")
        m2.metric("Ward Hierarchical Silhouette", f"{cl_art.hierarchical_silhouette:.4f}")
        m3.metric("K-Means vs Ward ARI", f"{cl_art.kmeans_vs_ward_ari:.4f}")
        m4.metric("Calinski-Harabasz Index", f"{cl_art.calinski_harabasz:.1f}")

        col_l, col_r = st.columns([1.05, 1.25])
        with col_l:
            cl_dist = (
                filtered.groupby("CareerCluster", as_index=False)
                .agg(
                    Employees=("EmployeeID", "count"),
                    AttritionRatePct=("Attrition", lambda s: round(float(s.mean() * 100.0), 1)),
                    AvgPromoGap=("PromotionGapNumeric", "mean"),
                )
            )
            cl_dist["SharePct"] = cl_dist["Employees"] / cl_dist["Employees"].sum() * 100.0
            fig_cl = px.bar(
                cl_dist.sort_values("Employees", ascending=True),
                x="Employees",
                y="CareerCluster",
                orientation="h",
                color="CareerCluster",
                color_discrete_map=CLUSTER_COLORS,
                text=cl_dist.sort_values("Employees", ascending=True).apply(
                    lambda r: f"{int(r['Employees'])} ({r['SharePct']:.1f}%) | Attr: {r['AttritionRatePct']:.1f}%",
                    axis=1,
                ),
                title="Career Cluster Distribution & Observed Attrition Rate",
            )
            fig_cl.update_traces(textposition="outside", cliponaxis=False)
            fig_cl.update_layout(showlegend=False, yaxis_title="", xaxis_title="Employee Headcount", height=410)
            st.plotly_chart(fig_cl, width="stretch")

        with col_r:
            var1, var2 = cl_art.pca_variance_ratio[0] * 100, cl_art.pca_variance_ratio[1] * 100
            fig_pca = px.scatter(
                filtered,
                x="PCA1",
                y="PCA2",
                color="CareerCluster",
                color_discrete_map=CLUSTER_COLORS,
                hover_data=[
                    "EmployeeID",
                    "Department",
                    "JobRole",
                    "YearsAtCompany",
                    "YearsSinceLastPromotion",
                    "PromotionGapNumeric",
                    "AttritionLabel",
                ],
                title=f"2D PCA Cluster Explorer (Explained Variance: {var1 + var2:.1f}%)",
                labels={
                    "PCA1": f"PC1 — Career Tenure & Seniority ({var1:.1f}%)",
                    "PCA2": f"PC2 — Stagnation vs Onboarding Velocity ({var2:.1f}%)",
                },
                opacity=0.78,
            )
            fig_pca.update_layout(height=410, legend_title_text="")
            st.plotly_chart(fig_pca, width="stretch")

        st.markdown("#### Cluster Centroid Profiles (Clean Modeling Cohort, n = 1,437)")
        prof_disp = cl_art.cluster_profiles.copy()
        num_cols_prof = [c for c in prof_disp.columns if c not in {"CareerCluster", "Employees"}]
        prof_disp[num_cols_prof] = prof_disp[num_cols_prof].round(2)
        st.dataframe(prof_disp, width="stretch", hide_index=True)

        with st.expander("View k = 2..7 K-Means & Ward Hierarchical Validation Diagnostics"):
            st.dataframe(cl_art.elbow_table, width="stretch", hide_index=True)

    # TAB 2: Promotion Gap Monitor
    with tab2:
        st.subheader("Structural Promotion Gap & Role-Level Stagnation Monitor")

        col_a, col_b = st.columns(2)
        with col_a:
            role_df = role_stagnation_breakdown(filtered)
            fig_role = px.bar(
                role_df.sort_values("AvgPromoGapScore", ascending=True),
                x="AvgPromoGapScore",
                y="JobRole",
                orientation="h",
                color="AvgRoleStagnation",
                color_continuous_scale="YlOrRd",
                text=role_df.sort_values("AvgPromoGapScore", ascending=True)["AvgPromoGapScore"].map(
                    lambda v: f"{v:.1f}"
                ),
                title="Mean Promotion Gap Score by Job Role (Color = Role Stagnation Index)",
                labels={"AvgPromoGapScore": "Mean Promotion Gap Score (0-100)", "JobRole": ""},
            )
            fig_role.update_traces(textposition="outside")
            fig_role.update_layout(height=430)
            st.plotly_chart(fig_role, width="stretch")

        with col_b:
            gap_df = gap_tier_breakdown(filtered)
            fig_gap = px.bar(
                gap_df,
                x="PromotionGapScore",
                y="Employees",
                color="PromotionGapScore",
                color_discrete_map=GAP_COLORS,
                text=gap_df.apply(
                    lambda r: f"{int(r['Employees'])} staff\n(Attr {r['AttritionRatePct']:.1f}%)",
                    axis=1,
                ),
                title="Workforce Distribution Across Promotion Gap Risk Tiers",
                labels={"PromotionGapScore": "Promotion Gap Risk Tier", "Employees": "Headcount"},
            )
            fig_gap.update_traces(textposition="outside")
            fig_gap.update_layout(showlegend=False, height=430)
            st.plotly_chart(fig_gap, width="stretch")

        st.markdown("#### Department & Career Stage Stagnation Summary")
        d1, d2 = st.columns(2)
        with d1:
            st.dataframe(department_breakdown(filtered), width="stretch", hide_index=True)
        with d2:
            st.dataframe(career_stage_breakdown(filtered), width="stretch", hide_index=True)

        st.markdown("#### High-Gap & Stagnant Employee Watchlist")
        high_gap_rows = filtered.sort_values(
            ["PromotionGapNumeric", "YearsSinceLastPromotion"], ascending=[False, False]
        )[
            [
                "EmployeeID",
                "Department",
                "JobRole",
                "JobLevel",
                "CareerCluster",
                "YearsAtCompany",
                "YearsInCurrentRole",
                "YearsSinceLastPromotion",
                "PromotionGapRatio",
                "RoleStagnationIndex",
                "PromotionGapNumeric",
                "PromotionGapScore",
                "AttritionLabel",
            ]
        ]
        st.dataframe(high_gap_rows.head(150), width="stretch", hide_index=True)
        st.download_button(
            "Download Filtered Promotion Gap Watchlist (CSV)",
            data=high_gap_rows.to_csv(index=False).encode("utf-8"),
            file_name="palo_alto_promotion_gap_watchlist.csv",
            mime="text/csv",
        )

    # TAB 3: Retention Opportunity Panel
    with tab3:
        st.subheader("Proactive Retention Opportunity Panel (Engaged, Low-Immediate-Risk, Yet Stagnant)")
        st.info(
            "Identifies active employees who are **not yet disengaged** (Job Satisfaction >= 3 & Engagement >= 2.5) "
            "and **not flagged as immediate attrition flight risks** (Attrition Risk Prob < 0.30, calibrated via "
            f"5-fold CV ROC-AUC = {scoring.attrition_cv_roc_auc:.3f}), yet exhibit clear promotion or role stagnation."
        )

        active_view = filtered[filtered["Attrition"] == 0].copy()
        opp_df = active_view[active_view["IsRetentionOpportunity"]].sort_values(
            "RetentionOpportunityIndex", ascending=False
        )

        q1, q2 = st.columns([1.3, 1.0])
        with q1:
            if not active_view.empty:
                active_view["Segment"] = active_view["IsRetentionOpportunity"].map(
                    {True: "Retention Opportunity (Silent Stagnation)", False: "Other Active Workforce"}
                )
                fig_quad = px.scatter(
                    active_view,
                    x="PromotionGapNumeric",
                    y="EngagementComposite",
                    color="Segment",
                    size="RetentionOpportunityIndex",
                    color_discrete_map={
                        "Retention Opportunity (Silent Stagnation)": "#0F4C81",
                        "Other Active Workforce": "#CBD5E1",
                    },
                    hover_data=[
                        "EmployeeID",
                        "Department",
                        "JobRole",
                        "YearsSinceLastPromotion",
                        "AttritionRiskProb",
                        "SuggestedAction",
                    ],
                    title="Silent Stagnation Quadrant: Engagement Composite vs. Promotion Gap Score",
                    labels={
                        "PromotionGapNumeric": "Promotion Gap Score (0-100)",
                        "EngagementComposite": "Composite Engagement Score (1-4)",
                    },
                )
                fig_quad.add_vline(x=35, line_dash="dash", line_color="#E9A03B")
                fig_quad.add_hline(y=2.5, line_dash="dash", line_color="#2A9D8F")
                fig_quad.update_layout(height=420, legend_title_text="")
                st.plotly_chart(fig_quad, width="stretch")

        with q2:
            if not opp_df.empty:
                act_counts = (
                    opp_df.groupby("SuggestedAction", as_index=False)
                    .agg(
                        Employees=("EmployeeID", "count"),
                        AvgROI=("RetentionOpportunityIndex", "mean"),
                    )
                    .sort_values("Employees", ascending=True)
                )
                fig_act = px.bar(
                    act_counts,
                    x="Employees",
                    y="SuggestedAction",
                    orientation="h",
                    color="AvgROI",
                    color_continuous_scale="Teal",
                    text="Employees",
                    title="Recommended Career Interventions (Opportunity Cohort)",
                    labels={"Employees": "Target Employees", "SuggestedAction": ""},
                )
                fig_act.update_traces(textposition="outside")
                fig_act.update_layout(height=420)
                st.plotly_chart(fig_act, width="stretch")
            else:
                st.info("No active Retention Opportunity candidates match the current filters.")

        st.markdown("#### Priority Career Intervention Queue")
        opp_cols = [
            "EmployeeID",
            "Department",
            "JobRole",
            "JobLevel",
            "CareerCluster",
            "YearsAtCompany",
            "YearsSinceLastPromotion",
            "YearsInCurrentRole",
            "TrainingTimesLastYear",
            "EngagementComposite",
            "AttritionRiskProb",
            "PromotionGapScore",
            "TrainingNeedIndicator",
            "RetentionOpportunityIndex",
            "SuggestedAction",
        ]
        st.dataframe(opp_df[opp_cols].head(150), width="stretch", hide_index=True)
        st.download_button(
            "Download Retention Opportunity Intervention Plan (CSV)",
            data=opp_df[opp_cols].to_csv(index=False).encode("utf-8"),
            file_name="palo_alto_retention_opportunities.csv",
            mime="text/csv",
        )

    # TAB 4: Managerial Insight Dashboard
    with tab4:
        st.subheader("Managerial Continuity Impact & Team-Level Stagnation Signals")

        mgr_df = manager_stability_breakdown(filtered)
        m_left, m_right = st.columns(2)
        with m_left:
            fig_mgr = px.bar(
                mgr_df,
                x="ManagerStabilityIndicator",
                y="AttritionRatePct",
                color="AvgPromoGapScore",
                color_continuous_scale="OrRd",
                text=mgr_df.apply(
                    lambda r: f"{r['AttritionRatePct']:.1f}%\n(n={int(r['Employees'])})",
                    axis=1,
                ),
                title="Attrition Rate by Manager Tenure Band (Color = Avg Promotion Gap)",
                labels={
                    "ManagerStabilityIndicator": "Years With Current Manager",
                    "AttritionRatePct": "Attrition Rate (%)",
                },
            )
            fig_mgr.update_traces(textposition="outside")
            fig_mgr.update_layout(height=420)
            st.plotly_chart(fig_mgr, width="stretch")

        with m_right:
            tenured = filtered[filtered["YearsAtCompany"] >= 2].copy()
            if not tenured.empty:
                tenured["ManagerContinuityStatus"] = tenured["RecentManagerReset"].map(
                    {1: "Recent Manager Reset (<1 yr mgr)", 0: "Continuous Manager (1+ yr mgr)"}
                )
                reset_df = (
                    tenured.groupby("ManagerContinuityStatus", as_index=False)
                    .agg(
                        Employees=("EmployeeID", "count"),
                        AttritionRatePct=("Attrition", lambda s: round(float(s.mean() * 100.0), 2)),
                        AvgPromoGapScore=("PromotionGapNumeric", "mean"),
                    )
                )
                fig_reset = px.bar(
                    reset_df,
                    x="ManagerContinuityStatus",
                    y="AttritionRatePct",
                    color="ManagerContinuityStatus",
                    color_discrete_map={
                        "Recent Manager Reset (<1 yr mgr)": "#C0392B",
                        "Continuous Manager (1+ yr mgr)": "#2A9D8F",
                    },
                    text=reset_df.apply(
                        lambda r: f"{r['AttritionRatePct']:.1f}% (n={int(r['Employees'])})",
                        axis=1,
                    ),
                    title="Manager Reset Effect Among Tenured Staff (>=2 Yrs at Company)",
                    labels={"ManagerContinuityStatus": "", "AttritionRatePct": "Attrition Rate (%)"},
                )
                fig_reset.update_traces(textposition="outside")
                fig_reset.update_layout(showlegend=False, height=420)
                st.plotly_chart(fig_reset, width="stretch")

        st.markdown("#### Team-Level Stagnation Heatmap: Job Role x Career Stage (Mean Promotion Gap Score)")
        heat_df = department_role_heatmap(filtered, metric="PromotionGapNumeric")
        if not heat_df.empty:
            fig_heat = go.Figure(
                data=go.Heatmap(
                    z=heat_df.values,
                    x=heat_df.columns.tolist(),
                    y=heat_df.index.tolist(),
                    colorscale="YlOrRd",
                    text=heat_df.values,
                    texttemplate="%{text:.1f}",
                    colorbar=dict(title="Gap Score"),
                )
            )
            fig_heat.update_layout(height=420, xaxis_title="Career Stage", yaxis_title="Job Role")
            st.plotly_chart(fig_heat, width="stretch")

    # TAB 5: Executive Summary & Reports
    with tab5:
        st.subheader("Statistical Evidence, Methodology & Deliverable Reports")
        corr_df = compute_career_correlations(filtered)
        st.markdown("#### Structural Career Correlation Matrix (Filtered Cohort)")
        st.dataframe(corr_df, width="stretch", hide_index=True)

        st.markdown("#### Downloadable Reports & Research Deliverables")
        r1, r2 = st.columns(2)
        research_pdf = REPORTS_DIR / "Palo_Alto_Career_Research_Paper.pdf"
        exec_pdf = REPORTS_DIR / "Palo_Alto_Executive_Summary.pdf"
        with r1:
            if research_pdf.exists():
                st.download_button(
                    "Download Full Research Paper (PDF)",
                    data=research_pdf.read_bytes(),
                    file_name=research_pdf.name,
                    mime="application/pdf",
                )
            else:
                st.info("Run `python scripts/generate_pdfs.py` to build the Research Paper PDF.")
        with r2:
            if exec_pdf.exists():
                st.download_button(
                    "Download Government Stakeholder Executive Summary (PDF)",
                    data=exec_pdf.read_bytes(),
                    file_name=exec_pdf.name,
                    mime="application/pdf",
                )
            else:
                st.info("Run `python scripts/generate_pdfs.py` to build the Executive Summary PDF.")


if __name__ == "__main__":
    main()
