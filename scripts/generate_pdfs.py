"""Generate the Research Paper PDF and Government Stakeholder Executive Summary PDF."""

from __future__ import annotations

from pathlib import Path
import sys

from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analytics import (
    compute_career_correlations,
    department_breakdown,
    gap_tier_breakdown,
    manager_stability_breakdown,
    role_stagnation_breakdown,
    run_analysis_pipeline,
)
from src.kpis import compute_career_kpis

REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

NAVY = (15, 76, 129)
TEAL = (42, 157, 143)
SLATE = (71, 85, 105)
DARK = (15, 23, 42)
LIGHT_BG = (241, 245, 249)
BORDER = (203, 213, 225)


class ReportPDF(FPDF):
    """Clean report layout with running header and page footer."""

    def __init__(self, doc_title: str, subtitle_tag: str) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self.doc_title = doc_title
        self.subtitle_tag = subtitle_tag
        self.set_auto_page_break(auto=True, margin=18)
        self.set_margins(18, 18, 18)

    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "I", 8.5)
        self.set_text_color(*SLATE)
        self.cell(0, 6, f"{self.doc_title}  |  {self.subtitle_tag}", align="L")
        self.ln(2)
        self.set_draw_color(*BORDER)
        self.line(18, 15, 192, 15)
        self.ln(5)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_draw_color(*BORDER)
        self.line(18, self.get_y() - 1, 192, self.get_y() - 1)
        self.set_font("Helvetica", "", 8.5)
        self.set_text_color(*SLATE)
        self.cell(0, 6, f"Page {self.page_no()} of {{nb}}", align="R")

    def add_cover_banner(self, title: str, subtitle: str, meta_lines: list[str]) -> None:
        self.add_page()
        self.set_fill_color(*NAVY)
        self.rect(18, 18, 174, 48, style="F")
        self.set_xy(24, 24)
        self.set_font("Helvetica", "B", 16.5)
        self.set_text_color(255, 255, 255)
        self.multi_cell(162, 7.2, title)
        self.set_x(24)
        self.set_font("Helvetica", "", 10.2)
        self.set_text_color(226, 232, 240)
        self.multi_cell(162, 5.4, subtitle)

        self.set_y(71)
        self.set_fill_color(*LIGHT_BG)
        self.set_draw_color(*BORDER)
        box_h = 8 + len(meta_lines) * 5.2
        self.rect(18, 71, 174, box_h, style="DF")
        self.set_xy(23, 74.5)
        self.set_font("Helvetica", "", 9.1)
        self.set_text_color(*DARK)
        for line in meta_lines:
            self.set_x(23)
            self.cell(164, 5.0, line, ln=1)
        self.ln(6)

    def section_heading(self, text: str) -> None:
        if self.get_y() > 250:
            self.add_page()
        self.ln(3)
        self.set_font("Helvetica", "B", 12.2)
        self.set_text_color(*NAVY)
        self.cell(0, 7, text, ln=1)
        self.set_draw_color(*TEAL)
        self.set_line_width(0.5)
        self.line(18, self.get_y(), 74, self.get_y())
        self.set_line_width(0.2)
        self.ln(3.5)

    def body_para(self, text: str) -> None:
        self.set_font("Helvetica", "", 9.9)
        self.set_text_color(*DARK)
        self.multi_cell(0, 5.1, text)
        self.ln(2.2)

    def bullet(self, lead: str, text: str) -> None:
        self.set_font("Helvetica", "B", 9.7)
        self.set_text_color(*NAVY)
        self.set_x(21)
        self.write(5.0, f"- {lead}: ")
        self.set_font("Helvetica", "", 9.7)
        self.set_text_color(*DARK)
        self.multi_cell(0, 5.0, text)
        self.ln(1.2)

    def callout(self, title: str, text: str) -> None:
        if self.get_y() > 245:
            self.add_page()
        y_start = self.get_y()
        self.set_fill_color(*LIGHT_BG)
        self.set_draw_color(*NAVY)
        self.set_xy(22, y_start + 3)
        self.set_font("Helvetica", "B", 9.8)
        self.set_text_color(*NAVY)
        self.cell(166, 5.2, title, ln=1)
        self.set_x(22)
        self.set_font("Helvetica", "", 9.4)
        self.set_text_color(*DARK)
        self.multi_cell(166, 4.9, text)
        y_end = self.get_y() + 2.5
        self.rect(18, y_start, 174, y_end - y_start, style="D")
        self.set_fill_color(*NAVY)
        self.rect(18, y_start, 2.2, y_end - y_start, style="F")
        self.set_y(y_end + 3.5)

    def add_table(self, headers: list[str], rows: list[list[str]], col_widths: list[float]) -> None:
        if self.get_y() > 235:
            self.add_page()
        self.set_font("Helvetica", "B", 8.5)
        self.set_fill_color(*NAVY)
        self.set_text_color(255, 255, 255)
        for h, w in zip(headers, col_widths):
            self.cell(w, 6.6, h, border=1, fill=True, align="C")
        self.ln()

        self.set_font("Helvetica", "", 8.3)
        self.set_text_color(*DARK)
        for idx, row in enumerate(rows):
            if self.get_y() > 268:
                self.add_page()
            fill = idx % 2 == 1
            self.set_fill_color(248, 250, 252)
            for c_idx, (val, w) in enumerate(zip(row, col_widths)):
                align = "L" if c_idx == 0 else "C"
                self.cell(w, 6.0, val, border=1, fill=fill, align=align)
            self.ln()
        self.ln(3.5)

    def add_figure(self, filename: str, caption: str, width_mm: float = 170) -> None:
        img_path = FIG_DIR / filename
        if not img_path.exists():
            return
        if self.get_y() > 175:
            self.add_page()
        x_pos = (210 - width_mm) / 2
        self.image(str(img_path), x=x_pos, w=width_mm)
        self.ln(1.5)
        self.set_font("Helvetica", "I", 8.4)
        self.set_text_color(*SLATE)
        self.multi_cell(0, 4.3, caption, align="C")
        self.ln(3.5)


def build_research_paper() -> Path:
    res = run_analysis_pipeline()
    df_clean = res.scored_clean
    kpis = compute_career_kpis(df_clean)
    cl_art = res.clustering
    scoring = res.scoring
    role_df = role_stagnation_breakdown(df_clean)
    mgr_df = manager_stability_breakdown(df_clean)
    dept_df = department_breakdown(df_clean)
    corr_df = compute_career_correlations(df_clean)

    pdf = ReportPDF(
        "Career Progression & Promotion Gap Analysis - Palo Alto Networks",
        "Empirical Workforce Intelligence Research Paper",
    )
    pdf.alias_nb_pages()

    pdf.add_cover_banner(
        "Career Progression and Promotion Gap Analysis for Retention Optimization at Palo Alto Networks",
        "Uncovering Structural Career Stagnation, Trajectory Clusters, and Managerial Continuity Signals",
        [
            "Client Organization: Palo Alto Networks (paloaltonetworks.com)  |  Program: Unified Mentor Data Science",
            f"Dataset Scope: {len(res.bundle.raw):,} Employees (31 Fields)  |  Clean Modeling Cohort: {len(df_clean):,}  |  Late-Career Outliers Removed: {len(res.bundle.outliers)}",
            f"Modeling Validation: K-Means (k=5, Sil={cl_art.kmeans_silhouette:.4f}) vs. Ward Hierarchical (ARI={cl_art.kmeans_vs_ward_ari:.4f}) | Attrition CV ROC-AUC={scoring.attrition_cv_roc_auc:.3f}",
        ],
    )

    pdf.section_heading("Abstract")
    pdf.body_para(
        f"Conventional attrition prediction models identify who is about to resign, yet they rarely uncover the structural career "
        f"bottlenecks pushing otherwise committed talent toward departure. Analyzing {len(res.bundle.raw):,} Palo Alto Networks employee "
        f"records across 31 workforce attributes (overall historical attrition {res.bundle.raw['Attrition'].mean()*100:.2f}%), this study "
        f"shifts focus from reactive churn scoring to proactive career-trajectory intelligence. After engineering four tenure-normalized "
        f"progression ratios and filtering {len(res.bundle.outliers)} late-career edge cases (>25 company years or >35 total working years), "
        f"K-Means clustering (k=5, Silhouette = {cl_art.kmeans_silhouette:.4f}) validated against Ward Hierarchical clustering "
        f"(Adjusted Rand Index = {cl_art.kmeans_vs_ward_ari:.4f}) isolates five distinct career archetypes. Crucially, Promotion Gap Ratio "
        f"exhibits near-zero linear correlation with Job Satisfaction (r = 0.013, p = 0.615), proving that satisfaction surveys miss "
        f"silent promotion stagnation. Combining cluster stagnation weights with individual progression gaps flags {kpis.retention_opportunity_count} "
        f"active employees ({kpis.retention_opportunity_pct_active:.1f}% of active staff) who remain engaged (Job Satisfaction >= 3, "
        f"Engagement >= 2.5) and low immediate flight risk (Attrition Risk < 0.30), yet warrant immediate career interventions. Meanwhile, "
        f"managerial continuity emerges as a decisive stabilizer: staff with <1 year under their current manager face {kpis.new_manager_attrition_pct:.2f}% "
        f"attrition compared to {kpis.anchored_manager_attrition_pct:.2f}% for employees anchored 6+ years ({kpis.manager_stability_multiplier:.2f}x contrast)."
    )

    pdf.section_heading("1. Background and Problem Statement")
    pdf.body_para(
        "High-growth cybersecurity enterprises such as Palo Alto Networks rely heavily on specialized R&D engineers, technical "
        "directors, and enterprise sales executives whose institutional knowledge takes years to build. Yet employees often depart "
        "not from sudden compensation disputes or acute workplace dissatisfaction, but from structural career friction: extended "
        "gaps between promotions, prolonged stagnation in the same role, under-investment in formal training, and disruptive "
        "managerial transitions."
    )
    pdf.body_para(
        "Traditional HR attrition models flag imminent departures after disengagement has already set in. Without a quantitative "
        "lens on career trajectory velocity, HR business partners and department leaders lack early visibility into (1) structural "
        "career progression patterns, (2) pockets of promotion stagnation by role and tenure, and (3) high-value retention "
        "opportunities before employees begin interviewing externally."
    )

    pdf.section_heading("2. Data Preprocessing and Feature Engineering")
    pdf.body_para(
        f"The source HR dataset contains {len(res.bundle.raw):,} records across 31 fields with zero missing values and zero duplicate "
        f"rows. Forty-four new hires carry YearsAtCompany = 0 (all with zero years in role, since promotion, and with manager). "
        f"To avoid zero-division artifacts while preserving early-tenure dynamics, denominators use max(YearsAtCompany, 1)."
    )
    pdf.bullet(
        "Engineered Career Metrics",
        "Promotion Gap Ratio = YearsSinceLastPromotion / max(YearsAtCompany, 1); Role Stagnation Index = YearsInCurrentRole / "
        "max(YearsAtCompany, 1); Training Intensity Score = TrainingTimesLastYear / max(YearsAtCompany, 1); Manager Stability "
        "Indicator (4 bands from <1 yr to 6+ yrs plus a Recent Manager Reset flag for >=2 yr tenured staff with <1 yr under manager).",
    )
    pdf.bullet(
        "Normalization, Encoding & Outlier Removal",
        f"All 10 numerical career features were Z-score standardized (StandardScaler). Categorical fields (Department, JobRole, "
        f"BusinessTravel, OverTime, MaritalStatus) were one-hot encoded for our 5-fold cross-validated Logistic Regression baseline "
        f"(ROC-AUC = {scoring.attrition_cv_roc_auc:.4f}). To prevent late-career outliers from distorting centroids, {len(res.bundle.outliers)} "
        f"records exceeding 25 years at the company or 35 total working years (mean age 52.8, mean JobLevel 4.27) were excluded from "
        f"unsupervised fitting, leaving n = {len(df_clean):,} core records.",
    )

    pdf.section_heading("3. Five Core Workforce Retention KPIs")
    kpi_rows = [
        ["Career Cluster", f"{kpis.stagnation_cluster_share_pct:.1f}% Stagnant", f"Mode: {kpis.dominant_cluster}; 2 of 5 clusters stagnant"],
        ["Promotion Gap Score", f"{kpis.avg_promotion_gap_score:.1f} / 100", f"{kpis.high_gap_share_pct:.1f}% of cohort in High-Risk Gap tier (>=60)"],
        ["Retention Opportunity Index", f"{kpis.avg_retention_opportunity_index:.1f} / 100", f"{kpis.retention_opportunity_count} active engaged stagnant staff ({kpis.retention_opportunity_pct_active:.1f}%)"],
        ["Training Need Indicator", f"{kpis.high_training_need_pct:.1f}% High Need", f"Mean {kpis.avg_training_times:.2f} trainings/yr; low intensity in long-tenure clusters"],
        ["Manager Stability Impact", f"{kpis.manager_stability_multiplier:.2f}x Contrast", f"<1 yr mgr: {kpis.new_manager_attrition_pct:.2f}% vs 6+ yr mgr: {kpis.anchored_manager_attrition_pct:.2f}% attrition"],
    ]
    pdf.add_table(
        ["KPI", "Observed Value", "Operational & Retention Meaning"],
        kpi_rows,
        [44, 34, 96],
    )

    pdf.section_heading("4. Unsupervised Career Path Clustering & Validation")
    pdf.body_para(
        f"Applying K-Means across k = 2..7 on the 10 standardized career features reveals strong structural convergence at k = 5: "
        f"K-Means achieves a Silhouette Score of {cl_art.kmeans_silhouette:.4f} (Calinski-Harabasz = {cl_art.calinski_harabasz:.1f}), "
        f"and independent Ward Hierarchical Clustering yields Silhouette = {cl_art.hierarchical_silhouette:.4f} with an Adjusted Rand "
        f"Index (ARI) of {cl_art.kmeans_vs_ward_ari:.4f} -- confirming that the five career archetypes are algorithmically robust."
    )
    pdf.add_figure(
        "fig1_cluster_distribution.png",
        "Figure 1: Left - Five career trajectory clusters and observed attrition rates. Right - 2D PCA projection (56.8% variance explained).",
    )
    pdf.add_figure(
        "fig2_clustering_validation.png",
        "Figure 2: Left - K-Means vs. Ward Hierarchical validation across k = 2..7 (ARI = 0.788 at k = 5). Right - Tenure, promotion gap, and manager continuity profiles.",
    )

    cl_rows = []
    for _, r in cl_art.cluster_profiles.iterrows():
        cl_rows.append(
            [
                str(r["CareerCluster"]),
                f"{int(r['Employees'])} ({r['SharePct']:.1f}%)",
                f"{r['AvgYearsAtCompany']:.1f}",
                f"{r['AvgYearsSincePromo']:.1f}",
                f"{r['AvgYearsWithMgr']:.1f}",
                f"{r['AvgPromoGapRatio']:.2f}",
                f"{r['AttritionRatePct']:.1f}%",
            ]
        )
    pdf.add_table(
        ["Career Cluster", "Headcount", "Tenure", "Promo Gap", "Mgr Ten.", "Gap Ratio", "Attrition"],
        cl_rows,
        [56, 24, 16, 20, 18, 20, 20],
    )

    pdf.section_heading("5. Promotion Gap Monitor & Silent Stagnation")
    pdf.body_para(
        "Scoring each employee by blending cluster stagnation risk with Promotion Gap Ratio, Years Since Last Promotion, Role "
        "Stagnation Index, and Training Deficit yields a 0-100 Promotion Gap Score (Low <35, Medium 35-59.9, High >=60). Across "
        "departments, Sales records the highest attrition (20.63% overall; 39.76% among Sales Representatives) and elevated gap "
        "scores (Sales Executive mean 37.7). Managers (43.8, 41.0% High-Gap) and Research Directors (36.9) carry the longest "
        "promotion intervals due to pyramid compression, yet remain largely retained until external poaching strikes."
    )
    pdf.add_figure(
        "fig3_promotion_gap_by_role.png",
        "Figure 3: Left - Mean Promotion Gap Score across 9 roles. Right - Workforce volume and attrition across Low, Medium, and High gap tiers.",
    )
    pdf.add_figure(
        "fig6_role_stage_heatmap.png",
        "Figure 4: Team-level stagnation heatmap across Job Role and Career Stage, pinpointing mid-to-late-career bottlenecks.",
        width_mm=152,
    )

    dept_rows = [
        [
            str(r["Department"]),
            str(int(r["Employees"])),
            f"{r['AttritionRatePct']:.2f}%",
            f"{r['AvgTenureYrs']:.2f}",
            f"{r['AvgPromoGapScore']:.1f}",
            f"{r['HighGapPct']:.1f}%",
            str(int(r["RetentionOpportunities"])),
        ]
        for _, r in dept_df.iterrows()
    ]
    pdf.add_table(
        ["Department", "Staff", "Attrition", "Avg Tenure", "Gap Score", "High Gap %", "Opp. Count"],
        dept_rows,
        [46, 18, 22, 22, 22, 22, 22],
    )

    pdf.section_heading("6. Retention Opportunity Identification & Managerial Continuity")
    pdf.body_para(
        f"Correlation testing proves why reactive attrition models miss stagnation: YearsAtCompany strongly expands both "
        f"YearsInCurrentRole (r = 0.806, p < 0.0001) and YearsSinceLastPromotion (r = 0.621, p < 0.0001), yet PromotionGapRatio "
        f"has virtually zero relationship with JobSatisfaction (r = 0.013, p = 0.615). By isolating active staff who are satisfied "
        f"(JobSatisfaction >= 3, Engagement >= 2.5) and low flight risk (AttritionRiskProb < 0.30) yet experience Medium/High "
        f"stagnation, we uncover {kpis.retention_opportunity_count} high-ROI retention intervention candidates."
    )
    pdf.add_figure(
        "fig4_retention_opportunity_quadrant.png",
        "Figure 5: Silent Stagnation Quadrant isolating 331 engaged yet promotion-stalled active employees and their recommended interventions.",
    )
    pdf.add_figure(
        "fig5_manager_stability_impact.png",
        "Figure 6: Left - Attrition drops from 32.57% (<1 yr with manager) to 10.91% (6+ yrs). Right - Tenured staff facing a manager reset suffer nearly double the attrition (23.73% vs 12.38%).",
    )

    mgr_rows = [
        [
            str(r["ManagerStabilityIndicator"]),
            str(int(r["Employees"])),
            f"{r['AttritionRatePct']:.2f}%",
            f"{r['AvgTenureYrs']:.2f}",
            f"{r['AvgYearsSincePromo']:.2f}",
            f"{r['AvgPromoGapScore']:.1f}",
            str(int(r["RetentionOpportunities"])),
        ]
        for _, r in mgr_df.iterrows()
    ]
    pdf.add_table(
        ["Manager Tenure Band", "Staff", "Attrition", "Co. Tenure", "Promo Gap", "Gap Score", "Opp. Count"],
        mgr_rows,
        [42, 18, 22, 22, 22, 24, 24],
    )

    pdf.section_heading("7. Strategic Recommendations")
    pdf.bullet(
        "1. Trigger Mandatory Career Reviews at 3+ Years Without Promotion",
        "Target the 210 High-Risk Long-Tenure Stagnation and 156 Early-Tenure Promotion-Stalled employees with structured level "
        "reviews, dual-track IC progression (Staff/Principal bands), and stretch assignments before engagement erodes.",
    )
    pdf.bullet(
        "2. Stabilize First-Year Manager Relationships & Protect Against Reset Shock",
        "Because <1 yr manager tenure carries 32.57% attrition (and tenured staff experiencing a manager reset leave at 23.73% "
        "vs. 12.38%), pair every new hire and manager-transitioned employee with a skip-level career mentor and 30/60/90-day career check-ins.",
    )
    pdf.bullet(
        "3. Reinvest in Mid/Late-Career Training & Cross-Functional Rotations",
        "Training Intensity drops sharply from 3.11 in early onboarding to 0.26 in long-tenure stagnation. Deploy technical "
        "upskilling and lateral rotations across R&D and Sales Executive benches to unlock growth without requiring headcount expansion.",
    )

    pdf.section_heading("References")
    pdf.body_para(
        "1. Palo Alto Networks HR Attrition & Career Progression Dataset (1,470 employee records, 31 workforce attributes).\n"
        "2. Palo Alto Networks Corporate Profile (paloaltonetworks.com) & Unified Mentor Data Science Technical Documentation.\n"
        "3. Scikit-learn Unsupervised Clustering & Calibration Methodology: K-Means, Ward Hierarchical Clustering, Adjusted Rand Index."
    )

    out_path = REPORTS_DIR / "Palo_Alto_Career_Research_Paper.pdf"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pdf.output(str(out_path))
    return out_path


def build_executive_summary() -> Path:
    res = run_analysis_pipeline()
    df_clean = res.scored_clean
    kpis = compute_career_kpis(df_clean)
    cl_art = res.clustering

    pdf = ReportPDF(
        "Executive Summary - Palo Alto Networks Workforce & Public Sector Talent Governance",
        "Government & Enterprise Stakeholder Briefing",
    )
    pdf.alias_nb_pages()

    pdf.add_cover_banner(
        "Executive Summary: Career Intelligence for Proactive Retention",
        "Translating Palo Alto Networks Promotion Gap & Career Trajectory Analytics for Government & Cyber Workforce Leaders",
        [
            "Prepared For: Government Workforce Policy Stakeholders, Cyber Talent Boards & HR Leadership",
            "Reference Organization: Palo Alto Networks (paloaltonetworks.com)  |  Cohort Analyzed: 1,470 Employees",
            "Core Objective: Prevent mid-career cyber talent loss by resolving promotion gaps and manager instability early",
        ],
    )

    pdf.section_heading("1. Strategic Relevance for Government & Critical-Infrastructure Talent Stakeholders")
    pdf.body_para(
        "Cybersecurity leaders across both private enterprises like Palo Alto Networks and public-sector cyber defense agencies face "
        "severe retention pressure for cleared engineers, researchers, and technical specialists. Conventional turnover models tell "
        "leaders who is already disengaged, when replacement costs and knowledge loss are nearly unavoidable. This framework "
        "introduces Career Trajectory Intelligence: diagnosing structural promotion gaps, role stagnation, training deficits, "
        "and managerial turnover before high-performing specialists disengage."
    )
    pdf.callout(
        "Key Insight for Workforce Policy & HR Decision-Makers",
        f"Promotion stagnation is invisible to standard satisfaction surveys (correlation r = 0.013, p = 0.615). Across 1,204 active "
        f"core employees, {kpis.retention_opportunity_count} specialists ({kpis.retention_opportunity_pct_active:.1f}%) report strong "
        f"job satisfaction (>=3/4) and low immediate flight risk, yet sit in Medium or High career stagnation. Acting early "
        f"protects scarce cyber talent without waiting for resignation notices.",
    )

    pdf.section_heading("2. Five Governance KPIs at a Glance")
    kpi_rows = [
        ["Career Cluster", f"{kpis.stagnation_cluster_share_pct:.1f}% Stagnant", "25.5% of core staff sit in Early-Tenure Stalled or Long-Tenure Stagnation"],
        ["Promotion Gap Score", f"{kpis.avg_promotion_gap_score:.1f} / 100", "23.9% exceed High-Risk threshold (>=60), led by Managers (43.8) & Sales Execs (37.7)"],
        ["Retention Opportunity Index", f"{kpis.avg_retention_opportunity_index:.1f} / 100", "331 engaged active employees prioritized for promotion review, rotation, or upskilling"],
        ["Training Need Indicator", f"{kpis.high_training_need_pct:.1f}% High Need", "Training intensity falls 12x from onboarding (3.11) to long-tenure stagnation (0.26)"],
        ["Manager Stability Impact", f"{kpis.manager_stability_multiplier:.2f}x Risk", "<1 yr manager tenure sees 32.57% attrition vs 10.91% at 6+ yrs"],
    ]
    pdf.add_table(
        ["KPI", "Benchmark", "Executive & Policy Implication"],
        kpi_rows,
        [45, 32, 97],
    )

    pdf.section_heading("3. Three High-Impact Workforce Findings")
    pdf.bullet(
        "1. Five Validated Career Archetypes Separate Growth From Stagnation",
        f"K-Means clustering (validated by Ward Hierarchical clustering at ARI = {cl_art.kmeans_vs_ward_ari:.3f}) separates Fast-Track "
        f"Advancers (40.7%, 14.0% attrition) and Stable Long-Term Contributors (20.4%, 7.5% attrition) from Early-Career Explorers "
        f"(13.4%, 34.7% attrition), Early-Tenure Promotion-Stalled (10.9%, 18.6% attrition), and High-Risk Long-Tenure Stagnation "
        f"(14.6%, averaging 8.36 years without promotion).",
    )
    pdf.bullet(
        "2. Managerial Continuity Cuts Attrition Nearly Three-Fold",
        "Employees with less than one year under their current manager experience 32.57% attrition, compared to 10.91% for those "
        "with 6+ years of continuity. Even among tenured staff (>=2 years at company), experiencing a recent manager reset "
        "nearly doubles attrition from 12.38% to 23.73%.",
    )
    pdf.bullet(
        "3. Targeted Interventions Outperform Blanket Retention Bonuses",
        "Of the 331 active Retention Opportunity employees, targeted actions split cleanly into Promotion & Level Reviews, "
        "Cross-Functional Role Rotations, Career Pathing Stretch Assignments, and Targeted Upskilling -- maximizing retention ROI.",
    )

    pdf.add_figure(
        "fig5_manager_stability_impact.png",
        "Figure 1: Manager tenure stability reduces attrition from 32.57% (<1 yr) to 10.91% (6+ yrs), while manager resets double tenured churn.",
        width_mm=152,
    )

    pdf.section_heading("4. Recommended 90-Day Governance & Implementation Roadmap")
    roadmap_rows = [
        ["Days 1 - 30", "Deploy Career Intelligence", "Operationalize the live Streamlit KPI monitor across R&D, Sales, and HR; baseline Promotion Gap Scores."],
        ["Days 31 - 60", "Resolve Silent Stagnation", "Execute promotion & dual-track IC reviews for the 331 Retention Opportunity staff; launch lateral role rotations."],
        ["Days 61 - 90", "Protect Manager Continuity", "Mandate 30/60/90-day onboarding & manager-transition check-ins; allocate upskilling budgets to long-tenure teams."],
    ]
    pdf.add_table(
        ["Phase", "Workstream", "Governance Deliverable & Target Outcome"],
        roadmap_rows,
        [26, 48, 100],
    )

    out_path = REPORTS_DIR / "Palo_Alto_Executive_Summary.pdf"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pdf.output(str(out_path))
    return out_path


def main() -> None:
    p1 = build_research_paper()
    p2 = build_executive_summary()
    print(f"Generated PDFs:\n- {p1}\n- {p2}")


if __name__ == "__main__":
    main()
