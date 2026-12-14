# Career Progression & Promotion Gap Analysis for Retention Optimization — Palo Alto Networks

Proactive career-trajectory intelligence framework, interactive **Streamlit** dashboard, empirical **Research Paper**, **Government & Workforce Stakeholder Executive Summary**, and narrated walkthrough videos built for **Palo Alto Networks**.

## Project Structure

```text
Career-Progression-and-Promotion-Gap-Analysis-for-Retention-Optimization-at-Palo-Alto-Networks/
├── app.py                                 # Live 5-module interactive Streamlit dashboard
├── requirements.txt                       # Python dependencies for local & Streamlit Cloud
├── .streamlit/config.toml                 # Executive Navy/Slate dashboard theme
├── data/
│   └── palo_alto_hr_attrition.csv         # Workforce dataset (1,470 employees, 31 fields)
├── src/
│   ├── data_loader.py                     # Ingestion, validation, outlier flagging & feature engineering
│   ├── clustering.py                      # K-Means (k=5) + Ward Hierarchical validation & PCA projection
│   ├── scoring.py                         # Attrition baseline (CV ROC-AUC), Promotion Gap Score & Opportunity tagging
│   ├── kpis.py                            # Five core career progression & retention KPIs
│   └── analytics.py                       # Pipeline runner, correlations, department/role/manager breakdowns
├── scripts/
│   ├── generate_charts.py                 # 6 publication-grade 300-DPI figures (reports/figures/)
│   ├── generate_pdfs.py                   # Research Paper PDF & Executive Summary PDF
│   └── generate_videos.py                 # Narrated HD MP4 videos via edge-tts & ffmpeg
├── reports/
│   ├── Palo_Alto_Career_Research_Paper.pdf
│   ├── Palo_Alto_Executive_Summary.pdf
│   ├── Project_Explanation_Video.mp4
│   ├── Internship_Experience_Video.mp4
│   └── figures/                           # High-resolution PNG charts
└── tests/
    └── test_analytics.py                  # Automated unit tests for pipeline & KPIs
```

## Five Core KPIs & Key Findings

| KPI | Observed Benchmark | Strategic Insight |
|---|---:|---|
| **Career Cluster** | **25.5% Stagnant** | K-Means (`k=5`, Sil=`0.2566`) validated by Ward (`ARI=0.7884`) isolates 2 stalled archetypes |
| **Promotion Gap Score** | **34.6 / 100** | `23.9%` sit in High-Risk Gap (`>=60`), led by Managers (`43.8`) and Sales Executives (`37.7`) |
| **Retention Opportunity Index** | **51.7 / 100** | **331 active employees** (`27.5%`) are engaged (`>=3` sat) & low flight risk yet stagnant |
| **Training Need Indicator** | **30.9% High Need** | Training intensity drops 12x from onboarding (`3.11`) to long-tenure stagnation (`0.26`) |
| **Manager Stability Impact** | **2.99x Contrast** | `<1 yr` manager tenure suffers `32.57%` attrition vs `10.91%` at `6+ yrs` |

## Quickstart

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/generate_charts.py
python scripts/generate_pdfs.py
streamlit run app.py
```
