"""Generate narrated HD MP4 presentation videos with edge-tts AI audio and project visuals."""

from __future__ import annotations

import asyncio
from pathlib import Path
import shutil
import subprocess
from typing import List, Optional, Tuple

import edge_tts
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
TMP_DIR = REPORTS_DIR / "tmp_video"

W, H = 1920, 1080
NAVY = (15, 76, 129)
TEAL = (42, 157, 143)
DARK = (15, 23, 42)
SLATE = (71, 85, 105)
BG = (248, 250, 252)
WHITE = (255, 255, 255)
BORDER = (203, 213, 225)

VOICE = "en-US-AndrewNeural"


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> List[str]:
    words = text.split()
    lines: List[str] = []
    cur = ""
    for word in words:
        test = f"{cur} {word}".strip()
        if draw.textlength(test, font=font) <= max_width:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def render_slide(
    out_path: Path,
    tag: str,
    title: str,
    bullets: List[str],
    chart_file: Optional[str] = None,
    kpi_badges: Optional[List[Tuple[str, str]]] = None,
) -> None:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, W, 130], fill=NAVY)
    draw.rectangle([0, 130, W, 138], fill=TEAL)

    f_tag = load_font(24, bold=True)
    f_title = load_font(42, bold=True)
    f_body = load_font(30, bold=False)
    f_kpi_lbl = load_font(21, bold=True)
    f_kpi_val = load_font(34, bold=True)
    f_foot = load_font(22, bold=False)

    draw.text((70, 22), tag.upper(), fill=(167, 243, 208), font=f_tag)
    draw.text((70, 58), title, fill=WHITE, font=f_title)

    has_chart = chart_file is not None and (FIG_DIR / chart_file).exists()
    text_max_w = 780 if has_chart else 1740

    y = 185
    if kpi_badges:
        card_w = (1780 - (len(kpi_badges) - 1) * 24) // len(kpi_badges)
        for idx, (lbl, val) in enumerate(kpi_badges):
            cx = 70 + idx * (card_w + 24)
            draw.rounded_rectangle([cx, y, cx + card_w, y + 135], radius=14, fill=WHITE, outline=BORDER, width=2)
            draw.rectangle([cx, y, cx + 10, y + 135], fill=TEAL)
            draw.text((cx + 26, y + 22), lbl, fill=SLATE, font=f_kpi_lbl)
            draw.text((cx + 26, y + 62), val, fill=NAVY, font=f_kpi_val)
        y += 175

    for b in bullets:
        draw.ellipse([72, y + 14, 86, y + 28], fill=TEAL)
        lines = wrap_text(draw, b, f_body, text_max_w)
        for line in lines:
            draw.text((108, y), line, fill=DARK, font=f_body)
            y += 42
        y += 22

    if has_chart and chart_file is not None:
        chart_img = Image.open(FIG_DIR / chart_file).convert("RGB")
        box_x, box_y, box_w, box_h = 910, 180, 940, 770
        draw.rounded_rectangle([box_x, box_y, box_x + box_w, box_y + box_h], radius=16, fill=WHITE, outline=BORDER, width=2)
        chart_img.thumbnail((box_w - 40, box_h - 40), Image.Resampling.LANCZOS)
        px = box_x + (box_w - chart_img.width) // 2
        py = box_y + (box_h - chart_img.height) // 2
        img.paste(chart_img, (px, py))

    draw.line([70, H - 65, W - 70, H - 65], fill=BORDER, width=2)
    draw.text(
        (70, H - 48),
        "Palo Alto Networks Career Progression & Promotion Gap Analysis  |  Proactive Workforce Retention Intelligence",
        fill=SLATE,
        font=f_foot,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


async def synth_audio(text: str, mp3_path: Path) -> None:
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    comm = edge_tts.Communicate(text=text, voice=VOICE, rate="+4%")
    await comm.save(str(mp3_path))


async def build_video(slides: List[dict], out_mp4: Path, prefix: str) -> None:
    slide_dir = TMP_DIR / prefix
    slide_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    audio_tasks = [
        synth_audio(s["narration"], slide_dir / f"slide_{i:02d}.mp3")
        for i, s in enumerate(slides)
    ]
    await asyncio.gather(*audio_tasks)

    segment_paths: List[Path] = []
    for i, s in enumerate(slides):
        png = slide_dir / f"slide_{i:02d}.png"
        mp3 = slide_dir / f"slide_{i:02d}.mp3"
        seg = slide_dir / f"seg_{i:02d}.mp4"
        render_slide(
            png,
            tag=s["tag"],
            title=s["title"],
            bullets=s["bullets"],
            chart_file=s.get("chart"),
            kpi_badges=s.get("kpis"),
        )
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-loop",
                "1",
                "-framerate",
                "2",
                "-i",
                str(png),
                "-i",
                str(mp3),
                "-c:v",
                "libx264",
                "-tune",
                "stillimage",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-ar",
                "44100",
                "-shortest",
                str(seg),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        segment_paths.append(seg)

    concat_list = slide_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.as_posix()}'" for p in segment_paths),
        encoding="utf-8",
    )
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(out_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def project_explanation_slides() -> List[dict]:
    return [
        {
            "tag": "Project Walkthrough",
            "title": "Career Progression & Retention Intelligence — Palo Alto Networks",
            "bullets": [
                "Analyzes 1,470 employee records (31 features) to uncover structural career bottlenecks rather than only flagging flight risk.",
                "Engineers Promotion Gap Ratio, Role Stagnation Index, Training Intensity Score, and Manager Stability Indicators.",
                "Filters 33 late-career outliers (>25 yrs company or >35 yrs total experience) leaving 1,437 core records.",
                "Delivers a 5-module Streamlit dashboard, research paper, government stakeholder briefing, and automated unit tests.",
            ],
            "kpis": [
                ("Stagnant Clusters", "25.5%"),
                ("Avg Gap Score", "34.6 / 100"),
                ("Retention Opps", "331 Staff"),
                ("High Train Need", "30.9%"),
                ("Mgr Risk Contrast", "2.99x"),
            ],
            "narration": (
                "Hello and welcome to the walkthrough of our Career Progression and Promotion Gap Analysis project for Palo Alto Networks. "
                "Traditional attrition models tell HR who might resign tomorrow, but they rarely explain what structural career roadblocks "
                "push committed employees toward leaving. Using 1,470 employee records across 31 attributes, we engineered career velocity "
                "ratios, built unsupervised trajectory clusters, and created a live Streamlit decision suite."
            ),
        },
        {
            "tag": "Unsupervised Clustering",
            "title": "Five Validated Career Path Archetypes (K-Means + Ward)",
            "bullets": [
                "K-Means clustering (k=5, Silhouette = 0.2566) validated against Ward Hierarchical clustering (ARI = 0.7884).",
                "Separates Fast-Track Advancers (40.7%) and Stable Long-Term Contributors (20.4%, just 7.5% attrition) from stagnation profiles.",
                "Exposes two stalled cohorts: Early-Tenure Promotion-Stalled (10.9%) and High-Risk Long-Tenure Stagnation (14.6%, 8.36 yrs no promotion).",
                "Early-Career Explorers (<1 yr tenure, 0.01 yr manager tenure) suffer the highest immediate churn at 34.7%.",
            ],
            "chart": "fig1_cluster_distribution.png",
            "narration": (
                "In the clustering phase, we standardized ten career-trajectory features and fitted K-Means with five clusters, "
                "achieving strong validation agreement with Ward Hierarchical clustering at an Adjusted Rand Index of 0.788. "
                "The clusters cleanly separate Stable Long-Term Contributors at just 7.5 percent attrition from Early-Career Explorers "
                "at 34.7 percent, and isolate 366 employees across two distinct promotion-stagnation profiles."
            ),
        },
        {
            "tag": "Silent Stagnation",
            "title": "331 High-ROI Retention Opportunities Hidden From Surveys",
            "bullets": [
                "Promotion Gap Ratio has near-zero correlation with Job Satisfaction (r = 0.013, p = 0.615) — surveys miss silent stagnation.",
                "Calibrated Logistic Regression baseline (5-fold CV ROC-AUC = 0.854) separates immediate flight risk from healthy yet stalled talent.",
                "Isolates 331 active employees (27.5% of active core staff) who are engaged (>=3 satisfaction) yet in Medium/High promotion stagnation.",
                "Maps each employee to concrete actions: Promotion & Level Review, Role Rotation, Upskilling, or Stretch Assignments.",
            ],
            "chart": "fig4_retention_opportunity_quadrant.png",
            "narration": (
                "Our most actionable discovery is silent stagnation. Promotion gap ratio shows almost zero correlation with job satisfaction, "
                "meaning standard engagement surveys completely overlook stalled high performers. By combining our calibrated attrition model "
                "with Promotion Gap Scores, we isolated 331 active employees who remain satisfied and low immediate flight risk, yet urgently "
                "need promotion reviews, cross-functional role rotations, or targeted upskilling."
            ),
        },
        {
            "tag": "Manager Continuity",
            "title": "Manager Stability Cuts Attrition Nearly Three-Fold (2.99x)",
            "bullets": [
                "Employees under 1 year with their current manager experience 32.57% attrition vs. 10.91% at 6+ years of continuity.",
                "Even among tenured staff (2+ years at Palo Alto Networks), a recent manager reset nearly doubles attrition (23.73% vs. 12.38%).",
                "Paradoxically, 6+ year manager-anchored staff carry the highest mean Promotion Gap Score (46.3) — retention masks stagnation.",
                "Interactive Streamlit filters let HR explore Departments, Job Roles, Career Stages, Clusters, and Gap thresholds live.",
            ],
            "chart": "fig5_manager_stability_impact.png",
            "narration": (
                "Finally, our managerial insight analysis shows that manager stability is a powerful retention anchor: employees with less than "
                "one year under their current manager leave at 32.57 percent, nearly three times higher than the 10.91 percent seen at six or "
                "more years. Even tenured staff face double the churn after a manager change. Our Streamlit app lets leaders explore every "
                "department, role, cluster, and threshold interactively and export intervention lists. Thank you!"
            ),
        },
    ]


def internship_experience_slides() -> List[dict]:
    return [
        {
            "tag": "Internship Reflection",
            "title": "Internship Experience, Learnings & Feedback",
            "bullets": [
                "Designed and delivered an end-to-end workforce career intelligence capstone for Palo Alto Networks.",
                "Moved beyond standard supervised churn classification into unsupervised segmentation, risk scoring, and executive reporting.",
                "Packaged analytics into modular Python src/ packages, verified unit tests, interactive Streamlit UI, PDFs, and narrated videos.",
            ],
            "narration": (
                "Hi everyone. In this reflection, I want to share my experience, technical learnings, and feedback from completing "
                "the Career Progression and Promotion Gap Analysis project for Palo Alto Networks during my Unified Mentor internship."
            ),
        },
        {
            "tag": "Technical Takeaways",
            "title": "Key Data Science & Engineering Lessons",
            "bullets": [
                "Lesson 1 — Guard edge cases early: 44 new hires had YearsAtCompany = 0, requiring safe denominator clipping before ratio engineering.",
                "Lesson 2 — Validate unsupervised structure: cross-checking K-Means with Ward Hierarchical clustering (ARI = 0.788) built real confidence.",
                "Lesson 3 — Combine predictive and descriptive lenses: pairing a 0.854 ROC-AUC baseline with engagement uncovered 331 silent opportunities.",
            ],
            "chart": "fig2_clustering_validation.png",
            "narration": (
                "Three technical lessons stood out during this build. First, catching forty-four zero-tenure new hires early prevented ratio "
                "engineering bugs. Second, validating K-Means against Ward hierarchical clustering gave objective proof that our five career "
                "clusters were stable rather than random. Third, pairing our calibrated attrition risk baseline with engagement scores turned "
                "raw clustering into 331 prioritized retention actions."
            ),
        },
        {
            "tag": "Stakeholder Impact",
            "title": "Translating Workforce Analytics for Decision-Makers",
            "bullets": [
                "Writing both a full research paper and a government stakeholder executive summary sharpened executive storytelling.",
                "Constructive dataset feedback: adding longitudinal promotion dates and performance trajectories across years would enable survival modeling.",
                "Overall, this project strengthened my skills in scikit-learn, statistical validation, Streamlit product design, and data communication.",
            ],
            "chart": "fig6_role_stage_heatmap.png",
            "narration": (
                "Translating technical findings—such as the 2.99x manager stability effect and role-by-stage stagnation hotspots—into both "
                "a research paper and a government stakeholder summary sharpened how I connect data science to policy and HR action. "
                "For future iterations, adding time-stamped promotion histories would unlock survival analysis. Overall, this has been a highly "
                "rewarding hands-on capstone. Thank you!"
            ),
        },
    ]


def main() -> None:
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    asyncio.run(
        build_video(
            project_explanation_slides(),
            REPORTS_DIR / "Project_Explanation_Video.mp4",
            "project_explainer",
        )
    )
    asyncio.run(
        build_video(
            internship_experience_slides(),
            REPORTS_DIR / "Internship_Experience_Video.mp4",
            "internship_exp",
        )
    )
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    print("Generated both narrated MP4 videos in reports/")


if __name__ == "__main__":
    main()
