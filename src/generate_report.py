"""Generate the Spotter ML Assessment PDF report with validation details and December chart."""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


PRIMARY = colors.HexColor("#064A56")
ACCENT = colors.HexColor("#455A60")
LIGHT_BG = colors.HexColor("#F2F6F7")
BORDER = colors.HexColor("#C5D3D6")


def _table(data: list[list[str]], col_widths: list[float]) -> Table:
    tbl = Table(data, colWidths=col_widths, hAlign="LEFT")
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    results_dir = root / "scorer_results"
    metrics_path = results_dir / "validation_metrics.json"
    dec_chart = results_dir / "candidate_december.png"
    val_chart = results_dir / "temporal_validation.png"
    eda_chart = results_dir / "eda_diagnostics.png"

    with open(metrics_path, encoding="utf-8") as f:
        metrics = json.load(f)

    dq = metrics["data_quality"]
    two_m = metrics["two_month_holdout"]
    sp = metrics["spatio_temporal_holdout"]

    out_pdf = root / "Spotter_ML_Assessment_Report.pdf"
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom", parent=styles["Heading1"], fontSize=18, textColor=PRIMARY, spaceAfter=6
    )
    subtitle_style = ParagraphStyle(
        "SubCustom", parent=styles["Normal"], fontSize=10, textColor=ACCENT, spaceAfter=12
    )
    h2_style = ParagraphStyle(
        "H2Custom",
        parent=styles["Heading2"],
        fontSize=12.5,
        textColor=PRIMARY,
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "BodyCustom", parent=styles["Normal"], fontSize=9.5, leading=13.5, spaceAfter=6
    )
    bullet_style = ParagraphStyle(
        "BulletCustom",
        parent=body_style,
        leftIndent=14,
        firstLineIndent=-8,
        spaceAfter=4,
    )

    story = []

    # Header
    story.append(Paragraph("Spotter Machine Learning Engineer Assessment", title_style))
    story.append(
        Paragraph(
            "Freight Rate Prediction: Data Quality Diagnostics, Temporal/Spatial Validation Strategy, and December 2025 Forecast",
            subtitle_style,
        )
    )

    # 1. Data Exploration & Data-Quality Issues
    story.append(Paragraph("1. Key Exploratory Findings & Data-Quality Fixes", h2_style))
    story.append(
        Paragraph(
            f"Development data (<b>train_test.csv</b>, {dq['train_total_rows']:,} loads) spans "
            "<b>2025-01-01 to 2025-10-31</b>, while <b>validation.csv</b> (12,000 loads) spans "
            "<b>2025-11-01 to 2025-12-31</b>. Systematic EDA uncovered five critical data-quality and structural properties:",
            body_style,
        )
    )
    findings = [
        "<b>• quote_signal Regime Instability (Leakage/Noise Trap):</b> In train months 1, 2, 3, 6, and 9, "
        "quote_signal is nearly identical to rate-per-mile (r = +0.96 to +0.98). In months 4, 5, 7, and 10, "
        "it is sign-inverted (r = -0.96). In August and throughout November–December validation, quote_signal "
        "collapses to uncorrelated noise (r ≈ 0.00 against distance, weight, and equipment) and is absent from "
        "december_chart_inputs.csv. It was therefore excluded completely.",
        f"<b>• Corrupted Target Outliers ({dq['train_outlier_rows_removed']:,} rows, {100*dq['train_outlier_rows_removed']/dq['train_total_rows']:.2f}%):</b> "
        "Normal load rate-per-mile (RPM) lies cleanly in [1.55, 3.60] $/mi, while ~1.4% of rows exhibit 0.2x–0.45x "
        "or 2.5x–6x pricing errors. We detect and exclude these via a two-pass L1-loss residual filter (|log(rpm/pred)| > 0.35).",
        f"<b>• Sign-Flipped & Missing Weights:</b> {dq['train_negative_weights_repaired']} training rows and "
        f"{dq['val_negative_weights_repaired']} validation rows contain negative weights whose |weight| distribution "
        "matches positive weights identically ([5,000, 47,500] lb). We repair sign-flips with abs(weight) and impute "
        f"missing weights ({dq['train_missing_weights']} train, {dq['val_missing_weights']} val) with the training median.",
        f"<b>• Missing market_index & Daily Regime Extraction:</b> Missing market_index values "
        f"({dq['train_missing_market_index']} train, {dq['val_missing_market_index']} val) are imputed using the "
        "same-date peer mean across loads. Separating daily mean market_index (between-day r ≈ 0.70 with rate residual) "
        "from load-level deviation (within-day r ≈ 0.15) improves stability and cleanly supplies December daily index values.",
        f"<b>• Unseen Validation Cities & Coordinate Gradient:</b> Validation introduces {len(dq['unseen_cities_in_val'])} "
        f"new cities ({', '.join(dq['unseen_cities_in_val'])}). City pricing effects follow a strong lat/lon gradient "
        "(r ≈ -0.84 with latitude), so continuous coordinate and geodesic features generalize without city-name lookup.",
    ]
    for item in findings:
        story.append(Paragraph(item, bullet_style))

    if eda_chart.is_file():
        story.append(Spacer(1, 4))
        story.append(Image(str(eda_chart), width=6.9 * inch, height=2.5 * inch))

    # 2. Validation & Train/Test Split Approach
    story.append(Paragraph("2. Train/Test Split & Validation Approach", h2_style))
    story.append(
        Paragraph(
            "Because validation.csv is strictly forward-in-time (Nov–Dec 2025) and includes 8 unseen cities, "
            "random K-fold CV leaks temporal drift and overstates performance on quote_signal and known cities. "
            "We instead designed a three-part validation framework on cleaned development data:",
            body_style,
        )
    )
    split_bullets = [
        "<b>1. Expanding-Window Temporal CV (Jul, Aug, Sep, Oct 2025):</b> For each target month m, train only on "
        "months &lt; m. This directly tests future extrapolation—including August (where quote_signal is noise) and "
        "September (quarter-end ramp).",
        "<b>2. Two-Month Forward Holdout (Jan–Aug → Sep–Oct):</b> Matches the exact 61-day forecast horizon of Nov–Dec.",
        "<b>3. Spatio-Temporal Holdout (8 Held-Out Cities in Sep–Oct):</b> Removes 8 cities completely from Jan–Aug "
        "training to measure out-of-time generalization on unseen geographies.",
    ]
    for item in split_bullets:
        story.append(Paragraph(item, bullet_style))

    story.append(Spacer(1, 4))
    tbl_rows = [[
        "Validation Split",
        "Tree-Only\nMAE ($)",
        "Tree-Only\nBias ($)",
        "Hybrid\nMAE ($)",
        "Hybrid\nRMSE ($)",
        "Hybrid\nMAPE",
        "Hybrid\nBias ($)",
    ]]
    for row in metrics["expanding_temporal_cv"]:
        b = row["baseline_tree"]
        h = row["hybrid"]
        tbl_rows.append([
            row["fold"],
            f"${b['mae']:.2f}",
            f"${b['bias']:+.2f}",
            f"${h['mae']:.2f}",
            f"${h['rmse']:.2f}",
            f"{h['mape']:.2f}%",
            f"${h['bias']:+.2f}",
        ])
    h2m = two_m["hybrid"]
    b2m = two_m["baseline_tree"]
    tbl_rows.append([
        "2-Mo Holdout (Sep–Oct)",
        f"${b2m['mae']:.2f}",
        f"${b2m['bias']:+.2f}",
        f"${h2m['mae']:.2f}",
        f"${h2m['rmse']:.2f}",
        f"{h2m['mape']:.2f}%",
        f"${h2m['bias']:+.2f}",
    ])
    story.append(_table(tbl_rows, [1.75 * inch, 0.88 * inch, 0.88 * inch, 0.88 * inch, 0.88 * inch, 0.85 * inch, 0.88 * inch]))
    story.append(Spacer(1, 5))
    story.append(
        Paragraph(
            f"<b>Spatio-Temporal Unseen-City Holdout (Sep–Oct):</b> Seen cities (n={sp['seen_n']:,}): "
            f"MAE=${sp['seen_metrics']['mae']:.2f}, MAPE={sp['seen_metrics']['mape']:.2f}%; "
            f"Unseen cities (n={sp['unseen_n']:,}): MAE=${sp['unseen_metrics']['mae']:.2f}, "
            f"MAPE={sp['unseen_metrics']['mape']:.2f}% (R<super>2</super>={h2m['r2']:.5f} on 2-month holdout).",
            body_style,
        )
    )

    # 3. Modeling Architecture & Temporal Validation Chart
    story.append(Paragraph("3. Hybrid Modeling Rationale", h2_style))
    story.append(
        Paragraph(
            "Analysis of temporal residuals revealed three distinct time dynamics: (a) a weekly &amp; seasonal market cycle "
            "captured by <b>market_index</b>, (b) a secular upward drift across 2025 (~+$0.0004/mi/day), and (c) a consistent "
            "<b>quarter-end ramp</b> in months 3, 6, and 9 (and thus December, Q4-end). Pure decision-tree models cannot "
            "extrapolate linear day-of-year trends beyond Oct 31, causing -$90 to -$103 systematic underprediction bias. "
            "We therefore model rate-per-mile (rpm = posted_rate / distance, which stabilizes heteroskedastic noise) with a "
            "two-stage hybrid architecture:",
            body_style,
        )
    )
    arch_bullets = [
        "<b>• Stage 1 (Spline-Ridge Parametric Backbone):</b> Cubic B-splines (linear extrapolation) on log_dist, "
        "abs_weight, pickup/delivery lat/lon, daily market_index, and quarter-end ramp, combined with linear secular "
        "day-of-year trend, annual Fourier terms (sin/cos), equipment interactions, and day-of-week encoding.",
        "<b>• Stage 2 (Multi-Seed Residual HistGradientBoostingRegressor):</b> A 3-seed ensemble of regularized "
        "gradient-boosted trees predicting Stage-1 residuals using spatial, load, market, and intra-month features "
        "(excluding raw day-of-year so trees never plateau on future dates). Final rate = predicted_rpm × distance.",
    ]
    for item in arch_bullets:
        story.append(Paragraph(item, bullet_style))

    if val_chart.is_file():
        story.append(Spacer(1, 3))
        story.append(Image(str(val_chart), width=6.9 * inch, height=2.25 * inch))

    # 4. Fixed December Prediction Chart
    sec4 = [
        Paragraph("4. December 2025 Fixed-Lane Prediction Chart (score.py)", h2_style),
        Paragraph(
            "Generated by <b>score.py</b> on data/december_chart_inputs.csv (Lexington to Fort Wayne, 360 miles, "
            "Dry Van, 32,000 lb). The forecast captures both the mid-week market cycle (peaking Thursdays, dipping Sundays) "
            "and the Q4 year-end upward ramp through December 31.",
            body_style,
        ),
    ]
    if dec_chart.is_file():
        sec4.append(Spacer(1, 2))
        sec4.append(Image(str(dec_chart), width=6.9 * inch, height=2.55 * inch))
    story.append(KeepTogether(sec4))

    doc.build(story)
    print(f"Generated PDF report: {out_pdf}")


if __name__ == "__main__":
    main()
