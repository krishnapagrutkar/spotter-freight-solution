#!/usr/bin/env python3
"""Generate REPORT.pdf (approach + validation + December chart).

Reads backtest_results.json if present (run backtest.py first) and
scorer_results/candidate_december.png (run score.py first).
"""
import json
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, Image, PageBreak)

ROOT = Path(__file__).parent
bt = {}
if (ROOT / "backtest_results.json").is_file():
    bt = json.loads((ROOT / "backtest_results.json").read_text())

styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=16, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12.5, spaceBefore=12, spaceAfter=4)
BODY = ParagraphStyle("BODY", parent=styles["BodyText"], fontSize=10, leading=14, spaceAfter=6)
SMALL = ParagraphStyle("SMALL", parent=BODY, fontSize=8.5, leading=11)
TITLE = ParagraphStyle("TITLE", parent=styles["Title"], fontSize=20, leading=24, spaceAfter=4)
SUB = ParagraphStyle("SUB", parent=BODY, alignment=1, textColor=colors.HexColor("#455A60"))


GLYPH_FIX = {"λ": "lambda", "τ": "tau", "⇒": "=>", "≥": ">=", "≈": "~",
             "−": "-", "→": "->", "“": '"', "”": '"', "‘": "'", "’": "'"}


def clean(s):
    for k, v in GLYPH_FIX.items():
        s = s.replace(k, v)
    return s


def mktable(data, widths, header=True, fontsize=8.5):
    data = [[clean(str(c)).replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
             for c in row] for row in data]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("FONTSIZE", (0, 0), (-1, -1), fontsize),
        ("LEADING", (0, 0), (-1, -1), fontsize + 2.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B9CBD0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#064A56")),
                  ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                  ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(style))
    return t


def P(text, style=BODY):
    return Paragraph(clean(text), style)


def bt_row(month_key, label):
    if month_key not in bt:
        return [label, "-", "-", "-", "-"]
    r = bt[month_key]
    return [label,
            f"{r['final_ens_qca_lane']:.2f}%",
            f"{r['trend_L_only']:.2f}%",
            f"{r['naive_pooled_quote']:.2f}%",
            f"{r['quote_last_regime_persists']:.2f}%"]


story = []
story.append(P("Freight Rate Prediction", TITLE))
story.append(P("Machine Learning Engineer Assessment — Approach &amp; Validation Report", SUB))
story.append(P("Candidate: Krishna &nbsp;|&nbsp; Data: train-test.csv (Jan–Oct 2025, 48,000 loads), "
               "validation.csv (Nov–Dec 2025, 12,000 loads)", SUB))
story.append(Spacer(1, 10))

story.append(P("1 &nbsp; Executive summary", H1))
story.append(P(
    "The final model predicts log rate-per-mile from distance, weight, equipment, a daily "
    "<b>market_index</b>, symmetric city effects and a daily time level L(<i>t</i>), with small "
    "shrunk lane effects. Two structural traps dominate this dataset and drive every design choice: "
    "(1) <b>quote_signal is a near-perfect proxy of the target whose sign flips by calendar month</b> "
    "in training and is pure noise in the Nov–Dec validation window — it is excluded entirely; "
    "(2) the residual price level follows a <b>trend plus within-quarter sawtooth</b> that resets "
    "overnight (−4.3%) at quarter starts, which a naive trend/seasonality model misses in December. "
    "All validation uses rolling-origin next-month splits (never random splits). Final-spec backtests: "
    "<b>Aug 1.94% MAPE, Sep 1.79%, Oct 1.57%</b> — versus 12–20% for models that trust quote_signal."))
story.append(P(
    "Headline data-quality fixes: 675 gross target outliers excluded (rpm &lt; 1 or &gt; 4, separated "
    "from the main distribution by empty gaps); sign-flipped (negative) weights folded to absolute "
    "value; missing weights median-imputed and missing market_index filled from the same date; "
    "8 cities that occur only in validation (12.1% of rows) get spatially imputed city effects."))

story.append(P("2 &nbsp; Data-quality issues found and handled", H1))
story.append(mktable([
    ["Issue", "Evidence", "Handling"],
    ["Gross target outliers",
     "675 loads (1.4%): 329 with rate/mile &lt; 1.0, 340 with &gt; 4.0; bins 1.0–1.5 and 3.5–4.0 are "
     "nearly empty (8 and 2 loads) — a clear contamination gap around the clean 1.5–3.5 bulk.",
     "Excluded from all fitting (rpm outside [1.2, 3.8]). quote_signal in these rows follows the "
     "clean rate, confirming posted_rate corruption, not real prices."],
    ["Negative weights",
     "292 train / 145 validation weights are negative (−47,500…−5,000); |weight| distribution and "
     "rate relation match positive weights.",
     "weight → |weight| (a sign-flip recording error)."],
    ["Missing values",
     "weight: 300 train / 165 val. market_index: 374 train / 249 val.",
     "weight → train median. market_index → mean of other loads on the same date (it is an "
     "essentially daily series: within-day sd 0.025 vs day-to-day sd 0.17), then median."],
    ["Unseen cities",
     "Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego occur only in "
     "validation; 1,447 rows (12.1%) involve one (never both endpoints).",
     "City effects imputed from coordinates (kNN + quadratic + latitude ensemble; "
     "leave-one-city-out validated, §5)."],
    ["quote_signal regime flips",
     "Within-month corr(quote, rpm) ≈ ±0.99 with sign flipping by month; Aug ≈ 0; "
     "Nov–Dec validation ≈ 0.00 (see §3).",
     "quote_signal excluded as a feature everywhere."],
    ["Coordinates / distance",
     "City coordinates are deterministic per city. distance ≈ 1.18 × haversine with lane-specific "
     "factors; within-lane distance deviations do not predict residuals.",
     "Stated distance used directly (log + quadratic); coordinates used only for unseen-city effects."],
], widths=[3.0*cm, 6.8*cm, 6.8*cm]))

story.append(P("3 &nbsp; The quote_signal trap", H1))
story.append(P(
    "Regressing rate-per-mile on quote_signal within each training month gives R² ≈ 0.98–0.99 — "
    "quote_signal is effectively the target in disguise — but the relationship is "
    "<b>quote ≈ rpm</b> in +, months, <b>quote ≈ 4.13 − rpm</b> in − months, and independent noise "
    "in Aug (weekly bins confirm flips occur at calendar-month boundaries):"))
story.append(mktable([
    ["Month", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"],
    ["corr(quote, rpm)", "+.996", "+.990", "+.997", "−.993", "−.989", "+.997", "−.994", "−.020", "+.997", "−.994"],
    ["rpm ≈ quote ?", "quote", "quote", "quote", "4.13−q", "4.13−q", "quote", "4.13−q", "noise", "quote", "4.13−q"],
], widths=[3.4*cm] + [1.32*cm]*10))
story.append(Spacer(1, 4))
story.append(P(
    "A pooled model learns an averaged, near-zero quote effect (mediocre); a model that memorises "
    "month-specific effects (e.g. trees with date features, or random-split validation) looks "
    "spectacular in-sample and extrapolates the <i>last</i> regime. Both fail in Nov–Dec because the "
    "validation quote is noise: correlating quote_signal with a quote-free structural prediction "
    "gives <b>+0.001 in Nov and −0.014 in Dec</b> (n ≈ 6,000/month; the same diagnostic gives ±0.98 "
    "in every signed training month). The only safe treatment is to drop quote_signal and rely on "
    "the structural drivers, which carry the same information legitimately. Backtests (§4) quantify "
    "the damage: assuming the last regime persists costs 12–20% MAPE.", BODY))

story.append(P("4 &nbsp; Validation design: rolling-origin next-month splits", H1))
story.append(P(
    "Train covers Jan–Oct and validation is Nov–Dec, so the task is pure temporal extrapolation. "
    "Random splits would leak (i) future market/time levels and (ii) quote regimes, and are "
    "<b>not</b> used anywhere. Every hyperparameter/spec choice was made with rolling-origin "
    "backtests: train on months &lt; M, predict month M. Two backtests are exact analogues of the "
    "real task — <b>Aug is month 2 of Q3 given July observed (like Nov given Oct)</b> and "
    "<b>Sep is month 3 of Q3 given Jul–Aug observed (like Dec given Oct)</b>; Oct (month 1 of Q4, "
    "no anchor data) is shown for completeness. Metrics are MAPE on posted_rate for clean loads."))
story.append(mktable([
    ["Backtest (train → predict)", "Final model", "Trend-only L", "Naive pooled-quote", "Quote: last regime persists"],
    bt_row("2025-08", "Aug (Nov analogue)"),
    bt_row("2025-09", "Sep (Dec analogue)"),
    bt_row("2025-10", "Oct (month-1, for reference)"),
], widths=[5.2*cm, 2.8*cm, 2.8*cm, 3.2*cm, 3.6*cm]))
story.append(Spacer(1, 4))
story.append(P(
    "The sawtooth time level (§5) is decisive for month-3 forecasts (Sep: 1.79% vs 2.93% trend-only) "
    "and competitive elsewhere; the ensemble below averages the quadratic/cubic sawtooth with a "
    "quarter-anchored nonparametric shape for robustness. Reproduce with <font face='Courier'>py backtest.py</font>.", BODY))

story.append(P("5 &nbsp; Model specification", H1))
story.append(P(
    "<b>Cross-section (ridge OLS on log rpm, λ=1):</b> const + log(distance) + log(distance)² "
    "(short-haul premium: median rpm falls 2.80 below 200 mi to 1.87 above 2,600 mi) + weight "
    "(decile bins + linear term; median-imputed, |weight|) + equipment (Flatbed +8.4%, Reefer "
    "+12.9% vs Dry Van) + market_index (linear; +0.13 log-points per unit — weekday patterns act "
    "only through this daily index) + <b>symmetric city effects</b> (one effect per city applied to "
    "pickup and delivery alike; pickup-only and delivery-only fits correlate 0.99, effects range "
    "−3.6% Syracuse to +3.1% Oklahoma City, sd 1.8%). In-sample log-rpm residual sd ≈ 2.0%."))
story.append(P(
    "<b>Unseen cities:</b> city effects are smooth in space (latitude alone: R² 0.66; quadratic "
    "spatial: 0.84). Leave-one-city-out over the 64 training cities (mean |log error| on held-out "
    "loads): zero effect 2.26% → latitude 1.92% → quadratic 1.82% → kNN-5 1.74%. Final: average of "
    "kNN-5, quadratic and latitude predictions (Laredo, at lat 25.5° outside the training range, "
    "gets +2.6%). Only endpoint involvement matters — no validation load has two unseen endpoints.", BODY))
story.append(P(
    "<b>Daily time level L(t):</b> after the cross-section + market_index, daily mean residuals (SE "
    "≈0.2%/day) show (a) an upward trend ≈ +7%/year and (b) a within-quarter rise that "
    "<b>resets overnight by −4.28% at Apr 1, Jul 1 and Oct 1</b> (Mar 31 +2.15% → Apr 1 −2.11%; "
    "Jun 30 +4.58% → Jul 1 +0.27%; Sep 30 +5.41% → Oct 1 +1.14%). The rise is slow for ~60 days then "
    "steep in the quarter's final month. L(t) is therefore modelled as trend + shared within-quarter "
    "shape, ensembling a quadratic sawtooth, a cubic sawtooth and a nonparametric shape anchored on "
    "the current quarter's observed month (Oct for Q4). Fourier-by-day-of-year and trend+Fourier "
    "specs were rejected: they cannot represent the overnight resets and blew up in rolling-origin "
    "tests (next-month MAPE up to 8–11%). For validation loads the observed daily market_index is "
    "used directly; for the December chart each December date's market_index is the mean over "
    "~200 validation loads that day (SE ≈ 0.002).", BODY))
story.append(P(
    "<b>Lane effects:</b> lane-mean residuals (n ≥ 20) have sd 1.15% vs 0.49% expected from noise "
    "alone ⇒ true lane-effect sd τ ≈ 1.0%. We add empirical-Bayes shrunk lane means "
    "(shrinkage τ²/(τ²+σ²/n)) for lanes seen in training; this improved every backtest month by "
    "0.1–0.2 MAPE points. <b>quote_signal is not a feature anywhere in the final model.</b>", BODY))

story.append(P("6 &nbsp; December 2025 fixed-lane chart", H1))
story.append(P(
    "Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb: only the date varies. The predicted "
    "pattern combines the daily market_index cycle visible in validation data (weekly rhythm, "
    "Thu/Fri peaks) with the Q4 within-quarter rise (December is month 3 of Q4, the steep-rise "
    "month in every observed quarter), taking the lane from $835 (Dec 1) to $893 (Dec 31). "
    "Chart produced by the provided <font face='Courier'>score.py</font> from "
    "<font face='Courier'>december_chart_inputs.csv</font>:", BODY))
chart = ROOT / "scorer_results" / "candidate_december.png"
if chart.is_file():
    story.append(Image(str(chart), width=16.5*cm, height=7.34*cm))
else:
    story.append(P("[chart missing — run score.py first]", BODY))
story.append(Spacer(1, 4))
if (ROOT / "december_chart_inputs.csv").is_file():
    dec = pd.read_csv(ROOT / "december_chart_inputs.csv")
    story.append(P(
        f"December predicted rates: ${dec['predicted_rate'].min():.0f}–${dec['predicted_rate'].max():.0f} "
        f"(mean ${dec['predicted_rate'].mean():.0f}); implied rpm $2.32–$2.48. For reference, the same "
        f"lane in training (n=32) priced at rpm ≈ 2.11–2.45 for Dry Van across Jan–Oct, before the "
        f"late-year level rise.", BODY))

story.append(P("7 &nbsp; Limitations and risks", H1))
story.append(P(
    "• <b>Quarter-shape heterogeneity:</b> within-quarter rise timing varies by quarter (Q3's rise was "
    "delayed to September). The ensemble mitigates but cannot remove this; residual level risk for "
    "Nov–Dec is roughly ±1%.<br/>"
    "• <b>Irreducible noise:</b> clean-load residual sd ≈ 2% (generation noise); backtest MAPEs of "
    "1.6–1.9% are close to that floor.<br/>"
    "• <b>Hidden-label outliers:</b> if validation labels contain the same ~1.4% corruption, no model "
    "can predict those rows; predicting the clean conditional mean is optimal under any sane metric.<br/>"
    "• <b>December market_index</b> is taken from validation loads on the same dates — legitimate "
    "observed inputs for those dates, with SE ≈ 0.002.", BODY))

story.append(P("Appendix — reproducibility", H1))
story.append(P(
    "<font face='Courier'>py -m pip install -r requirements.txt</font><br/>"
    "<font face='Courier'>py train_predict.py</font> &nbsp;# → validation_predictions.csv, december_chart_inputs.csv<br/>"
    "<font face='Courier'>py score.py --predictions validation_predictions.csv "
    "--december-predictions december_chart_inputs.csv</font> &nbsp;# validates + chart<br/>"
    "<font face='Courier'>py backtest.py</font> &nbsp;# rolling-origin results (backtest_results.json)<br/>"
    "<font face='Courier'>py make_report.py</font> &nbsp;# this report<br/><br/>"
    "Pipeline uses only numpy/pandas (ridge OLS implemented directly). Data files expected in "
    "<font face='Courier'>data/</font>: train-test.csv, validation.csv, december-chart-inputs.csv, "
    "validation-predictions-template.csv.", SMALL))

doc = SimpleDocTemplate(str(ROOT / "REPORT.pdf"), pagesize=A4,
                        leftMargin=1.8*cm, rightMargin=1.8*cm,
                        topMargin=1.6*cm, bottomMargin=1.6*cm,
                        title="Freight Rate Prediction — Approach & Validation Report",
                        author="Krishna")
doc.build(story)
print(f"wrote {ROOT / 'REPORT.pdf'}")
