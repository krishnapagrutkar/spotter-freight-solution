# Freight Rate Prediction — Spotter ML Assessment

**Candidate:** Krishna · **Task:** predict `posted_rate` for 12,000 Nov–Dec 2025 loads + a fixed-lane December chart.

## Headline findings (why the model looks the way it does)

1. **`quote_signal` is a trap.** Within each training month it correlates with rate-per-mile at
   |r| ≈ 0.99, but the sign flips by calendar month (`quote ≈ rpm` in Jan–Mar/Jun/Sep,
   `quote ≈ 4.13 − rpm` in Apr–May/Jul/Oct, pure noise in Aug). In the Nov–Dec validation window it
   is pure noise (corr with a quote-free structural prediction: **+0.001 Nov, −0.014 Dec**).
   It is therefore **excluded as a feature**. Models that trust it score 2.5–4.6% MAPE pooled and
   **12–20%** if they extrapolate the last regime (see `backtest.py`).
2. **Residual price level = trend + within-quarter sawtooth.** After distance/equipment/weight/
   city/market effects, the daily residual level rises through each quarter and **resets −4.3%
   overnight at Apr 1 / Jul 1 / Oct 1**. Modelled as trend + shared within-quarter shape
   (ensemble: quadratic sawtooth, cubic sawtooth, quarter-anchored nonparametric shape).
3. **Data-quality fixes:** 675 gross target outliers removed (rpm < 1 or > 4, separated by empty
   gaps); negative weights → `|weight|`; missing weight → median; missing `market_index` → same-date
   mean; 8 validation-only cities (12.1% of rows) → spatially imputed city effects.
4. **Validation = rolling-origin next-month splits only** (train < month M → predict M).
   Aug (analog of Nov) MAPE **1.94%**, Sep (analog of Dec) **1.79%**, Oct **1.57%**.

Full details: **REPORT.pdf** (approach, validation, December chart).

## Repository structure

```
train_predict.py          # final pipeline -> validation_predictions.csv + december_chart_inputs.csv
backtest.py               # rolling-origin backtests -> backtest_results.json
make_report.py            # regenerates REPORT.pdf (needs score.py chart first)
score.py                  # provided Spotter scorer (unchanged)
requirements.txt
data/                     # assessment inputs (train-test.csv, validation.csv,
                          #   december-chart-inputs.csv, validation-predictions-template.csv)
validation_predictions.csv
december_chart_inputs.csv # completed December chart inputs
scorer_results/candidate_december.png
REPORT.pdf
backtest_results.json
```

## Run instructions

```bash
py -m pip install -r requirements.txt
py train_predict.py
py score.py --predictions validation_predictions.csv --december-predictions december_chart_inputs.csv
py backtest.py        # optional: reproduces the validation table in REPORT.pdf
py make_report.py     # optional: regenerates REPORT.pdf from backtest_results.json + chart
```

`train_predict.py` accepts `--train/--validation/--december/--template/--outdir` (defaults under `data/`).
It uses only numpy/pandas (ridge OLS implemented directly — no scikit-learn dependency).

## Submission checklist

- [x] GitHub repo: this folder (`git init`, add, commit, push to your GitHub)
- [x] `validation_predictions.csv` (12,000 rows, `load_id,predicted_rate`) — scorer-validated
- [x] Completed `december_chart_inputs.csv` + `scorer_results/candidate_december.png`
- [x] `REPORT.pdf` (validation approach, data-split rationale, December chart)
- [ ] 2–3 min Loom (camera on) — script below

---

## Loom script (2–3 minutes, camera on)

> **[0:00–0:25 · findings]** "Hi, I'm Krishna. The big discovery in this data is that
> `quote_signal` looks like a gift — within any training month it correlates 0.99 with the rate —
> but its sign flips every month: positive Jan-to-March, negative April–May, positive June,
> negative July, pure noise in August, and so on. Worse, in the November–December validation
> window it's pure noise: correlating it against a quote-free structural prediction gives
> +0.001 and −0.014. So any model that trusts it — pooled, or extrapolating October's regime —
> fails. My backtests put that at 12 to 20 percent MAPE. I dropped it entirely."

> **[0:25–0:50 · data quality]** "Other issues: about 1.4% of training targets are gross outliers —
> rate-per-mile under 1 or over 4, with empty gaps separating them from the clean bulk — I excluded
> those. Some weights are negative; that's a sign-flip error, so I took absolute values. Missing
> weights get the median; missing `market_index` gets that date's mean, since it's essentially a
> daily series. And eight cities appear only in validation — about 12% of rows — so I impute their
> city effects spatially."

> **[0:50–1:20 · validation design]** "Because validation is November–December and training is
> January–October, random splits would leak both the time level and the quote regimes. I only used
> rolling-origin splits: train before month M, predict M. August is exactly November's situation —
> month two of a quarter with month one observed — and September is December's. Final model:
> 1.9% MAPE in August, 1.8% in September, versus 2.9% for a trend-only time model in September."

> **[1:20–1:50 · model]** "The model is ridge regression on log rate-per-mile: log-distance terms
> for the short-haul premium, weight bins, equipment, `market_index` — which is the real daily
> signal, weekday effects act only through it — plus symmetric city effects, and a daily time
> level. That time level has a neat structure: it rises within each quarter and resets minus 4.3%
> overnight at quarter starts. I ensembled quadratic and cubic sawtooths with a quarter-anchored
> nonparametric shape. Unseen cities use a kNN/quadratic/latitude ensemble, validated
> leave-one-city-out. Lane effects are added with shrinkage."

> **[1:50–2:20 · code + December]** "In `train_predict.py`: cleaning and feature prep, the
> cross-section fit, the daily-level ensemble, lane shrinkage, then validation and December
> predictions. For December I take each date's `market_index` from that day's validation loads —
> about 200 loads a day — so the chart shows the real weekly rhythm plus the within-quarter rise:
> $835 on December 1st up to $893 on the 31st. `backtest.py` reproduces every number I quoted.
> Thanks for watching!"

*Delivery tips: share screen with REPORT.pdf §3–4 table and the December chart; keep a calm pace —
the script is ~430 words (≈2.5–3 min read naturally). Re-record if over 3:00.*
