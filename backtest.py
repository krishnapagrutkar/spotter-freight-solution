#!/usr/bin/env python3
"""Rolling-origin backtests for the Spotter freight-rate pipeline.

Design: train on months < M, predict month M (M = Aug, Sep, Oct 2025).
Aug/Sep are the exact analogues of Nov/Dec: months 2 and 3 of a quarter
when month 1 of that quarter is already observed (Jul for Q3, Oct for Q4).

Compares: final model (ens_qca L + lane shrinkage) vs trend-only L vs a
naive pooled-quote model (quote_signal as an ordinary feature).

Usage:  py backtest.py [--outdir .]
Writes backtest_results.json.
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import train_predict as tp  # noqa: E402


def add_lane(trn, resid_full):
    sigma2 = float(np.var(resid_full))
    lane_df = pd.DataFrame({"pickup": trn["pickup"].values,
                            "delivery": trn["delivery"].values, "r": resid_full})
    g = lane_df.groupby(["pickup", "delivery"])["r"].agg(["mean", "size"])
    tau2 = max(float(g["mean"].var() - sigma2 * np.mean(1.0 / g["size"])), 0.0)
    eff = g["mean"] * (tau2 / (tau2 + sigma2 / g["size"]))
    return eff.to_dict()


def trend_L(daily, df):
    cf, *_ = np.linalg.lstsq(
        np.column_stack([np.ones(len(daily)), daily["days"].values / 365.25]),
        daily["L"].values, rcond=None)
    return cf[0] + cf[1] * df["days"].values / 365.25


def run_one(cl, train_end, test_month):
    trn_raw = cl[cl["date"] <= train_end]
    tst_raw = cl[cl["date"].dt.to_period("M").astype(str) == test_month]
    trn, wmed = tp.prep(trn_raw)
    mkt_daily = trn.groupby("date")["market_index"].mean()
    tst, _ = tp.prep(tst_raw, w_median=wmed, market_daily=mkt_daily)
    cities = sorted(set(trn["pickup"]) | set(trn["delivery"]))
    wcuts = np.quantile(trn["w_f"], np.linspace(0, 1, 11)[1:-1])
    Xtr = tp.build_cross(trn, cities, wcuts)
    Xte = tp.build_cross(tst, cities, wcuts).reindex(columns=Xtr.columns, fill_value=0.0)
    coef = tp.ols_fit(Xtr.values, trn["logrpm"].values, lam=1.0)
    base_tr = Xtr.values @ coef
    base_te = Xte.values @ coef

    trn_r = trn.copy()
    trn_r["resid"] = trn["logrpm"].values - base_tr
    daily = tp.daily_L(trn_r)
    models = tp.fit_L_models(daily)
    L_tr = tp.predict_L(models, trn, daily)["ens_qca"]
    L_te = tp.predict_L(models, tst, daily)["ens_qca"]
    lane = add_lane(trn, trn["logrpm"].values - (base_tr + L_tr))
    lane_te = np.array([lane.get((p, d), 0.0) for p, d in zip(tst["pickup"], tst["delivery"])])

    def mape(pred_logrpm):
        pr = np.exp(pred_logrpm) * tst["distance"].values
        return float(np.mean(np.abs(pr - tst["posted_rate"].values)
                             / tst["posted_rate"].values) * 100)

    res = {"final_ens_qca_lane": mape(base_te + L_te + lane_te),
           "trend_L_only": mape(base_te + trend_L(daily, tst) + lane_te)}

    # naive pooled-quote model: structural features + quote_signal, no L, no lane
    Xtr_q = Xtr.copy(); Xtr_q["quote"] = trn["quote_signal"].values
    Xte_q = Xte.copy(); Xte_q["quote"] = tst["quote_signal"].values
    cfq = tp.ols_fit(Xtr_q.values, trn["logrpm"].values, lam=1.0)
    res["naive_pooled_quote"] = mape(Xte_q.values @ cfq)
    # quote-only recalibration assuming last regime persists (Oct-style trap):
    # use sign of corr in last training month
    last_m = trn["date"].dt.to_period("M").astype(str).max()
    sub = trn[trn["date"].dt.to_period("M").astype(str) == last_m]
    sign = np.sign(sub["quote_signal"].corr(np.log(sub["posted_rate"] / sub["distance"])))
    if sign == 0:
        sign = 1
    if sign > 0:
        rpm_q = tst["quote_signal"].values
    else:
        rpm_q = 4.13 - tst["quote_signal"].values
    pr = rpm_q * tst["distance"].values
    res["quote_last_regime_persists"] = float(
        np.mean(np.abs(pr - tst["posted_rate"].values) / tst["posted_rate"].values) * 100)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train-test.csv")
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()

    tr = pd.read_csv(args.train, parse_dates=["date"])
    tr["rpm"] = tr["posted_rate"] / tr["distance"]
    cl = tr[(tr["rpm"] >= 1.2) & (tr["rpm"] <= 3.8)].copy()
    cl["logrpm"] = np.log(cl["rpm"])
    cl = tp.add_time(cl)

    scenarios = [("2025-07-31", "2025-08", "Aug (month 2 of Q3; analog of Nov)"),
                 ("2025-08-31", "2025-09", "Sep (month 3 of Q3; analog of Dec)"),
                 ("2025-09-30", "2025-10", "Oct (month 1 of Q4)")]
    out = {}
    for end, m, label in scenarios:
        r = run_one(cl, end, m)
        out[m] = {"label": label, **r}
        print(f"{label}: " + "  ".join(f"{k}={v:.2f}%" for k, v in r.items()))
    Path(args.outdir, "backtest_results.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {Path(args.outdir) / 'backtest_results.json'}")


if __name__ == "__main__":
    main()
