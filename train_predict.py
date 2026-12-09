#!/usr/bin/env python3
"""
Spotter freight-rate prediction pipeline.

Trains on data/train-test.csv (Jan-Oct 2025, labelled), predicts:
  * data/validation.csv  (Nov-Dec 2025)          -> validation_predictions.csv
  * data/december-chart-inputs.csv (fixed lane) -> december_chart_inputs.csv

Model (log rate-per-mile, ridge OLS; numpy/pandas only):
  log(rpm) = f(log distance) + weight bins + equipment + market_index
             + symmetric city effects + daily time level L(date) + lane effect

Key findings baked in (see REPORT.pdf / README.md):
  * posted_rate contains ~1.4% gross outliers (rpm<1 or rpm>4) -> excluded.
  * weight has sign-flipped values -> abs(); missings -> median.
  * quote_signal flips sign by calendar month in train and is pure noise
    in Nov-Dec validation (corr with structural prediction ~= 0.00)
    -> quote_signal is NOT used as a feature anywhere.
  * market_index is an essentially daily signal (within-day sd 0.025);
    weekday effects act only through it.
  * 8 cities appear only in validation -> city effects imputed spatially
    (kNN + quadratic + latitude ensemble; validated leave-one-city-out).
  * residual daily level L(t) = upward trend + within-quarter sawtooth
    that resets (-4.3%) at quarter starts -> ensemble of quadratic/cubic
    sawtooth and quarter-anchored nonparametric shape; validated with
    rolling-origin "predict months 2-3 of a quarter" backtests.
  * lane-pair effects (~1% sd) added with empirical-Bayes shrinkage.

Validation design: rolling-origin next-month splits only (train < month,
predict month). Random splits are invalid here (temporal extrapolation +
quote regime flips leak).
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

QSTARTS = [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-04-01"),
           pd.Timestamp("2025-07-01"), pd.Timestamp("2025-10-01"),
           pd.Timestamp("2026-01-01")]


def add_time(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["days"] = (df["date"] - QSTARTS[0]).dt.days
    quarter = np.ones(len(df), dtype=int)
    qday = np.zeros(len(df), dtype=int)
    dates = df["date"].values
    for i in range(4):
        m = (dates >= np.datetime64(QSTARTS[i])) & (dates < np.datetime64(QSTARTS[i + 1]))
        quarter[m] = i + 1
        qday[m] = (dates[m] - np.datetime64(QSTARTS[i])).astype("timedelta64[D]").astype(int)
    df["quarter"] = quarter
    df["qday"] = qday
    df["qbin"] = (df["qday"] // 7) * 7
    return df


def ols_fit(X: np.ndarray, y: np.ndarray, lam: float = 1.0) -> np.ndarray:
    XtX = X.T @ X + lam * np.eye(X.shape[1])
    XtX[0, 0] -= lam
    return np.linalg.solve(XtX, X.T @ y)


def prep(df: pd.DataFrame, w_median=None, market_daily=None):
    """|weight| + median fill; market missing -> same-date mean (within file)."""
    df = df.copy()
    df["w_abs"] = df["weight"].abs()
    if w_median is None:
        w_median = df["w_abs"].median()
    df["w_f"] = df["w_abs"].fillna(w_median)
    if market_daily is None:
        dm = df.groupby("date")["market_index"].transform("mean")
        df["market_f"] = df["market_index"].fillna(dm).fillna(df["market_index"].median())
    else:
        df["market_f"] = (df["market_index"]
                          .fillna(df["date"].map(market_daily))
                          .fillna(df["market_index"].median()))
    df["logdist"] = np.log(df["distance"])
    return df, w_median


def build_cross(df: pd.DataFrame, known_cities, weight_cuts) -> pd.DataFrame:
    cols = {"const": np.ones(len(df)),
            "ld": df["logdist"].values,
            "ld2": df["logdist"].values ** 2,
            "w_k": df["w_f"].values / 1000.0,
            "market": df["market_f"].values}
    widx = np.digitize(df["w_f"].values, weight_cuts)
    for b in range(1, len(weight_cuts) + 1):
        cols[f"wb_{b}"] = (widx == b).astype(float)
    for eq in ["Flatbed", "Reefer"]:
        cols[f"eq_{eq}"] = (df["equipment"] == eq).astype(float).values
    for c in known_cities:
        cols[f"ct_{c}"] = ((df["pickup"] == c).astype(float)
                           + (df["delivery"] == c).astype(float)).values
    return pd.DataFrame(cols, index=df.index)


def spatial_city_effects(city_fe: dict, coords: dict):
    """Ensemble (kNN5 + quadratic + latitude-linear) city-effect predictor.

    city_fe: known city -> effect. coords: city -> (lat, lon) for all cities.
    Returns predictor function city -> effect for unseen cities.
    """
    cities = sorted(city_fe)
    lat = np.array([coords[c][0] for c in cities])
    lon = np.array([coords[c][1] for c in cities])
    y = np.array([city_fe[c] for c in cities])

    def fit_poly(cols_tr, cols_te):
        cf, *_ = np.linalg.lstsq(cols_tr, y, rcond=None)
        return float(cols_te @ cf)

    def predict(city):
        la, lo = coords[city]
        # latitude linear
        p_lat = fit_poly(np.column_stack([np.ones(len(y)), lat]),
                         np.array([1.0, la]))
        # quadratic spatial
        p_quad = fit_poly(
            np.column_stack([np.ones(len(y)), lat, lon, lat ** 2, lon ** 2, lat * lon]),
            np.array([1.0, la, lo, la ** 2, lo ** 2, la * lo]))
        # kNN (k=5, inverse-distance weights)
        d = np.sqrt((lat - la) ** 2 + (lon - lo) ** 2)
        idx = np.argsort(d)[:5]
        w = 1.0 / (d[idx] + 0.5)
        p_knn = float(np.average(y[idx], weights=w))
        return (p_lat + p_quad + p_knn) / 3.0

    return predict


# ---------------------------------------------------------------- L(t) models
def daily_L(df_resid: pd.DataFrame) -> pd.DataFrame:
    return (df_resid.groupby("date")
            .agg(L=("resid", "mean"), quarter=("quarter", "first"),
                 qday=("qday", "first"), qbin=("qbin", "first"),
                 days=("days", "first"))
            .reset_index())


def _poly_design(days, qday, degree):
    cols = [np.ones(len(days)), days / 365.25]
    q = qday / 91.0
    for p in range(1, degree + 1):
        cols.append(q ** p)
    return np.column_stack(cols)


def fit_L_models(daily: pd.DataFrame):
    models = {}
    for name, deg in [("saw_quad", 2), ("saw_cubic", 3)]:
        Xd = _poly_design(daily["days"].values, daily["qday"].values, deg)
        cf, *_ = np.linalg.lstsq(Xd, daily["L"].values, rcond=None)
        models[name] = (cf, deg)
    # Nonparametric within-quarter shape from fully-observed quarters,
    # quarter level anchored on that quarter's observed days.
    full_qs = [q for q, g in daily.groupby("quarter") if g["qday"].max() >= 89]
    R = {}
    for qb in range(0, 92, 7):
        vals = []
        for q in full_qs:
            sub = daily[daily["quarter"] == q]
            base = sub[sub["qday"] < 31]["L"].mean()
            v = sub[sub["qbin"] == qb]["L"].mean()
            if not np.isnan(v):
                vals.append(v - base)
        if vals:
            R[qb] = float(np.mean(vals))
    models["anchor_R"] = R
    return models


def _R_get(R, qb):
    if qb in R:
        return R[qb]
    lower = [k for k in R if k < qb]
    return R[max(lower)] if lower else 0.0


def predict_L(models, df, daily_train):
    out = {}
    for name in ["saw_quad", "saw_cubic"]:
        cf, deg = models[name]
        out[name] = _poly_design(df["days"].values, df["qday"].values, deg) @ cf
    R = models["anchor_R"]
    pred_anchor = np.zeros(len(df))
    r_vals = df["qbin"].map(lambda b: _R_get(R, int(b))).values
    for qq in np.unique(df["quarter"].values):
        m_te = df["quarter"].values == qq
        sub = daily_train[daily_train["quarter"] == qq]
        if len(sub) == 0:
            pred_anchor[m_te] = out["saw_quad"][m_te]
        else:
            icept = np.mean(sub["L"].values
                            - sub["qbin"].map(lambda b: _R_get(R, int(b))).values)
            pred_anchor[m_te] = icept + r_vals[m_te]
    out["anchor"] = pred_anchor
    out["ens_qca"] = (out["saw_quad"] + out["saw_cubic"] + out["anchor"]) / 3.0
    return out


# ------------------------------------------------------------------- main flow
def main():
    ap = argparse.ArgumentParser(description="Spotter freight-rate pipeline")
    ap.add_argument("--train", default="data/train-test.csv")
    ap.add_argument("--validation", default="data/validation.csv")
    ap.add_argument("--december", default="data/december-chart-inputs.csv")
    ap.add_argument("--template", default="data/validation-predictions-template.csv")
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()
    outdir = Path(args.outdir)

    tr = pd.read_csv(args.train, parse_dates=["date"])
    va = pd.read_csv(args.validation, parse_dates=["date"])
    dec_in = pd.read_csv(args.december, parse_dates=["date"])

    # --- target cleaning: gross outliers are separated by a wide rpm gap ---
    tr["rpm"] = tr["posted_rate"] / tr["distance"]
    n_out = int(((tr["rpm"] < 1.2) | (tr["rpm"] > 3.8)).sum())
    cl = tr[(tr["rpm"] >= 1.2) & (tr["rpm"] <= 3.8)].copy()
    cl["logrpm"] = np.log(cl["rpm"])
    cl = add_time(cl)
    va_t = add_time(va)
    print(f"train rows={len(tr)}  excluded target outliers={n_out}  used={len(cl)}")

    cl, w_median = prep(cl)
    va_t, _ = prep(va_t, w_median=w_median)  # market filled within validation file
    weight_cuts = np.quantile(cl["w_f"], np.linspace(0, 1, 11)[1:-1])

    known_cities = sorted(set(cl["pickup"]) | set(cl["delivery"]))
    Xtr = build_cross(cl, known_cities, weight_cuts)
    coef = ols_fit(Xtr.values, cl["logrpm"].values, lam=1.0)
    coef_map = dict(zip(Xtr.columns, coef))
    city_fe = {c: coef_map[f"ct_{c}"] for c in known_cities}

    # --- spatial imputation for cities unseen in train ---
    coords = {}
    for df_ in (tr, va):
        for c, g in df_.groupby("pickup"):
            coords.setdefault(c, (g["pickup_lat"].iloc[0], g["pickup_lon"].iloc[0]))
        for c, g in df_.groupby("delivery"):
            coords.setdefault(c, (g["delivery_lat"].iloc[0], g["delivery_lon"].iloc[0]))
    unseen = sorted((set(va_t["pickup"]) | set(va_t["delivery"])) - set(known_cities))
    spatial_pred = spatial_city_effects(city_fe, coords)
    spatial_eff = {c: spatial_pred(c) for c in unseen}
    print(f"unseen cities in validation: {unseen}")
    print("spatial effects:", {k: round(v, 4) for k, v in spatial_eff.items()})

    def city_offset(df):
        off = np.zeros(len(df))
        for c, eff in spatial_eff.items():
            off += eff * ((df["pickup"] == c).astype(float)
                          + (df["delivery"] == c).astype(float)).values
        return off

    # --- daily time level L(t) ---
    cl = cl.copy()
    cl["resid"] = cl["logrpm"].values - Xtr.values @ coef
    daily = daily_L(cl)
    L_models = fit_L_models(daily)

    # --- lane effects with empirical-Bayes shrinkage ---
    L_tr = predict_L(L_models, cl, daily)["ens_qca"]
    resid_full = cl["logrpm"].values - (Xtr.values @ coef + L_tr)
    sigma2 = float(np.var(resid_full))
    lane_df = pd.DataFrame({"pickup": cl["pickup"].values,
                            "delivery": cl["delivery"].values, "r": resid_full})
    g = lane_df.groupby(["pickup", "delivery"])["r"].agg(["mean", "size"])
    tau2 = max(float(g["mean"].var() - sigma2 * np.mean(1.0 / g["size"])), 0.0)
    lane_eff = g["mean"] * (tau2 / (tau2 + sigma2 / g["size"]))
    lane_lookup = lane_eff.to_dict()
    print(f"lane effect sd (tau)={np.sqrt(tau2):.4f}  resid sd={np.sqrt(sigma2):.4f}")

    # --- diagnostic: quote_signal regime in validation (must be ~0 corr) ---
    Xva = build_cross(va_t, known_cities, weight_cuts).reindex(columns=Xtr.columns, fill_value=0.0)
    struct_logrpm_va = Xva.values @ coef + city_offset(va_t)
    diag = va_t.assign(struct_rpm=np.exp(struct_logrpm_va),
                       month=va_t["date"].dt.to_period("M").astype(str))
    for m, gg in diag.groupby("month"):
        print(f"  diag {m}: corr(quote_signal, structural rpm) = "
              f"{gg['quote_signal'].corr(gg['struct_rpm']):+.3f}  (quote excluded from model)")

    # --- validation predictions ---
    L_va = predict_L(L_models, va_t, daily)["ens_qca"]
    lane_va = np.array([lane_lookup.get((p, d), 0.0)
                        for p, d in zip(va_t["pickup"], va_t["delivery"])])
    pred_logrpm_va = struct_logrpm_va + L_va + lane_va
    pred_rate_va = np.exp(pred_logrpm_va) * va_t["distance"].values
    assert np.isfinite(pred_rate_va).all() and (pred_rate_va > 0).all()
    out_pred = pd.DataFrame({"load_id": va_t["load_id"].values,
                             "predicted_rate": np.round(pred_rate_va, 2)})
    out_pred.to_csv(outdir / "validation_predictions.csv", index=False)
    print(f"wrote {outdir / 'validation_predictions.csv'} rows={len(out_pred)} "
          f"rpm median={np.median(pred_rate_va / va_t['distance'].values):.3f}")

    if Path(args.template).is_file():
        tpl = pd.read_csv(args.template)
        assert set(tpl["load_id"]) == set(out_pred["load_id"]), "load_id mismatch vs template"
        print("load_id set matches template ✓")

    # --- December fixed-lane chart inputs ---
    dec_daily_mkt = va_t.groupby("date")["market_f"].mean()
    dec = dec_in.copy()
    dec["market_index"] = dec["date"].map(dec_daily_mkt)
    assert dec["market_index"].notna().all(), "missing December market_index"
    dec = add_time(dec)
    dec["mpick"] = dec["pickup"]; dec["mdel"] = dec["delivery"]
    dec_prep = dec.copy()
    dec_prep["weight"] = dec_prep["weight"].astype(float)
    dec_prep, _ = prep(dec_prep, w_median=w_median,
                       market_daily=dec_daily_mkt)
    # prep() recomputes market_f from market_index column filled above (daily map fallback)
    Xdec = build_cross(dec_prep, known_cities, weight_cuts).reindex(columns=Xtr.columns, fill_value=0.0)
    L_dec = predict_L(L_models, dec_prep, daily)["ens_qca"]
    lane_dec = np.array([lane_lookup.get((p, d), 0.0)
                         for p, d in zip(dec_prep["pickup"], dec_prep["delivery"])])
    pred_dec = np.exp(Xdec.values @ coef + city_offset(dec_prep) + L_dec + lane_dec) \
        * dec_prep["distance"].values
    out_dec = dec_in.copy()
    out_dec["predicted_rate"] = np.round(pred_dec, 2)
    out_dec["date"] = pd.to_datetime(out_dec["date"]).dt.strftime("%Y-%m-%d")
    out_dec.to_csv(outdir / "december_chart_inputs.csv", index=False)
    print(f"wrote {outdir / 'december_chart_inputs.csv'} Dec rate range "
          f"${pred_dec.min():.0f}-${pred_dec.max():.0f}")


if __name__ == "__main__":
    main()
