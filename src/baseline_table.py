"""Oct 30: conformal (CQR) intervals and one baseline table with block-bootstrap CIs.

Validation rows are split in time order: the first half calibrates (conformal quantiles, constant sigma),
the second half is scored. Every model in the table is scored on the same second-half rows.

Run: .venv\\Scripts\\python.exe src\\baseline_table.py
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm

from baselines import SETPOINT_COL, _dirs, load_split
from baselines_prob import sigma_by_regime
from ingest import load_config
from metrics import crps_normal, crps_quantiles, interval_score, mae, rmse

LEVELS = (0.5, 0.8, 0.9, 0.95)
REGIMES = ["steady", "recipe_change", "startup", "off"]
REF = "LightGBM quantile"


def boot_ci(d, block=200, n_boot=1000, alpha=0.05, seed=42):
    """Block bootstrap (rows kept in time order) CI for the mean of per-row scores d."""
    d = np.asarray(d, float)
    blocks = [np.arange(s, min(s + block, len(d))) for s in range(0, len(d), block)]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(len(blocks), size=len(blocks))
        means[b] = np.concatenate([d[blocks[k]] for k in pick]).mean()
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(d.mean()), float(lo), float(hi)


def grid_interval(Q, taus, level):
    a = (1 - level) / 2
    i_lo = int(np.where(np.isclose(taus, a))[0][0])
    i_hi = int(np.where(np.isclose(taus, 1 - a))[0][0])
    return Q[:, i_lo], Q[:, i_hi]


def cqr(Qcal, ycal, Qev, taus, level, gcal=None, gev=None, min_n=50):
    """Conformalized quantile regression; optional separate corrections per group (e.g. regime at t)."""
    lo_c, hi_c = grid_interval(Qcal, taus, level)
    lo_e, hi_e = grid_interval(Qev, taus, level)
    E = np.maximum(lo_c - ycal, ycal - hi_c)

    def qhat(e):
        k = min(int(np.ceil((len(e) + 1) * level)), len(e))
        return np.sort(e)[k - 1]

    glob = qhat(E)
    if gcal is None:
        corr = np.full(len(lo_e), glob)
    else:
        by = {g: (qhat(E[gcal == g]) if (gcal == g).sum() >= min_n else glob) for g in pd.unique(gcal)}
        corr = np.array([by.get(g, glob) for g in gev])
    return lo_e - corr, hi_e + corr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dt, art = _dirs(cfg)
    out = Path(cfg["outputs"]["dir"])

    tr, va = load_split(cfg, "train"), load_split(cfg, "val")
    ytr, yva = tr["y"].to_numpy(float), va["y"].to_numpy(float)
    reg = va["meta"]["regime_target"].to_numpy()
    now_tr, now_va = tr["meta"]["y_now"].to_numpy(float), va["meta"]["y_now"].to_numpy(float)
    rnow_tr, rnow_va = tr["meta"]["regime_now"].to_numpy(), va["meta"]["regime_now"].to_numpy()
    ok = ~np.isnan(now_va)
    idx = np.arange(len(yva))
    half = len(yva) // 2
    cal, ev = ok & (idx < half), ok & (idx >= half)
    y = yva[ev]
    reg_ev = reg[ev]
    print(f"calibration rows: {int(cal.sum())}, scored rows: {int(ev.sum())}")
    print("scored rows by regime:", {g: int((reg_ev == g).sum()) for g in REGIMES})
    print("calibration rows by regime:", {g: int((reg[cal] == g).sum()) for g in REGIMES})

    bl = joblib.load(art / "preds" / "baselines_val.joblib")
    pt = joblib.load(art / "preds" / "baselines_point_val.joblib")
    pr = joblib.load(art / "preds" / "baselines_prob_val.joblib")
    Q, taus = pr["val_q"], np.asarray(pr["taus"], float)
    i50 = int(np.where(np.isclose(taus, 0.5))[0][0])

    M = {}

    def add_point(name, p):
        M[name] = dict(point=np.asarray(p)[ev], crps=None, ints=None)

    def add_normal(name, mu, sigma):
        mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
        M[name] = dict(point=mu, crps=crps_normal(y, mu, sigma),
                       ints={L: (mu + sigma * norm.ppf((1 - L) / 2), mu + sigma * norm.ppf((1 + L) / 2))
                             for L in LEVELS})

    def add_quant(name, Qe):
        M[name] = dict(point=Qe[:, i50], crps=crps_quantiles(y, Qe, taus),
                       ints={L: grid_interval(Qe, taus, L) for L in LEVELS})

    for name in ["mean (train)", "setpoint (SDickeSoll at t)", "persistence (y_t)",
                 "XGBoost A, raw target", "XGBoost A, residual to setpoint", "XGBoost B (+y_t), residual to y_t"]:
        add_point(name, bl["val"][name])
    for name in ["Random Forest A, residual to setpoint", "ANN A, residual to setpoint"]:
        add_point(name, pt["val"][name])

    n_ev = int(ev.sum())
    add_normal("persistence + constant sigma", now_va[ev], np.full(n_ev, bl["sigma_persistence"]))
    sig, glob = sigma_by_regime(ytr - now_tr, rnow_tr)
    s_va = np.array([sig.get(r, glob) for r in rnow_va])
    add_normal("persistence + sigma by regime", now_va[ev], s_va[ev])
    for name in ["XGBoost A, residual to setpoint", "Random Forest A, residual to setpoint"]:
        p = bl["val"][name] if name.startswith("XGB") else pt["val"][name]
        s = float(np.std(yva[cal] - p[cal]))              # sigma from the calibration half only
        add_normal(f"{name} + constant sigma", p[ev], np.full(n_ev, s))

    res_tr = ytr - now_tr
    glob_q = np.nanquantile(res_tr, taus)
    qreg = {}
    for r in pd.unique(rnow_tr):
        v = res_tr[(rnow_tr == r) & ~np.isnan(res_tr)]
        qreg[r] = np.quantile(v, taus) if len(v) >= 30 else glob_q
    Qp = now_va[:, None] + np.array([qreg.get(r, glob_q) for r in rnow_va])
    add_quant("persistence + empirical quantiles by regime", Qp[ev])
    add_quant(REF, Q[ev])

    for label, grouped in (("LightGBM + CQR", False), ("LightGBM + CQR by regime (at t)", True)):
        ints = {L: cqr(Q[cal], yva[cal], Q[ev], taus, L,
                       rnow_va[cal] if grouped else None, rnow_va[ev] if grouped else None) for L in LEVELS}
        M[label] = dict(point=Q[ev][:, i50], crps=None, ints=ints)

    ref_crps = M[REF]["crps"]
    rows = []
    for name, m in M.items():
        d = {"model": name, "n": n_ev, "rmse": rmse(y, m["point"]), "mae": mae(y, m["point"])}
        if m["crps"] is not None:
            mean, lo, hi = boot_ci(m["crps"])
            dm, dlo, dhi = boot_ci(m["crps"] - ref_crps)
            d.update(crps=mean, crps_lo=lo, crps_hi=hi, d_crps_vs_lgb=dm, d_lo=dlo, d_hi=dhi)
            for g in REGIMES:
                d[f"crps_{g}"] = m["crps"][reg_ev == g].mean() if (reg_ev == g).any() else np.nan
        if m["ints"] is not None:
            for L in (0.5, 0.8, 0.95):
                lo_, hi_ = m["ints"][L]
                d[f"cov{int(L * 100)}"] = float(np.mean((y >= lo_) & (y <= hi_)))
            lo_, hi_ = m["ints"][0.95]
            d["width95"] = float(np.mean(hi_ - lo_))
            d["winkler95"] = float(np.mean(interval_score(y, lo_, hi_, 0.95)))
            for g in REGIMES:
                k = reg_ev == g
                d[f"cov95_{g}"] = float(np.mean((y[k] >= lo_[k]) & (y[k] <= hi_[k]))) if k.any() else np.nan
        rows.append(d)
    tab = pd.DataFrame(rows)
    tab.to_csv(out / f"baseline_table_dt{dt}.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    prob = tab[tab["crps"].notna()].sort_values("crps")
    print("\nProbabilistic models, scored half of validation (CRPS with 95% block-bootstrap CI; difference vs LightGBM):")
    print(prob[["model", "crps", "crps_lo", "crps_hi", "d_crps_vs_lgb", "d_lo", "d_hi"]].to_string(index=False))
    print("\nCRPS by regime:")
    print(prob[["model"] + [f"crps_{g}" for g in REGIMES]].to_string(index=False))
    iv = tab[tab["cov95"].notna()]
    print("\nIntervals (nominal 50 / 80 / 95%):")
    print(iv[["model", "cov50", "cov80", "cov95", "width95", "winkler95"]].to_string(index=False))
    print("\n95% coverage by regime:")
    print(iv[["model"] + [f"cov95_{g}" for g in REGIMES]].to_string(index=False))
    print("\nPoint accuracy (median for quantile models):")
    print(tab[["model", "rmse", "mae"]].sort_values("mae").to_string(index=False))


if __name__ == "__main__":
    main()