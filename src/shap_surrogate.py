"""Surrogate SHAP for the frozen NGBoost ensemble (validation rows only).

Two XGBoost surrogates imitate the ensemble's saved validation predictions:
  (a) median forecast minus setpoint, (b) log(1 + 95% interval width).
They are fitted on the first half of the validation rows, checked on the second
half (fidelity), and explained there with exact TreeSHAP (XGBoost pred_contribs).
No test data, no change to any frozen model.
Run: .venv\\Scripts\\python.exe src\\shap_surrogate.py
"""
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr

from baselines import SETPOINT_COL, _dirs, load_split
from ingest import load_config
from metrics import DEFAULT_TAUS
from postprocess import clip_nonneg
from test_eval import check_manifest


def idx(taus, t):
    return int(np.argmin(np.abs(taus - t)))


def main():
    cfg = load_config("config.yaml")
    dt, art = _dirs(cfg)
    check_manifest()
    va = load_split(cfg, "val")
    X = va["X"].reset_index(drop=True)
    taus = np.asarray(DEFAULT_TAUS, float)
    ok = ~np.isnan(va["meta"]["y_now"].to_numpy(float))
    steady_now = np.asarray(va["meta"]["regime_now"]) == "steady"
    seeds = [np.asarray(joblib.load(art / "models" / "ngb_final" / f"seed{i}_val_q.joblib"), float)
             for i in range(5)]
    Q = np.sort(clip_nonneg(np.mean(seeds, axis=0)), axis=1)
    assert Q.shape[0] == len(X)
    sp = X[SETPOINT_COL].to_numpy(float)
    i50, i025, i975 = idx(taus, 0.5), idx(taus, 0.025), idx(taus, 0.975)
    targets = {
        "median_minus_setpoint": Q[:, i50] - sp,
        "log_width95": np.log1p(Q[:, i975] - Q[:, i025]),
    }
    rows = np.flatnonzero(ok)
    half = len(rows) // 2
    fit_idx, exp_idx = rows[:half], rows[half:]
    n_in = int(0.8 * len(fit_idx))
    tr_idx, es_idx = fit_idx[:n_in], fit_idx[n_in:]
    out = Path(cfg["outputs"]["dir"])
    fig_dir = out / "figs_shap"
    fig_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    tops = {}
    for name, t in targets.items():
        m = xgb.XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=6,
                             subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                             tree_method="hist", early_stopping_rounds=50,
                             random_state=cfg["seed"], n_jobs=-1)
        m.fit(X.iloc[tr_idx], t[tr_idx], eval_set=[(X.iloc[es_idx], t[es_idx])], verbose=False)
        rng = (0, m.best_iteration + 1)
        pred = m.predict(X.iloc[exp_idx], iteration_range=rng)
        te_ = t[exp_idx]
        r2 = 1 - np.sum((te_ - pred) ** 2) / np.sum((te_ - te_.mean()) ** 2)
        rho = spearmanr(te_, pred)[0]
        print(f"\n== Surrogate for {name}: {m.best_iteration + 1} trees; fidelity on the held-out "
              f"second half (n={len(exp_idx)}): R2 {r2:.3f}, Spearman {rho:.3f}")
        c = m.get_booster().predict(xgb.DMatrix(X.iloc[exp_idx]), pred_contribs=True,
                                    iteration_range=rng)[:, :-1]
        a = np.abs(c)
        s_now = steady_now[exp_idx]
        tab = pd.DataFrame({"feature": X.columns, "mean_abs_shap": a.mean(0),
                            "steady_now": a[s_now].mean(0), "not_steady_now": a[~s_now].mean(0)})
        tab["share_pct"] = 100 * tab["mean_abs_shap"] / tab["mean_abs_shap"].sum()
        tab = tab.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        tab.to_csv(out / f"shap_{name}.csv", index=False)
        print(f"Top 15 features (mean |SHAP|, in the target's units; share of total):")
        print(tab.head(15).round(4).to_string(index=False))
        print(f"Top 5 hold {tab['share_pct'].head(5).sum():.1f}% and top 10 hold "
              f"{tab['share_pct'].head(10).sum():.1f}% of the total attribution")
        tops[name] = tab.head(15)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    titles = {"median_minus_setpoint": "Median forecast minus setpoint",
              "log_width95": "log(1 + 95% interval width)"}
    for ax, (name, tab) in zip(axes, tops.items()):
        tab = tab.iloc[::-1]
        ax.barh(tab["feature"], tab["mean_abs_shap"], color="#3b6ea5")
        ax.set_title(titles[name], fontsize=10)
        ax.set_xlabel("mean |SHAP| (surrogate)", fontsize=9)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_shap_top15.png", dpi=200)
    fig.savefig(fig_dir / "fig_shap_top15.pdf")
    print("\nWrote outputs\\shap_median_minus_setpoint.csv, shap_log_width95.csv and "
          "outputs\\figs_shap\\fig_shap_top15.png/.pdf")


if __name__ == "__main__":
    main()