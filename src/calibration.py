"""Nov 4: calibration on validation (reliability and PIT on the quantile grid).

Run: .venv\\Scripts\\python.exe src\\calibration.py
"""
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from baselines import _dirs, load_split  # noqa: E402
from ingest import load_config  # noqa: E402
from metrics import DEFAULT_TAUS  # noqa: E402

GROUPS = ["all", "steady", "recipe_change", "startup", "off"]
PTS = (0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975)


def main():
    cfg = load_config("config.yaml")
    dt, art = _dirs(cfg)
    va = load_split(cfg, "val")
    y = va["y"].to_numpy(float)
    reg = va["meta"]["regime_target"].to_numpy()
    ok = ~np.isnan(va["meta"]["y_now"].to_numpy(float))
    taus = np.asarray(DEFAULT_TAUS, float)
    pdir = art / "preds"
    ngb = joblib.load(pdir / "ngb_confirm_val.joblib")["val_q"]
    lgb = joblib.load(pdir / "baselines_prob_val.joblib")["val_q"]
    preds = {"gated Laplace NGBoost": np.asarray(ngb, float),
             "LightGBM quantile": np.asarray(lgb, float)}

    masks = {"all": ok}
    for g in GROUPS[1:]:
        masks[g] = ok & (reg == g)

    emp, rows = {}, []
    for name, Q in preds.items():
        for g, m in masks.items():
            e = (y[m][:, None] <= Q[m]).mean(axis=0)
            emp[(name, g)] = e
            row = {"model": name, "group": g, "n": int(m.sum()),
                   "mean_abs_err": round(float(np.mean(np.abs(e - taus))), 3)}
            for t in PTS:
                k = int(np.argmin(np.abs(taus - t)))
                row[f"F({t})"] = round(float(e[k]), 3)
            rows.append(row)
    tab = pd.DataFrame(rows)

    out = Path(cfg["outputs"]["dir"])
    figs = out / "figs"
    figs.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "calibration_val.csv", index=False)
    colors = {"gated Laplace NGBoost": "#1f77b4",
              "LightGBM quantile": "#d55e00"}

    fig, axes = plt.subplots(1, 5, figsize=(17, 3.6), sharey=True)
    for ax, g in zip(axes, GROUPS):
        ax.plot([0, 1], [0, 1], color="0.6", lw=1)
        for name in preds:
            ax.plot(taus, emp[(name, g)], marker="o", ms=3, lw=1.2,
                    color=colors[name], label=name)
        ax.set_title(f"{g} (n={int(masks[g].sum())})", fontsize=10)
        ax.set_xlabel("nominal quantile level")
    axes[0].set_ylabel("observed share below quantile")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(figs / "reliability_val.png", dpi=160)
    plt.close(fig)

    ex = np.diff(np.r_[0.0, taus, 1.0])
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.6), sharey=True)
    for ax, g in zip(axes, GROUPS):
        for i, name in enumerate(preds):
            obs = np.diff(np.r_[0.0, emp[(name, g)], 1.0])
            x = np.arange(len(obs)) + (i - 0.5) * 0.4
            ax.bar(x, obs / ex, width=0.4, color=colors[name], label=name)
        ax.axhline(1.0, color="k", lw=1)
        ax.set_title(f"{g} (n={int(masks[g].sum())})", fontsize=10)
        ax.set_xlabel("PIT cell (quantile-grid interval)")
    axes[0].set_ylabel("observed / expected frequency")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "pit_val.png", dpi=160)
    plt.close(fig)

    pd.set_option("display.width", 230)
    print(tab.to_string(index=False))
    print(f"\nsaved {out / 'calibration_val.csv'}")
    print(f"saved {figs / 'reliability_val.png'} and {figs / 'pit_val.png'}")


if __name__ == "__main__":
    main()