"""Better test figures: forecast bands for well-separated episodes, and
reliability without the point-mass artifacts of the off rows.

Run: .venv\\Scripts\\python.exe src\\figures_test2.py   (after figures_test.py)
Overwrites fig_forecast_bands and fig_reliability in outputs/figs_test.
"""
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from baselines import _dirs, load_split  # noqa: E402
from figures import BLUE, COLORS, GRAY, INK, NAMES, save, style  # noqa: E402
from ingest import load_config  # noqa: E402

HOUR = np.timedelta64(1, "h")


def pick_episodes(rt, seg, tt, regimes, before=60, after=90, gap_h=48):
    """One episode per regime, from the middle of the list, >= gap_h apart."""
    chosen = []
    for r in regimes:
        starts = np.where((rt == r) & np.r_[False, rt[:-1] != r])[0]
        starts = [i for i in starts if i - before >= 0
                  and i + after < len(rt) and seg[i - before] == seg[i + after]]
        if not starts:
            continue
        mid = starts[len(starts) // 2]
        for i in sorted(starts, key=lambda s: abs(s - mid)):
            if all(abs((tt[i] - tt[j]) / HOUR) > gap_h for _, j in chosen):
                chosen.append((r, i))
                break
    return chosen


def fig_bands2(te, Q, figs):
    meta = te["meta"].reset_index(drop=True)
    y = te["y"].to_numpy(float)
    seg = meta["segment"].to_numpy()
    rt = meta["regime_target"].to_numpy()
    tt = (pd.to_datetime(meta["Datum"])
          + pd.to_timedelta(meta["lag_minutes"], unit="m")).to_numpy()
    eps = pick_episodes(rt, seg, tt, ["startup", "recipe_change", "off"])
    titles = {"startup": "Startup", "recipe_change": "Recipe change",
              "off": "Shutdown (line off)"}
    fig, axes = plt.subplots(len(eps), 1, figsize=(9, 2.9 * len(eps)))
    axes = np.atleast_1d(axes)
    mid = Q.shape[1] // 2
    for k, (ax, (r, i)) in enumerate(zip(axes, eps)):
        sl = slice(i - 60, i + 90)
        t = tt[sl]
        top = max(10.0, 1.35 * float(np.nanmax(y[sl])))
        ax.fill_between(t, Q[sl, 0], Q[sl, -1], color=BLUE, alpha=0.18,
                        linewidth=0, label="NGBoost 95% band")
        ax.fill_between(t, 0, 1, where=rt[sl] != "steady",
                        transform=ax.get_xaxis_transform(), color=GRAY,
                        alpha=0.12, linewidth=0, label="not steady")
        ax.plot(t, Q[sl, mid], color=BLUE, label="NGBoost median")
        ax.plot(t, y[sl], color=INK, lw=1.2, label="measured thickness")
        ax.set_ylim(-0.04 * top, top)
        hi = float(np.nanmax(Q[sl, -1]))
        if hi > top:
            ax.text(0.99, 0.95, f"upper band peaks at {hi:.0f} (axis cut)",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=8, color=GRAY)
        ax.set_title(titles[r], loc="left", fontsize=10)
        ax.set_ylabel("film thickness")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.set_xlabel(f"{pd.Timestamp(t[0]):%Y-%m-%d}, time of the forecast "
                      "target (10 min ahead)")
        if k == 0:
            ax.legend(ncol=4, fontsize=8, loc="lower right",
                      bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    save(fig, figs, "fig_forecast_bands")


def fig_reliability2(te, Qn, Ql, taus, figs):
    y = te["y"].to_numpy(float)
    ok = ~np.isnan(te["meta"]["y_now"].to_numpy(float))
    rt = te["meta"]["regime_target"].to_numpy()
    run = ok & (y > 0)
    panels = [("running rows", run), ("steady", run & (rt == "steady")),
              ("recipe change", run & (rt == "recipe_change")),
              ("startup", run & (rt == "startup"))]
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.2), sharey=True)
    for ax, (title, m) in zip(axes, panels):
        ax.plot([0, 1], [0, 1], color="#52514e", lw=1, ls="--")
        for key, Q in (("ngb", Qn), ("lgb", Ql)):
            e = (y[m][:, None] <= np.sort(Q[m], axis=1)).mean(axis=0)
            ax.plot(taus, e, marker="o", ms=3.5, color=COLORS[key],
                    label=NAMES[key])
        ax.set_title(f"{title} (n={int(m.sum()):,})", fontsize=9, loc="left")
        ax.set_xlabel("nominal level")
    axes[0].set_ylabel("observed share below quantile")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.text(0.01, 0.005, "rows with a target of 0 left out (clipping puts "
             "a point mass at 0)", fontsize=7, color="#52514e")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, figs, "fig_reliability")


def main():
    cfg = load_config("config.yaml")
    dt, art = _dirs(cfg)
    d = joblib.load(art / "preds" / "test_q.joblib")
    te = load_split(cfg, "test")
    taus = np.asarray(d["taus"], float)
    Qn = d["models"]["NGBoost (frozen, 5 seeds)"]
    Ql = d["models"]["LightGBM quantile"]
    figs = Path(cfg["outputs"]["dir"]) / "figs_test"
    figs.mkdir(parents=True, exist_ok=True)
    style()
    fig_bands2(te, np.sort(Qn, axis=1), figs)
    fig_reliability2(te, Qn, Ql, taus, figs)
    print("figures written to", figs)


if __name__ == "__main__":
    main()