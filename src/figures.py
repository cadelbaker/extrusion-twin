"""Paper figures from saved validation results (PNG for slides, PDF for LaTeX).

Run: .venv\\Scripts\\python.exe src\\figures.py
Needs: preds/ngb_final_val.joblib, preds/baselines_prob_val.joblib and
outputs/dt_sweep.csv (run sweep_table.py first).
"""
from pathlib import Path

import joblib
import matplotlib
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

from baselines import _dirs, load_split  # noqa: E402
from ingest import load_config  # noqa: E402
from metrics import DEFAULT_TAUS, crps_quantiles  # noqa: E402

BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#7a7a76"
INK, MUTED = "#0b0b0b", "#52514e"
REG = ["steady", "recipe_change", "startup", "off"]
NAMES = {"ngb": "NGBoost (gated Laplace, 5 seeds)",
         "lgb": "LightGBM quantile",
         "base": "Persistence + empirical quantiles"}
COLORS = {"ngb": BLUE, "lgb": ORANGE, "base": GRAY}


def style():
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "lines.linewidth": 1.8,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "legend.frameon": False})


def save(fig, figs, name):
    fig.savefig(figs / f"{name}.png", dpi=200)
    fig.savefig(figs / f"{name}.pdf")
    plt.close(fig)
    print("saved", figs / f"{name}.png")


def persistence_quantiles(tr, va, taus):
    ytr = tr["y"].to_numpy(float)
    ynow_tr = tr["meta"]["y_now"].to_numpy(float)
    rnow_tr = tr["meta"]["regime_now"].to_numpy()
    okt = ~np.isnan(ynow_tr)
    res = ytr - ynow_tr
    glob = np.quantile(res[okt], taus)
    ynow = va["meta"]["y_now"].to_numpy(float)
    rnow = va["meta"]["regime_now"].to_numpy()
    P = np.full((len(ynow), len(taus)), np.nan)
    for g in np.unique(rnow):
        m = okt & (rnow_tr == g)
        qg = np.quantile(res[m], taus) if m.sum() >= 50 else glob
        P[rnow == g] = ynow[rnow == g][:, None] + qg
    return P


def boot_ci(score, mask, block=200, n=2000, seed=0):
    nb = int(np.ceil(len(score) / block))
    blk = np.arange(len(score)) // block
    rng = np.random.default_rng(seed)
    counts = np.stack([np.bincount(rng.integers(0, nb, nb), minlength=nb)
                       for _ in range(n)]).astype(float)
    m = mask.astype(float)
    s = np.bincount(blk, weights=np.where(mask, score, 0.0), minlength=nb)
    k = np.bincount(blk, weights=m, minlength=nb)
    den = counts @ k
    est = (counts @ s)[den > 0] / den[den > 0]
    mean = float(score[mask].mean())
    lo, hi = np.percentile(est, [2.5, 97.5])
    return mean, float(lo), float(hi)


def fig_bands(va, Q, figs):
    meta = va["meta"].reset_index(drop=True)
    y = va["y"].to_numpy(float)
    seg = meta["segment"].to_numpy()
    rt = meta["regime_target"].to_numpy()
    tt = (pd.to_datetime(meta["Datum"])
          + pd.to_timedelta(meta["lag_minutes"], unit="m")).to_numpy()
    mid = Q.shape[1] // 2
    panels = []
    for r in ("startup", "recipe_change", "off"):
        starts = np.where((rt == r) & np.r_[False, rt[:-1] != r])[0]
        for i in starts:
            lo, hi = i - 60, i + 90
            if lo >= 0 and hi < len(rt) and seg[lo] == seg[hi]:
                panels.append((r, lo, hi))
                break
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 2.9 * len(panels)))
    axes = np.atleast_1d(axes)
    titles = {"startup": "Startup", "recipe_change": "Recipe change",
              "off": "Shutdown (line off)"}
    for k, (ax, (r, lo, hi)) in enumerate(zip(axes, panels)):
        sl = slice(lo, hi)
        t = tt[sl]
        ax.fill_between(t, Q[sl, 0], Q[sl, -1], color=BLUE, alpha=0.18,
                        linewidth=0, label="NGBoost 95% band")
        ax.fill_between(t, 0, 1, where=rt[sl] != "steady",
                        transform=ax.get_xaxis_transform(), color=GRAY,
                        alpha=0.12, linewidth=0, label="not steady")
        ax.plot(t, Q[sl, mid], color=BLUE, label="NGBoost median")
        ax.plot(t, y[sl], color=INK, lw=1.2, label="measured thickness")
        ax.set_title(titles[r], loc="left", fontsize=10)
        ax.set_ylabel("film thickness")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.set_xlabel(f"{pd.Timestamp(t[0]):%Y-%m-%d}, time of the "
                      "forecast target (10 min ahead)")
        if k == 0:
            ax.legend(ncol=4, fontsize=8, loc="lower right",
                      bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    save(fig, figs, "fig_forecast_bands")


def fig_regimes(tr, va, Qn, Ql, taus, figs):
    y = va["y"].to_numpy(float)
    ok = ~np.isnan(va["meta"]["y_now"].to_numpy(float))
    rt = va["meta"]["regime_target"].to_numpy()
    Qb = persistence_quantiles(tr, va, taus)
    scores = {}
    for key, Q in (("ngb", Qn), ("lgb", Ql), ("base", Qb)):
        s = np.zeros(len(y))
        s[ok] = crps_quantiles(y[ok], np.sort(Q[ok], axis=1), taus)
        scores[key] = s
    groups = ["all"] + REG
    fig, ax = plt.subplots(figsize=(8, 4.2))
    offs = {"ngb": -0.2, "lgb": 0.0, "base": 0.2}
    for key in ("ngb", "lgb", "base"):
        for gi, g in enumerate(groups):
            mask = ok if g == "all" else ok & (rt == g)
            m, lo, hi = boot_ci(scores[key], mask)
            err = [[max(m - lo, 0.0)], [max(hi - m, 0.0)]]
            ax.errorbar(m, gi + offs[key], xerr=err,
                        fmt="o", ms=6, color=COLORS[key], capsize=3,
                        label=NAMES[key] if gi == 0 else None)
    labels = []
    for g in groups:
        n = int((ok if g == "all" else ok & (rt == g)).sum())
        labels.append(f"{g.replace('_', ' ')} (n={n:,})")
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ticks = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("CRPS, log scale (lower is better); "
                  "95% block-bootstrap interval")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=3)
    fig.tight_layout()
    save(fig, figs, "fig_crps_by_regime")


def fig_horizon(out, figs):
    p = out / "dt_sweep.csv"
    if not p.exists():
        print("missing", p, "(run sweep_table.py)")
        return
    d = pd.read_csv(p).sort_values("dt_min")
    x = np.arange(len(d))
    labels = [f"{int(v)} min" for v in d.dt_min]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    spec = [("crps", "CRPS (lower is better)"),
            ("cov95", "95% interval coverage"),
            ("width95", "95% interval width")]
    for ax, (col, title) in zip(axes, spec):
        ax.plot(x, d[f"ngb_{col}"], marker="o", ms=6, color=BLUE,
                label="NGBoost")
        ax.plot(x, d[f"lgb_{col}"], marker="o", ms=6, color=ORANGE,
                label="LightGBM")
        if col == "cov95":
            ax.axhline(0.95, color=MUTED, lw=1, ls="--")
            ax.text(x[-1], 0.9503, "nominal 0.95", ha="right", va="bottom",
                    fontsize=8, color=MUTED)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("forecast horizon")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save(fig, figs, "fig_horizon")


def fig_reliability(va, Qn, Ql, taus, figs):
    y = va["y"].to_numpy(float)
    ok = ~np.isnan(va["meta"]["y_now"].to_numpy(float))
    rt = va["meta"]["regime_target"].to_numpy()
    groups = ["all"] + REG
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.1), sharey=True)
    for ax, g in zip(axes, groups):
        m = ok if g == "all" else ok & (rt == g)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
        for key, Q in (("ngb", Qn), ("lgb", Ql)):
            e = (y[m][:, None] <= np.sort(Q[m], axis=1)).mean(axis=0)
            ax.plot(taus, e, marker="o", ms=3.5, color=COLORS[key],
                    label=NAMES[key])
        ax.set_title(f"{g.replace('_', ' ')} (n={int(m.sum()):,})",
                     fontsize=9, loc="left")
        ax.set_xlabel("nominal level")
    axes[0].set_ylabel("observed share below quantile")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, figs, "fig_reliability")


def main():
    cfg = load_config("config.yaml")
    dt, art = _dirs(cfg)
    tr, va = load_split(cfg, "train"), load_split(cfg, "val")
    taus = np.asarray(DEFAULT_TAUS, float)
    out = Path(cfg["outputs"]["dir"])
    figs = out / "figs"
    figs.mkdir(parents=True, exist_ok=True)
    Qn = np.asarray(joblib.load(art / "preds" / "ngb_final_val.joblib")
                    ["val_q"], float)
    Ql = np.asarray(joblib.load(art / "preds" / "baselines_prob_val.joblib")
                    ["val_q"], float)
    style()
    fig_bands(va, np.sort(Qn, axis=1), figs)
    fig_regimes(tr, va, Qn, Ql, taus, figs)
    fig_horizon(out, figs)
    fig_reliability(va, Qn, Ql, taus, figs)


if __name__ == "__main__":
    main()