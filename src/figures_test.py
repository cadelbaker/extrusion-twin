"""Test-set figures from the saved predictions (post-hoc, no refitting).

Run: .venv\\Scripts\\python.exe src\\figures_test.py
Needs preds/test_q.joblib (written by test_eval.py).
Writes PNG and PDF files to outputs/figs_test (validation figures untouched).
All quantiles are clipped at 0, so the lowest quantiles of rows with a
target of 0 sit exactly at 0 (a point mass), which shows in reliability.
"""
from pathlib import Path

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

from baselines import _dirs, load_split  # noqa: E402
from figures import (COLORS, MUTED, NAMES, REG, boot_ci, fig_bands,  # noqa: E402
                     fig_reliability, save, style)
from ingest import load_config  # noqa: E402
from metrics import crps_quantiles  # noqa: E402


def dotchart(y, ok, rt, Qs, taus, stat, figs, name, xlabel,
             log=False, ref=None):
    groups = ["all"] + REG
    per = {}
    for key, Q in Qs.items():
        s = np.zeros(len(y))
        s[ok] = stat(y[ok], np.sort(Q[ok], axis=1), taus)
        per[key] = s
    fig, ax = plt.subplots(figsize=(8, 4.2))
    offs = {"ngb": -0.2, "lgb": 0.0, "base": 0.2}
    for key in ("ngb", "lgb", "base"):
        for gi, g in enumerate(groups):
            mask = ok if g == "all" else ok & (rt == g)
            m, lo, hi = boot_ci(per[key], mask)
            err = [[max(m - lo, 0.0)], [max(hi - m, 0.0)]]
            ax.errorbar(m, gi + offs[key], xerr=err, fmt="o", ms=6,
                        color=COLORS[key], capsize=3,
                        label=NAMES[key] if gi == 0 else None)
    labels = []
    for g in groups:
        n = int((ok if g == "all" else ok & (rt == g)).sum())
        labels.append(f"{g.replace('_', ' ')} (n={n:,})")
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    if log:
        ax.set_xscale("log")
        ticks = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    if ref is not None:
        ax.axvline(ref, color=MUTED, lw=1, ls="--")
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=3)
    fig.tight_layout()
    save(fig, figs, name)


def crps_stat(y, Q, taus):
    return crps_quantiles(y, Q, taus)


def hit_stat(y, Q, taus):
    return ((y >= Q[:, 0]) & (y <= Q[:, -1])).astype(float)


def main():
    cfg = load_config("config.yaml")
    dt, art = _dirs(cfg)
    d = joblib.load(art / "preds" / "test_q.joblib")
    te = load_split(cfg, "test")
    taus = np.asarray(d["taus"], float)
    M = d["models"]
    Qn = M["NGBoost (frozen, 5 seeds)"]
    Ql = M["LightGBM quantile"]
    Qp = M["Persistence + empirical quantiles"]
    y, ok = d["y"], d["ok"]
    rt = d["regime_target"]
    figs = Path(cfg["outputs"]["dir"]) / "figs_test"
    figs.mkdir(parents=True, exist_ok=True)
    style()
    Qs = {"ngb": Qn, "lgb": Ql, "base": Qp}
    dotchart(y, ok, rt, Qs, taus, crps_stat, figs, "fig_crps_by_regime",
             "CRPS, log scale (lower is better); 95% block-bootstrap "
             "interval (test)", log=True)
    dotchart(y, ok, rt, Qs, taus, hit_stat, figs, "fig_coverage_by_regime",
             "95% interval coverage (test); dashed line = nominal 0.95",
             ref=0.95)
    fig_reliability(te, Qn, Ql, taus, figs)
    try:
        fig_bands(te, np.sort(Qn, axis=1), figs)
    except ValueError as e:
        print("bands figure skipped:", e)
    print("figures written to", figs)


if __name__ == "__main__":
    main()