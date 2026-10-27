"""Validation-only ablations of the frozen NGBoost ensemble, from saved predictions:
(1) clipping the quantiles at 0 vs not, (2) ensemble size 1 to 5 seeds.
No refitting and no test data. Run: .venv\\Scripts\\python.exe src\\ablation_val.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from baselines import _dirs, load_split
from figures import boot_ci
from ingest import load_config
from metrics import DEFAULT_TAUS, crps_quantiles
from postprocess import clip_nonneg
from test_eval import check_manifest

GROUPS = ["all", "steady", "recipe_change", "startup", "off"]


def main():
    cfg = load_config("config.yaml")
    dt, art = _dirs(cfg)
    check_manifest()
    va = load_split(cfg, "val")
    taus = np.asarray(DEFAULT_TAUS, float)
    y = va["y"].to_numpy(float)
    ok = ~np.isnan(va["meta"]["y_now"].to_numpy(float))
    rt = va["meta"]["regime_target"].to_numpy()
    seeds = [np.asarray(joblib.load(art / "models" / "ngb_final" / f"seed{i}_val_q.joblib"), float)
             for i in range(5)]
    for i, q in enumerate(seeds):
        assert q.shape == (len(y), len(taus)), f"seed{i} shape {q.shape} vs {(len(y), len(taus))}"
    masks = {g: (ok if g == "all" else ok & (rt == g)) for g in GROUPS}

    def score(Q):
        s = np.zeros(len(y))
        s[ok] = crps_quantiles(y[ok], np.sort(Q[ok], axis=1), taus)
        return s

    def line(label, s):
        m, lo, hi = boot_ci(s, masks["all"])
        return f"  {label:34s} {m:.3f} ({lo:.3f} to {hi:.3f})"

    rows = []
    ens5 = np.mean(seeds, axis=0)
    s_raw, s_clip = score(ens5), score(clip_nonneg(ens5))
    print("\n1) Clipping at 0, 5-seed ensemble, validation CRPS (notes: 2.663 -> 2.502)")
    print(line("not clipped", s_raw))
    print(line("clipped at 0", s_clip))
    print("  Paired difference (clipped minus not clipped; negative = clipping helps)")
    for g in GROUPS:
        m, lo, hi = boot_ci(s_clip - s_raw, masks[g])
        print(f"    {g:14s} {m:+.3f} ({lo:+.3f} to {hi:+.3f})")
        rows.append({"ablation": "clipping", "comparison": "clipped - not clipped",
                     "group": g, "diff": m, "lo": lo, "hi": hi})

    print("\n2) Ensemble size (clipped), validation CRPS")
    single = [score(clip_nonneg(q)) for q in seeds]
    means = [float(s[ok].mean()) for s in single]
    print(f"  single seeds: {', '.join(f'{m:.3f}' for m in means)}  "
          f"(mean {np.mean(means):.3f}, std {np.std(means, ddof=1):.3f})")
    ens_scores = {}
    for k in range(1, 6):
        ens_scores[k] = score(clip_nonneg(np.mean(seeds[:k], axis=0)))
        print(line(f"first {k} seed(s) averaged", ens_scores[k]))
    print("  Paired difference, 5-seed ensemble minus one seed (negative = ensemble better)")
    for i, s in enumerate(single):
        m, lo, hi = boot_ci(ens_scores[5] - s, masks["all"])
        print(f"    seed {i}: {m:+.3f} ({lo:+.3f} to {hi:+.3f})")
        rows.append({"ablation": "ensemble", "comparison": f"5 seeds - seed {i}",
                     "group": "all", "diff": m, "lo": lo, "hi": hi})
    out = Path(cfg["outputs"]["dir"])
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "ablation_val.csv", index=False)
    print("\nWrote outputs\\ablation_val.csv")


if __name__ == "__main__":
    main()