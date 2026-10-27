"""Single test-set evaluation of the frozen models. Run ONCE.

Run: .venv\\Scripts\\python.exe src\\test_eval.py
Scores NGBoost (5-seed ensemble), LightGBM quantile and persistence +
empirical quantiles, all clipped at 0, plus the setpoint point baseline.
Writes outputs/test_results.csv, preds/test_q.joblib, outputs/replay_test.csv.
"""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from baselines import SETPOINT_COL, _dirs, load_split
from figures import boot_ci, persistence_quantiles
from ingest import load_config
from metrics import DEFAULT_TAUS, crps_quantiles, evaluate_point, evaluate_quantiles
from ngb_final import predict_quantiles
from postprocess import clip_nonneg

GROUPS = ["all", "steady", "recipe_change", "startup", "off"]


def check_manifest():
    man = json.loads(Path("freeze_manifest.json").read_text())
    bad = []
    for f, h in man["files"].items():
        p = Path(f)
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != h:
            bad.append(f)
    hard = [f for f in bad if not f.replace("\\", "/").startswith("src/")]
    soft = [f for f in bad if f not in hard]
    if hard:
        raise SystemExit("STOP: frozen files changed since the freeze:\n  "
                         + "\n  ".join(hard))
    if soft:
        print("WARNING: source files changed since the freeze:", soft)
    print(f"freeze check passed ({len(man['files'])} files, "
          f"{len(soft)} source warnings)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config("config.yaml")
    dt, art = _dirs(cfg)
    out = Path(cfg["outputs"]["dir"])
    out.mkdir(exist_ok=True)
    done = out / "test_results.csv"
    if done.exists() and not args.force:
        raise SystemExit("test_results.csv exists: the test set was already "
                         "evaluated. Do not run it again.")
    check_manifest()

    tr, te = load_split(cfg, "train"), load_split(cfg, "test")
    taus = np.asarray(DEFAULT_TAUS, float)
    X = te["X"]
    y = te["y"].to_numpy(float)
    meta = te["meta"].reset_index(drop=True)
    ynow = meta["y_now"].to_numpy(float)
    ok = ~np.isnan(ynow)
    rt = meta["regime_target"].to_numpy()
    rnow = meta["regime_now"].to_numpy()
    sp = X[SETPOINT_COL].to_numpy(float)

    Qn = clip_nonneg(predict_quantiles(art, X, rnow))
    lg = joblib.load(art / "models" / "lgb_quantiles.joblib")["lgb_quantiles"]
    A = X.to_numpy(np.float32)
    Ql = np.column_stack([m.predict(A, num_iteration=m.best_iteration_)
                          for m in lg]) + sp[:, None]
    Ql = clip_nonneg(np.sort(Ql, axis=1))
    Qp = clip_nonneg(persistence_quantiles(tr, te, taus))
    models = {"NGBoost (frozen, 5 seeds)": Qn, "LightGBM quantile": Ql,
              "Persistence + empirical quantiles": Qp}

    tabs = []
    for name, Q in models.items():
        t = evaluate_quantiles(y[ok], Q[ok], taus=taus, regimes=rt[ok])
        t.insert(0, "model", name)
        tabs.append(t)
    res = pd.concat(tabs, ignore_index=True)
    res.to_csv(done, index=False)
    pd.set_option("display.width", 250)
    print(f"\nTEST SET: {int(ok.sum())} scored rows of {len(y)}")
    for col in ("crps", "cov95", "width95", "mae"):
        if col in res.columns:
            print(f"\n{col} by regime (test):")
            print(res.pivot(index="model", columns="group",
                            values=col).round(3))
    print("\nSetpoint point baseline (test):")
    print(evaluate_point(y[ok], sp[ok], regimes=rt[ok]).round(3)
          .to_string(index=False))

    sc = {}
    for name, Q in models.items():
        s = np.zeros(len(y))
        s[ok] = crps_quantiles(y[ok], Q[ok], taus)
        sc[name] = s
    masks = {g: (ok if g == "all" else ok & (rt == g)) for g in GROUPS}
    print("\nCRPS with 95% block-bootstrap interval (test):")
    for name in models:
        for g in GROUPS:
            m, lo, hi = boot_ci(sc[name], masks[g])
            print(f"{name:36s} {g:14s} n={int(masks[g].sum()):6d} "
                  f"{m:7.3f} ({lo:.3f} to {hi:.3f})")
    names = list(models)
    for other in names[1:]:
        d = sc[names[0]] - sc[other]
        print(f"\nPaired CRPS difference, {names[0]} minus {other} "
              "(negative = NGBoost better):")
        for g in GROUPS:
            m, lo, hi = boot_ci(d, masks[g])
            print(f"  {g:14s} {m:+.3f} ({lo:+.3f} to {hi:+.3f})")

    joblib.dump({"taus": taus, "y": y, "ok": ok, "regime_target": rt,
                 "regime_now": rnow, "models": models},
                art / "preds" / "test_q.joblib")
    t_target = (pd.to_datetime(meta["Datum"])
                + pd.to_timedelta(meta["lag_minutes"], unit="m"))

    def q(t):
        return Qn[:, int(np.argmin(np.abs(taus - t)))]

    df = pd.DataFrame({
        "time": t_target.dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "segment": meta["segment"].to_numpy(),
        "regime_now": rnow, "measured": y, "pred_median": q(0.5),
        "lower95": q(0.025), "upper95": q(0.975),
        "lower80": q(0.1), "upper80": q(0.9),
        "lower50": q(0.25), "upper50": q(0.75)})
    df["outside95"] = ((df.measured < df.lower95)
                       | (df.measured > df.upper95)).astype(int)
    df = df.drop_duplicates("time").sort_values("time").round(3)
    df.to_csv(out / "replay_test.csv", index=False)
    print(f"\nwrote outputs/replay_test.csv ({len(df)} rows), "
          f"share outside the 95% band {df.outside95.mean():.3f}")


if __name__ == "__main__":
    main()