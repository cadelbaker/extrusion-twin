"""Print the files in the frozen NGBoost folder and any iteration counts found in them."""
from pathlib import Path

import joblib

from baselines import _dirs
from ingest import load_config

KEYS = ("iter", "n_estimators", "n_est", "learning_rate", "max_depth", "min_samples_leaf")


def walk(obj, prefix="", depth=0):
    if depth > 4:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            walk(v, f"{prefix}/{k}", depth + 1)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj[:10]):
            walk(v, f"{prefix}[{i}]", depth + 1)
    else:
        for a in dir(obj):
            if a.startswith("_"):
                continue
            if any(s in a.lower() for s in KEYS):
                try:
                    v = getattr(obj, a)
                except Exception:
                    continue
                if isinstance(v, (int, float, str, bool)) or v is None:
                    print(f"  {prefix} .{a} = {v}")
        if isinstance(obj, (int, float, str, bool)) and any(s in prefix.lower() for s in KEYS):
            print(f"  {prefix} = {obj}")


def main():
    cfg = load_config("config.yaml")
    dt, art = _dirs(cfg)
    d = art / "models" / "ngb_final"
    for p in sorted(d.rglob("*")):
        if p.is_file():
            print(p.relative_to(d), p.stat().st_size)
    for p in sorted(d.rglob("*.joblib")):
        print("\n==", p.relative_to(d))
        try:
            obj = joblib.load(p)
        except Exception as e:
            print("  load failed:", e)
            continue
        print("  type:", type(obj).__name__, list(obj)[:15] if isinstance(obj, dict) else "")
        walk(obj)


if __name__ == "__main__":
    main()