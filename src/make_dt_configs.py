"""Write config_dt{N}.yaml for the horizon sweep (copies of config.yaml).

Run: .venv\\Scripts\\python.exe src\\make_dt_configs.py
"""
import yaml

HORIZONS = [2, 30, 60]


def set_key(d, key, val):
    hit = False
    for k, v in d.items():
        if k == key:
            d[k] = val
            hit = True
        elif isinstance(v, dict):
            hit = set_key(v, key, val) or hit
    return hit


def main():
    for n in HORIZONS:
        with open("config.yaml", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        if not set_key(cfg, "delta_t_minutes", n):
            raise SystemExit("delta_t_minutes not found in config.yaml")
        cfg["outputs"]["dir"] = f"outputs_dt{n}"
        cfg["baselines"]["xgb"]["n_trials"] = 10
        out = f"config_dt{n}.yaml"
        with open(out, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        print("wrote", out)


if __name__ == "__main__":
    main()