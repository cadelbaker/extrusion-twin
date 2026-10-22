import argparse

from ingest import load_config
from preprocess import prepare


def main():
    p = argparse.ArgumentParser(description="Extrusion twin pipeline")
    p.add_argument("command", choices=["prepare", "baselines"])
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--delta-t", type=int, default=None, help="override the horizon in minutes")
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.delta_t:
        cfg["horizon"]["delta_t_minutes"] = args.delta_t
    if args.command == "prepare":
        prepare(cfg)
    elif args.command == "baselines":
        from baselines import run_baselines
        run_baselines(cfg)


if __name__ == "__main__":
    main()