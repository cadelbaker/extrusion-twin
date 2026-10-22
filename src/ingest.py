import pandas as pd
import yaml


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def load_data(cfg):
    df = pd.read_csv(cfg["data"]["path"])
    tc = cfg["data"].get("time_col")
    if tc:
        df[tc] = pd.to_datetime(df[tc], format="%d.%m.%Y %H:%M")
        df = df.sort_values(tc).reset_index(drop=True)
    return df