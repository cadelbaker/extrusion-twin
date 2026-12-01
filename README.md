# extrusion-twin

Probabilistic film-thickness forecasting for a polymer extrusion digital twin (a replay-based proof of concept) with NGBoost. Course project for CSE 8673, Mississippi State University.

Paper: *Probabilistic Film Thickness Forecasting for a Polymer Extrusion Digital Twin: A Replay-Based Proof of Concept*, Cade Baker, Department of Chemical Engineering.

A regime-gated NGBoost ensemble (Laplace output, separate steady and not-steady models, 5 seeds) forecasts film thickness 10 minutes ahead as 21 quantiles. It is compared with point baselines (persistence, setpoint, XGBoost) and probabilistic baselines (persistence and XGBoost with constant spread, persistence with empirical quantiles, LightGBM quantile regression) using CRPS, the Winkler score, coverage and width. Forecasts are replayed in an AWS prototype (S3, Lambda, IoT TwinMaker, Managed Grafana).

The tag `paper-submitted` marks the code used for the submitted paper. The tag `v1-frozen` marks the frozen models and settings before the single test-set evaluation.

## Project structure

```
extrusion-twin/
├── src/                   All implementation, training, testing and evaluation code
├── tests/                 Unit tests (pytest): metrics, pipeline, regimes, rolling features
├── aws/                   Lambda reader that serves replayed forecasts to IoT TwinMaker
├── artifacts/dt10/        ngb_best.json, the tuned NGBoost settings (models are not tracked)
├── outputs/               Numerical results (.csv, .txt)
│   ├── figs/              Validation figures, workflow diagram, NGBoost vs LightGBM, dashboards
│   ├── figs_test/         Test-set figures
│   └── figs_shap/         SHAP surrogate figures
├── data/                  Place extrusion.csv here (not tracked; see Data)
├── config.yaml            Main settings (10-minute horizon); config_dt*.yaml for the horizon sweep
├── freeze_manifest.json   SHA-256 hashes of the frozen models and settings
├── run_sweep.bat          Runs the 2, 30 and 60 minute horizon sweep
└── requirements.txt       Pinned dependencies
```

## Setup

Use Python 3.11 (tested). Python 3.12 or newer has no prebuilt wheels for some pinned packages and the install fails. From the repo root:

```
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest -q
```

## Data

Dataset: "Find a defect in the production extrusion line" by podsyp
URL: https://www.kaggle.com/datasets/podsyp/find-a-defect-in-the-production-extrusion-line
License: CC BY-NC-ND 4.0

The dataset is not included in this repository and is not redistributed. Download it from the link above and place `extrusion.csv` in `data/`. This project is for non-commercial academic use. All preprocessing (resampling and segmentation, regime labels, rolling features), models, forecasts and results here are the author's own work and are not endorsed by the dataset's author. Only aggregate result tables and figures are tracked in git; row-level predictions and replay files are kept private.

## Pipeline

From the repo root with the venv active. Validation side:

```
python src/cli.py prepare
python src/cli.py baselines
python src/baselines_point.py
python src/baselines_prob.py
python src/ngb_final.py --seeds 5
```

`ngb_final.py` needs `artifacts/dt10/ngb_best.json` (the tuned NGBoost settings), which is tracked in git. Approximate run times on a laptop: baselines_point 35 min, baselines_prob 7 min, ngb_final 55 min. A rebuild reproduces the baselines exactly and NGBoost to within about 0.2% CRPS (not bitwise identical).

Test side (the test set was evaluated once; `test_eval.py` refuses to run a second time unless `--force` is given):

```
python src/test_eval.py
python src/test_baselines.py
python src/test_paired.py
```

## Where the paper's results come from

| Paper result | Script(s) | Split |
| --- | --- | --- |
| Main test results and paired bootstrap intervals | `test_eval.py`, `test_baselines.py`, `test_paired.py` | test |
| Forecast bands figure | `figures_test.py`, then `figures_test2.py` | test |
| Calibration by regime and recipe | `calib_recipe.py` | test |
| Horizon sweep (2, 10, 30, 60 min) | `run_sweep.bat`, `sweep_table.py`, `figures.py` | validation |
| CRPS by regime and quantile reliability figures | `figures.py` | validation |
| Clipping and ensemble-size ablation | `ablation_val.py`, `clip_bootstrap.py` | validation |
| Output distribution families | `families.py` | validation |
| SHAP surrogates and figure | `shap_surrogate.py`, `figures_shap_col.py` | validation |
| Replay files for the digital twin | `test_eval.py` (test), `export_replay.py` (validation); Lambda reader in `aws/` | test, validation |
| Checks: metrics, leakage, spot check | `check_metric.py`, `audit_leakage.py`, `spot_check.py`, `tests/` | |
| Software and hardware used | `env_report.py` (output in `outputs/env_report.txt`) | |

Figures are saved as PNG (and PDF for LaTeX) in `outputs/figs*`. Two paper figures were drawn outside this pipeline and are included as files only: the workflow diagram (`outputs/figs/framework_pipeline.png`) and the NGBoost versus LightGBM comparison by regime (`outputs/figs/ngb_vs_lgbm.png`), which plots test-set results.

## License

Code: see `LICENSE`. The dataset keeps its own CC BY-NC-ND 4.0 license.
