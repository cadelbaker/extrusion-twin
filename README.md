# extrusion-twin

Probabilistic film-thickness forecasting for a polymer extrusion digital twin (replay-based proof of concept) with NGBoost (CSE 8673)



\## Setup

Use Python 3.11 (tested). Python 3.12 or newer has no prebuilt wheels for some pinned packages and the install fails. From the repo root:



&#x20;       py -3.11 -m venv .venv

&#x20;       .venv\\Scripts\\activate

&#x20;       python -m pip install -r requirements.txt

&#x20;       python -m pytest -q



\## Data

Dataset: "Find a defect in the production extrusion line" by podsyp

URL: https://www.kaggle.com/datasets/podsyp/find-a-defect-in-the-production-extrusion-line

License: CC BY-NC-ND 4.0

The dataset is not included in this repository and is not redistributed. Download it from the link above and place extrusion.csv in data/. This project is for non-commercial academic use. All preprocessing (resampling and segmentation, regime labels, rolling features), models, forecasts and results here are the author's own work and are not endorsed by the dataset's author. Only aggregate result tables and figures are tracked in git; row-level predictions and replay files are kept private.



\## Pipeline

From the repo root with the venv active (validation side; the test set was evaluated once and test\_eval.py refuses to run a second time unless --force is given):



&#x20;       python src/cli.py prepare

&#x20;       python src/cli.py baselines

&#x20;       python src/baselines\_point.py

&#x20;       python src/baselines\_prob.py

&#x20;       python src/ngb\_final.py --seeds 5



ngb\_final.py needs artifacts/dt10/ngb\_best.json (the tuned NGBoost settings), which is tracked in git. Approximate run times on a laptop: baselines\_point 35 min, baselines\_prob 7 min, ngb\_final 55 min. A rebuild reproduces the baselines exactly and NGBoost to within about 0.2% CRPS (not bitwise identical).

