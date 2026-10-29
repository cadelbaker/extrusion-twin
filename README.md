# extrusion-twin

Uncertainty-aware digital twin for polymer extrusion: probabilistic film-thickness prediction with NGBoost (CSE 8673)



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

The dataset is not included in this repository and is not redistributed. Download it from the link above and place it in data/. This project is for non-commercial academic use. All preprocessing (resampling and segmentation, regime labels, rolling features), models, forecasts and results here are the author's own work and are not endorsed by the dataset's author. Only aggregate result tables and figures are tracked in git; row-level predictions and replay files are kept private.

