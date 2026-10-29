# extrusion-twin

Uncertainty-aware digital twin for polymer extrusion: probabilistic film-thickness prediction with NGBoost (CSE 8673)



\## Setup

Python 3.11.x (tested). From the repo root:

&#x09;python -m venv .venv

&#x09;.venv\\Scripts\\activate

&#x09;python -m pip install -r requirements.txt



\## Data

Dataset: "Find a defect in the production extrusion line" by podsyp

URL: https://www.kaggle.com/datasets/podsyp/find-a-defect-in-the-production-extrusion-line

License: CC BY-NC-ND 4.0

The dataset is not included in this repository and is not redistributed. Download it from the link above and place it in data/. This project is for non-commercial academic use. All preprocessing (resampling and segmentation, regime labels, rolling features), models, forecasts and results here are the author's own work and are not endorsed by the dataset's author. Only aggregate result tables and figures are tracked in git; row-level predictions and replay files are kept private.

