# Visit with Us - Wellness Tourism Package Prediction (MLOps)

| Path | Purpose |
|---|---|
| data/tourism.csv | Registered dataset |
| model_building/data_register.py | Validates columns and prints a summary |
| model_building/prep.py | Cleans the data and creates train/test splits |
| model_building/train.py | Tunes XGBoost, logs to MLflow, saves the best model |
| deployment/app.py | Streamlit app |
| deployment/requirements.txt | App dependencies |
| requirements.txt | Pipeline dependencies |

The workflow in `.github/workflows/pipeline.yml` runs on every push to `main`.
