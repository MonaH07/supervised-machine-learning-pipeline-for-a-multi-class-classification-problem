# Multi-Class Classification Pipeline — XGBoost

A modular **Python & XGBoost** supervised machine learning pipeline developed for **SENG 264 — Machine Learning** at Ankara Bilim University. The project preprocesses a synthetic tabular dataset (`2,250 × 4` features, 3 classes: `0`, `1`, `2`), resolves hidden data-quality issues, and serializes a portable **XGBoost (`.ubj`)** model paired with a metadata contract for reproducible inference.

## Key Features

- Modular pipeline split into `preprocess.py` and `train.py` (with standalone `predict.py` inference)
- Handles raw data-quality challenges discovered during EDA: `[list exact issues you fixed]`
- Native **XGBoost (`model.ubj`)** binary serialization paired with `model_metadata.json` (`framework` & `model_file` contract)
- Pinned environment (`Python 3.11`, `xgboost==2.1.4`, `scikit-learn==1.6.1`, `pandas==2.2.3`, `numpy==1.26.4`)

## Evaluation Results

Evaluated using the course composite metric: `0.5 × Accuracy + 0.5 × Macro F1-Score`.

| Metric | Validation Score |
| :--- | ---: |
| Accuracy | `[XX.XX%]` |
| Macro F1-Score | `[XX.XX%]` |
| **Composite Score** | **`[XX.XX%]`** |

## Repository Structure

| File | Purpose |
| :--- | :--- |
| `preprocess.py` | Cleans and transforms raw CSV input into model-ready features |
| `train.py` | Trains, validates, and exports the XGBoost classifier |
| `model.ubj` | Serialized XGBoost model artifact |
| `model_metadata.json` | Declares framework (`xgboost`) and model filename (`model.ubj`) |
| `requirements.txt` | Pinned package versions for reproducible execution |
| `X_train.csv` / `y_train.csv` | Synthetic training dataset (`2,250 × 4` features, labels `0–2`) |

## How to Run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python preprocess.py
python train.py
```

> **Note:** Built on a synthetic course dataset for educational and benchmark modeling purposes.
