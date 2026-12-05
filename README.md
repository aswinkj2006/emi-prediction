<p align="center">
  <img src="assets/readme/hero.svg" alt="EMIPredict AI — Loan Eligibility &amp; Max EMI Prediction" width="100%" />
</p>

<p align="center">
  <strong>End-to-end machine learning pipeline for EMI eligibility classification and maximum monthly EMI regression with MLflow tracking and a Streamlit + Plotly dashboard.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/XGBoost-MLflow-1890FF" alt="XGBoost & MLflow" />
  <img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/github/last-commit/aswinkj2006/emi-prediction" alt="Last Commit" />
</p>

---

## Overview

**EMIPredict AI** (`emi-prediction`) automates preprocessing, model training, experiment tracking, and interactive prediction for personal loan EMI assessment. It trains both classification models (EMI eligibility) and regression models (maximum affordable monthly EMI), logs runs to **MLflow**, and serves interactive predictions through a **Streamlit** and **Plotly** web interface.

## Features

- **Automated Pipeline Runner (`run_all.py`)**: Checks prerequisites and runs preprocessing, classification training, regression training, and app launch sequentially.
- **Data Preprocessing (`data_preprocessing.py`)**: Handles feature engineering, scaling, and class imbalance (`imbalanced-learn`).
- **Dual-Task Modeling (`train_classification.py`, `train_regression.py`)**: Trains `scikit-learn` and `XGBoost` models, serializes artifacts with `joblib`, and logs metrics to `mlflow`.
- **Interactive Dashboard (`app.py`)**: Streamlit UI with Plotly charts for real-time EMI eligibility and amount predictions.

## Tech Stack

| Layer | Technology |
|---|---|
| ML & Experiment Tracking | `scikit-learn`, `xgboost`, `imbalanced-learn`, `mlflow`, `joblib` |
| Data & Visualization | `pandas`, `numpy`, `plotly`, `seaborn`, `matplotlib` |
| Web UI | `streamlit` |

## Getting Started

```bash
git clone https://github.com/aswinkj2006/emi-prediction.git
cd emi-prediction
pip install -r requirements.txt
```

<!-- TODO: add dataset placement instructions or sample CSV source -->

Run the full pipeline or launch the app directly:

```bash
# Run full preprocessing + training + Streamlit pipeline
python3 run_all.py

# Or launch the Streamlit UI directly (once models are trained)
streamlit run app.py
```

## Project Structure

```text
├── assets/readme/            # README hero SVG
├── app.py                    # Streamlit + Plotly prediction dashboard
├── data_preprocessing.py     # Data cleaning & feature preparation
├── train_classification.py   # EMI eligibility classifier training
├── train_regression.py       # Max monthly EMI regressor training
├── run_all.py                # End-to-end pipeline orchestrator
└── requirements.txt          # Pinned Python dependencies
```

## License

This project is licensed under the [MIT License](LICENSE).

## Author

**Aswin K J** — [@aswinkj2006](https://github.com/aswinkj2006)
