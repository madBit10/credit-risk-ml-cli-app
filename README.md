# Credit Risk ML CLI App

A machine learning CLI application that predicts whether a loan applicant will default. Random Forest with `class_weight='balanced'`, selected through 5-fold cross-validation against three alternative models. Optimised for **recall on defaulters** — in credit risk, a missed defaulter (false negative) costs more than a false alarm.

## Project Structure

```
credit_risks_ml_cli_app/
├── data/                          # Dataset and exploration notebook
├── src/
│   ├── main.py                    # CLI entry point (--train / --predict)
│   ├── config/                    # Configuration management
│   ├── data/                      # Loading and preprocessing
│   ├── models/
│   │   ├── train.py               # Random Forest training
│   │   ├── evaluate.py            # Metrics + confusion matrix
│   │   ├── cross_validation.py    # 4-model CV (LR, RF, XGB, NB)
│   │   ├── tune.py                # GridSearchCV hyper-parameter tuning
│   │   └── pipeline.py            # sklearn Pipeline (scaler + model)
│   ├── pipeline/
│   │   ├── training_pipeline.py
│   │   └── prediction_pipeline.py
│   └── utils/                     # Logger and artifact saving
├── artifacts/metrics/             # Saved metrics from training
├── tests/                         # Unit tests
├── requirements.txt
└── run_training.sh
```

## Dataset

- Source: Kaggle Credit Risk Dataset
- 32,581 rows × 12 columns
- Target: `loan_status` (0 = no default, 1 = default)
- Class balance: ≈ 78% non-default, 22% default

## Model

- **Algorithm:** Random Forest Classifier
- **Imbalance handling:** `class_weight='balanced'`
- **Pipeline:** `StandardScaler → RandomForestClassifier` wrapped in an sklearn `Pipeline` so prediction always replays the same preprocessing as training

## Results (held-out test set)

| Metric | Value |
|---|---|
| Accuracy | 88.48% |
| Recall (defaulters) | **77.39%** |
| Precision (defaulters) | 71.84% |
| F1 Score (defaulters) | 74.51% |

## Cross-Validation Comparison

Stratified 5-fold CV scored by **recall on the default class**:

| Model | Notes |
|---|---|
| Logistic Regression | Linear baseline |
| **Random Forest** | Selected — best recall + stable across folds |
| XGBoost | Strong but more sensitive to tuning |
| Gaussian Naive Bayes | Recall ≈ 35% — independence assumption fails on correlated financial features |

SVM was trialled on a separate branch but excluded from production due to training time.

## Setup

```bash
# 1. Clone
git clone https://github.com/madBit10/credit-risk-ml-cli-app.git
cd credit_risks_ml_cli_app

# 2. Virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add the dataset
# Place credit_risk_dataset.csv in the data/ folder.
```

## Usage

```bash
# Train
python3 -m src.main --train

# Run tests then train
bash run_training.sh

# Predict on new data
python3 -m src.main --predict data/sample_input.csv
```

## Key Design Decisions

- **`class_weight='balanced'` over SMOTE.** A/B tested on the [`smote`](../../tree/smote) branch. With this dataset's mild 78/22 imbalance, `class_weight` reached **77.39% recall** vs SMOTE's **75.41%**. SMOTE shines at extreme imbalance (≥ 90/10); here it adds noise without payoff.
- **sklearn `Pipeline`** wraps scaler + model together — eliminates the double-scaling bug that prediction code can quietly introduce when the scaler is applied separately.
- **Median imputation** for missing values — robust to financial outliers.
- **Scaler and feature columns saved as artifacts** — prediction-time inputs are aligned to training-time schema, including unseen categorical values.
- **Recall-prioritised CV scoring** — model selection objective matches the business cost asymmetry (FN ≫ FP for credit risk).

## Experiment Branches

| Branch | Purpose |
|---|---|
| [`smote`](../../tree/smote) | SMOTE vs class_weight A/B — class_weight won, kept as paper-trail |
| [`SVM-model`](../../tree/SVM-model) | SVM trial — excluded from production due to training cost |
| [`hyper-parameter-tuning`](../../tree/hyper-parameter-tuning) | GridSearchCV exploration |
| [`cross-validation`](../../tree/cross-validation) | Initial CV scaffolding |
| [`Naive-Bayes`](../../tree/Naive-Bayes) | Naive Bayes addition to CV |
| [`sklearn-pipeline`](../../tree/sklearn-pipeline) | Refactor to sklearn Pipeline |
