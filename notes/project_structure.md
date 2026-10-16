# Project Structure & Key Decisions

## Folder Structure
```
credit_risks_ml_cli_app/
├── data/
│   ├── credit_risk_dataset.csv   ← gitignored (download from Kaggle)
│   ├── exploration.ipynb         ← Day 2 EDA notebook
│   └── sample_input.csv          ← 4 sample people for prediction
├── src/
│   ├── main.py                   ← CLI entry (--train, --predict)
│   ├── config/config.yaml        ← all settings, paths, model params
│   ├── data/
│   │   ├── load_data.py          ← pd.read_csv wrapper with logging
│   │   └── preprocess.py         ← returns X, y, scaler
│   ├── models/
│   │   ├── train.py              ← returns model, X_test, y_test
│   │   └── evaluate.py           ← returns metrics dict
│   ├── pipeline/
│   │   ├── training_pipeline.py  ← orchestrates all training steps
│   │   └── prediction_pipeline.py ← loads artifacts, predicts
│   └── utils/
│       ├── logger.py             ← get_logger(__name__)
│       └── save_artifacts.py     ← saves model, scaler, features, metrics
├── artifacts/
│   ├── models/
│   │   ├── model.pkl             ← trained Random Forest (gitignored)
│   │   ├── scaler.pkl            ← fitted StandardScaler (gitignored)
│   │   └── features.json        ← training column names (gitignored)
│   ├── metrics/metrics.json      ← model results (on GitHub)
│   └── logs/training.log         ← gitignored
├── tests/
│   ├── test_data.py              ← tests load_data and preprocess
│   └── test_train.py             ← tests train and evaluate
├── .gitignore
├── README.md
├── requirements.txt              ← pandas, numpy, scikit-learn, pyyaml, pytest
└── run_training.sh               ← runs tests then trains

```

## CLI Commands
```bash
python3 -m src.main --train                              # train
python3 -m src.main --predict data/sample_input.csv     # predict
bash run_training.sh                                     # test + train
python3 -m pytest tests/ -v                             # tests only
```

## Preprocessing Steps (in order)
1. drop_duplicates().copy()
2. fillna(median) — loan_int_rate, person_emp_length
3. map Y/N → 1/0 — cb_person_default_on_file
4. LabelEncoder — loan_grade (ordered: A>B>C>D>E>F>G)
5. get_dummies drop_first=True — person_home_ownership, loan_intent
6. astype int — fix bool columns from get_dummies
7. drop target → X, y
8. StandardScaler fit_transform — numeric cols only

## Artifacts Saved During Training
- model.pkl — trained RandomForestClassifier
- scaler.pkl — fitted StandardScaler (reused in prediction)
- features.json — X.columns.tolist() (reindex prediction data)
- metrics.json — accuracy, classification_report, confusion_matrix

## Key Design Decisions
- class_weight='balanced' → handles 78/22 imbalance
- median imputation → robust to financial outliers
- save scaler → prediction uses same scaling as training
- save feature columns → handles missing one-hot categories in prediction
- recall prioritized over accuracy → missing defaulter = costly

## Model Results
- Accuracy: 88.4%
- Recall (defaulters): 77.2%
- Precision (defaulters): 72.0%
- F1 (defaulters): 74.4%
- Missed defaulters: 321 (vs 499 without balanced)

## Week 2 Plan
- Day 1: Logistic Regression
- Day 2: XGBoost
- Day 3: Cross Validation
- Day 4: Hyperparameter Tuning (GridSearchCV)
- Day 5: Sklearn Pipelines
- Day 6: Apply to credit risk project
- Day 7: Compare all models
