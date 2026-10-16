---
name: ml-bakeoff-paused
description: "ML Multi-Model Bake-off (Project 3, feat/multi-model-bake-off) paused 2026-06-12 mid-Decision-#1 when user pivoted to the backend+DevOps project. Where to resume."
metadata: 
  node_type: memory
  type: project
  originSessionId: 7eaa5249-007c-4e6b-a79d-954b59a91517
---

# ML Multi-Model Bake-off — PAUSED (2026-06-12)

Project 3 (ecommerce_churn_ml), branch **`feat/multi-model-bake-off`**. Paused when the user pivoted to the new [[backend-devops-webhook-project]].

**State when paused:**
- XGBoost concept ✅ taught + locked (bagging-vs-boosting / variance-vs-bias split; XGB uses `scale_pos_weight` not `class_weight` for imbalance).
- `src/models/bakeoff.py` has imports staged (Pipeline, StandardScaler, cross_val_score, StratifiedKFold, RandomForestClassifier, XGBClassifier, GaussianNB, logger) — **no function body yet**. xgboost 2.1.4 confirmed installed.
- Harness design laid out: 4 steps — (1) dict of {name: estimator} for RF/XGB/NB, (2) StratifiedKFold splitter, (3) loop `cross_val_score(scoring="recall", cv=...)`, (4) report `.mean()` / `.std()` per model.
- **Resume point = Decision #1 (leakage trap):** why fitting StandardScaler once on all of X before `cross_val_score` leaks, and how wrapping each model in a `Pipeline(scaler, model)` fixes it (scaler re-fits inside each fold). Then Decision #2 = per-model imbalance handling (RF `class_weight='balanced'`, XGB `scale_pos_weight`, NB none), then he writes `run_bakeoff(X, y)`.
- Integration: `feature_engineer(df_clean, churn_window_days)` returns `X, y`; target column is `Churn`. Bake-off is a parallel eval/selection harness (does NOT touch the production training path / artifact saving).

**DBSCAN/Silhouette warm-up was completed** (answers given on request). XGBoost is concept #1 of the last 2 classical-ML topics; SHAP is the other.
