# ML Concepts — Interview Reference Guide

---

## Week 1 — Foundations

### 1. The 5 EDA Questions

```
1. What do I have?         df.shape, df.info(), df.describe()
2. Is it clean?            df.isnull().sum(), df.duplicated().sum()
3. What does it look like? df['col'].value_counts()
4. Are there patterns?     df.corr(), sns.heatmap()
5. What needs fixing?      Build a fix list → becomes preprocess.py
```

---

### 2. Median vs Mean for Imputation

**Question: Why median and not mean for missing values?**

Mean is pulled towards outliers. Financial data has extreme values (very rich/poor people).

```
Salaries: 20k, 22k, 25k, 23k, 500k (CEO outlier)
Mean   = 118k  ← unrealistic, pulled by outlier
Median = 23k   ← realistic, middle value, ignores outlier
```

**Interview answer:**
"I used median imputation because financial datasets contain outliers — very high
incomes or loan amounts. Mean is pulled towards these extremes giving an unrealistic
fill value. Median picks the middle value which is unaffected by outliers and more
representative of typical borrowers."

---

### 3. Label Encoding vs One Hot Encoding

**Label Encoding:** A=0, B=1, C=2
Use when natural order exists.
```
loan_grade: A > B > C > D > E > F > G  ← order matters
```

**One Hot Encoding:** Creates binary column per category.
Use when no order exists.
```
person_home_ownership: RENT, OWN, MORTGAGE, OTHER  ← no order
→ creates: _OWN, _MORTGAGE, _OTHER (drop first = RENT implied)
```

**drop_first=True:** Drops one category because it's implied when all others are 0.
Prevents redundancy and multicollinearity.

---

### 4. Feature Scaling (StandardScaler)

**Formula:** scaled = (value - mean) / std
**Result:** mean = 0, std = 1

Without scaling:
```
person_income  = 50,000
loan_int_rate  = 12.5
```
Model thinks income is 4000x more important — just because the number is bigger.

With scaling:
```
person_income  → 0.23
loan_int_rate  → -0.45
```
Model judges by actual importance, not magnitude.

**When required:**
- Logistic Regression ✅
- SVM ✅
- KNN ✅
- Neural Networks ✅
- Random Forest ❌ (not required but good practice)

**Never scale one-hot encoded columns** — they are already 0 or 1.

---

### 5. Train/Test Split

**Why:** If we test on training data, model just memorizes. Test set simulates real world.

```
80% train → model learns from this
20% test  → model evaluated on unseen data
```

**random_state=42:** Same split every run → reproducible results.

**Alternatives:**
- Cross Validation: split into 5 parts, train 5 times → more reliable
- Train/Val/Test: 60/20/20 → when tuning hyperparameters

---

### 6. Random Forest

Ensemble of Decision Trees. Each tree votes, majority wins.

```
n_estimators=100  → 100 decision trees
max_depth=5       → each tree asks max 5 questions
```

**Why max_depth matters:**
```
Too deep   → memorizes training data → overfitting
Too shallow → learns nothing → underfitting
5 is a safe starting point
```

**Pros:** handles mixed types, robust to outliers, provides feature importance
**Cons:** less interpretable, slower than logistic regression

---

### 7. class_weight='balanced'

Handles class imbalance by making the model pay more attention to minority class.

```
Dataset: 78% no default, 22% default

Without balanced: model leans towards "no default" — sees it more often
With balanced:    model penalized more when it misses a defaulter
```

Internally, sklearn assigns higher weight to minority class:
```
weight = total_samples / (n_classes * samples_in_class)

Class 0 weight = 32416 / (2 * 25327) = 0.64
Class 1 weight = 32416 / (2 * 7089)  = 2.28  ← defaulters weighted more
```

**Interview answer:**
"The dataset had 78% non-defaults vs 22% defaults. Without handling this, the model
learns to always predict no default and achieves 78% accuracy while being useless.
class_weight='balanced' assigns higher penalty for misclassifying the minority class,
forcing the model to pay more attention to defaulters."

---

### 8. Recall vs Accuracy vs Precision vs F1

**Accuracy:** % of all predictions that were correct.
Problem: misleading for imbalanced data.

**Precision:** When model says "default", how often is it right?
```
High precision = few false alarms
```

**Recall:** Out of all actual defaulters, how many did we catch?
```
High recall = catches more real defaulters
```

**F1-Score:** Balance of precision and recall.
```
F1 = 2 * (precision * recall) / (precision + recall)
```

**Why recall matters more in credit risk:**
```
Missing a defaulter = bank gives loan = person can't pay = bank loses money
False alarm         = good customer rejected = bank loses business opportunity

Missing a defaulter is far more costly → prioritize recall
```

**Our results:**
```
Original model:  recall = 65%  (missed 499 defaulters)
Balanced model:  recall = 77%  (missed 321 defaulters)  ← we chose this
```

**Interview answer:**
"I prioritized recall over accuracy because in credit risk, missing a defaulter
is more costly than a false alarm. The balanced model catches 77% of defaulters
vs 65% in the original, at a slight cost to overall accuracy (88% vs 91%)."

---

### 9. Confusion Matrix

```
                Predicted NO    Predicted YES
Actual NO   →   True Negative   False Positive
Actual YES  →   False Negative  True Positive
```

Our balanced model:
```
True Negatives  = 4,643  (correctly said no default)
False Positives =   430  (wrongly flagged as default)
False Negatives =   321  (missed actual defaulters) ← most costly
True Positives  = 1,090  (correctly caught defaulters)
```

---

### 10. Why We Save the Scaler

Model was trained on scaled data. Prediction must use EXACT same scaling.

```
Training:   scaler.fit_transform(X)  → learns mean=60000, std=30000
            save scaler.pkl

Prediction: load scaler.pkl          → restores mean=60000, std=30000
            scaler.transform(input)  → applies SAME scaling
```

**Interview answer:**
"The scaler learns mean and standard deviation from training data. During prediction,
we must apply the exact same transformation. If we fit a new scaler on prediction
data, it learns different parameters and produces incompatible values. So we save
the fitted scaler as an artifact and reuse it."

---

### 11. Correlation

Measures linear relationship between two columns. Range: -1 to 1.

```
 1.0 = as one goes up, other goes up
-1.0 = as one goes up, other goes down
 0.0 = no relationship
```

**When to drop columns:**
```
> 0.90 → definitely drop one
0.75-0.90 → consider dropping
< 0.75 → keep both
```

Our strongest predictors:
```
loan_percent_income vs loan_status = 0.38
loan_int_rate       vs loan_status = 0.34
```

---

### 12. Logging vs Print

```
print()  → disappears, no record kept
logger.info()  → saved to file + terminal, has timestamp + module name
```

Levels: DEBUG → INFO → WARNING → ERROR → CRITICAL

```python
logger = logging.getLogger(__name__)
# __name__ = module name → identifies which file logged the message
```

---

### 13. Pickle & JSON

```python
# Save
pickle.dump(object, f)   # binary objects (model, scaler)
json.dump(dict, f)       # human readable (metrics)

# Load
pickle.load(f)           # restore binary object
json.load(f)             # restore dictionary
```

```
wb = write binary   rb = read binary
w  = write text     r  = read text
```

---

### 14. Python Functions — Key Concepts

```python
def function_name(param: type) -> return_type:
    """Docstring explains what it does."""
    return result
```

- Parameters pass data IN
- Return sends data OUT
- __name__ = current module name (use for loggers)
- Type hints = professional code clarity
- Multiple returns: return X, y, scaler → unpack as X, y, scaler = func()

---

### 15. File System & Paths

```
.   = current folder
..  = go one folder up

Relative path: ../artifacts/models/model.pkl
Absolute path: /Users/vrushan/.../artifacts/models/model.pkl
```

Use relative paths → works on any machine.

---

## Week 2 Day 1 — Logistic Regression

### What is Logistic Regression?
Classification algorithm (despite the name). Outputs probability between 0 and 1.

```
probability > 0.5 → predict class 1 (default)
probability < 0.5 → predict class 0 (no default)
```

Uses Sigmoid function to squash any value to 0-1:
```
sigmoid(x) = 1 / (1 + e^-x)
```

### Code
```python
from sklearn.linear_model import LogisticRegression

log_model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
log_model.fit(X_train, y_train)
```

**max_iter=1000:** LR uses iterative algorithm to find best weights. Default 100 sometimes not enough. 1000 gives more time to converge.

### Results on Credit Risk Dataset
```
Accuracy:  79.5%
Recall (defaulters): 78%
Precision (defaulters): 52%
F1 (defaulters): 62%
Missed defaulters: 306
```

### LR vs Random Forest

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Accuracy | 79.5% | 88.4% |
| Recall | 78% | 77% |
| Precision | 52% | 72% |
| F1 | 62% | 74% |
| Missed defaulters | 306 | 321 |

### Feature Coefficients
```python
coefficients = pd.DataFrame({
    'feature': X_train.columns,
    'coefficient': log_model.coef_[0]
}).sort_values('coefficient', ascending=False)
```

Top results:
```
loan_percent_income    = +1.35  ← strongest default predictor
loan_grade             = +0.92
person_home_ownership_OWN = -1.56  ← strongest safety predictor
loan_intent_VENTURE    = -1.10
```

### When to Use Logistic Regression
- Baseline model for any classification project
- When interpretability is required (banks, regulators)
- Simple, linear problems

### Interview Q&A

**Q1. What does Logistic Regression output?**
Probability between 0 and 1.
```
Step 1: z = weighted sum of features
Step 2: probability = sigmoid(z) = 1 / (1 + e^-z)
Step 3: probability > 0.5 → class 1, else class 0
```

**Q2. What is Sigmoid?**
```
sigmoid(z) = 1 / (1 + e^-z)
Squashes any value → between 0 and 1
sigmoid(-10) ≈ 0, sigmoid(0) = 0.5, sigmoid(10) ≈ 1
```

**Q3. Why called "Regression"?**
Built on top of Linear Regression. Internally calculates weighted sum (regression) then wraps in Sigmoid. Name stuck historically.

**Q4. Why RF over LR despite LR having slightly better recall?**
RF: 88.4% accuracy, 72% precision, 430 false alarms
LR: 79.5% accuracy, 52% precision, 1,024 false alarms
RF creates far fewer false alarms → fewer good customers wrongly rejected → better for business.

**Q5. When would a bank prefer LR?**
RF is a black box — 100 trees voted, can't explain exactly why.
LR has coefficients — can explain every rejection to customer and regulator.
Banks/regulators require explainable decisions → prefer LR despite lower accuracy.

**Q6. Why LR needs scaling but RF doesn't?**
LR: calculates weighted sum → large values dominate → needs scaling for fair comparison.
RF: uses threshold comparisons (is value > X?) → only cares about order not magnitude.

**Interview Answer:**
"Logistic Regression outputs a probability using the Sigmoid function. It's interpretable — each feature has a coefficient showing its exact impact on the prediction. Banks often prefer it because regulators require explainable decisions. However it assumes linear relationships, so it underperforms Random Forest on complex patterns like credit risk."

---

## Week 2 Day 2 — XGBoost

### What is XGBoost?
eXtreme Gradient Boosting. Industry favourite for tabular/structured data.

### Bagging vs Boosting

**Bagging (Random Forest):**
```
100 trees built INDEPENDENTLY in parallel
Each tree votes → majority wins
Trees don't know what others learned
```

**Boosting (XGBoost):**
```
Trees built SEQUENTIALLY
Each tree learns from mistakes of previous tree
Tree 1 → finds errors
Tree 2 → fixes Tree 1's errors
Tree 3 → fixes Tree 2's errors
Final = sum of all trees
```

### Code
```python
from xgboost import XGBClassifier

xgb_model = XGBClassifier(
    n_estimators=100,       # 100 sequential trees
    max_depth=5,            # each tree asks max 5 questions
    learning_rate=0.1,      # how much each tree corrects previous
    scale_pos_weight=3,     # handles class imbalance (like class_weight='balanced')
    random_state=42,
    eval_metric='logloss'
)
xgb_model.fit(X_train, y_train)
```

**scale_pos_weight = non-defaulters / defaulters = 25327/7089 ≈ 3**

**learning_rate=0.1:** How big each correction step is.
```
High LR → big steps → fast but may overshoot
Low LR  → small steps → slow but more precise
0.1 is a safe default
```

### Results on Credit Risk Dataset
```
Accuracy:  92.4%
Recall (defaulters): 77%
Precision (defaulters): 86%
F1 (defaulters): 81%
False alarms: 173
Missed defaulters: 322
```

### Full Model Comparison

| Metric | Logistic Regression | Random Forest | XGBoost |
|---|---|---|---|
| Accuracy | 79.5% | 88.4% | 92.4% |
| Recall | 78% | 77% | 77% |
| Precision | 52% | 72% | 86% |
| F1 | 62% | 74% | 81% |
| False alarms | 1,024 | 430 | 173 |
| Missed defaulters | 306 | 321 | 322 |

### Interview Q&A

**Q1. Bagging vs Boosting?**
```
Bagging (RF):    100 trees independently → vote → majority wins
Boosting (XGB):  trees sequentially → each fixes previous mistakes → sum up
```

**Q2. learning_rate=0.1?**
Controls how big each correction step is. High LR = fast but may overshoot. Low LR = slow but precise. 0.1 is a balanced safe default.

**Q3. scale_pos_weight=3?**
XGBoost's version of class_weight='balanced'. Calculated as non-defaulters / defaulters = 25,327 / 7,089 ≈ 3. Tells model each defaulter is 3x more important.

**Q4. Why XGB beats RF?**
Sequential error correction — each tree specifically targets remaining mistakes. RF trees are independent so some patterns never get corrected.

**Q5. Which model to deploy?**
XGBoost — best accuracy (92.4%), best precision (86%), fewest false alarms (173). Keep LR as secondary for regulatory explainability.

**Q6. Similar recall across all models — what does it mean?**
Data is the bottleneck, not model complexity. Some defaults caused by unpredictable life events not in dataset. Real difference between models is precision, not recall.

**Interview Answer:**
"XGBoost uses boosting — trees are built sequentially where each tree corrects the mistakes of the previous one. On our credit risk dataset, XGBoost achieved 92.4% accuracy and 86% precision — reducing false alarms from 430 to 173 compared to Random Forest, meaning fewer good customers are wrongly rejected."

---

## Week 2 Day 3 — Cross Validation

### What is Cross Validation?
Splits data into k folds, trains k times, each time testing on a different fold. Final score = average of all k scores.

```
K-Fold (k=5):
Fold 1: [TEST] [train] [train] [train] [train]  → score 1
Fold 2: [train] [TEST] [train] [train] [train]  → score 2
...
Final = mean of 5 scores ± std dev
```

More reliable than a single train/test split — every sample gets tested exactly once.

### KFold vs StratifiedKFold
```
KFold:           random splits → some folds may have very few defaulters
StratifiedKFold: preserves class ratio in every fold (78% / 22% guaranteed)
```
Always use StratifiedKFold on imbalanced datasets.

### Code
```python
from sklearn.model_selection import cross_val_score, StratifiedKFold

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv, scoring='recall')
print(scores.mean(), scores.std())
```

### CV Results on Credit Risk Dataset (Recall)
| Model | Mean Recall | Std Dev |
|---|---|---|
| Logistic Regression | 78.04% | ±0.66% |
| Random Forest | 77.22% | ±1.14% |
| XGBoost | 77.20% | ±1.44% |

### Key Insights
- Recall is ~77% across ALL models → data ceiling, not model limitation
- LR most stable (lowest std) — consistent across folds
- XGBoost most variable (highest std) — sensitive to which data it sees

### mean vs std
```
scores = [0.77, 0.79, 0.76, 0.78, 0.80]
mean = 0.78   ← actual performance
std  = 0.015  ← stability (small = consistent, large = fragile)
```

### Interview Answer
"I used 5-fold StratifiedKFold cross validation to validate all 3 models. Results confirmed recall is consistent at ~77% across all models — this is a data ceiling, not a model limitation. Logistic Regression was most stable at ±0.66% std, while XGBoost showed more variance at ±1.44%."

---

## Week 2 Day 4 — Hyperparameter Tuning (GridSearchCV)

### What is Hyperparameter Tuning?
Finding the best model settings automatically instead of guessing.

### How GridSearchCV Works
```
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7],
    'min_samples_split': [2, 5, 10]
}
→ tries all 27 combinations × 5 folds = 135 training runs
→ picks combination with best CV score
```

Uses full dataset (100% via CV rotations) — not just 80/20 split.

### Key Parameters
```python
GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=cv,              # StratifiedKFold
    scoring='recall',   # optimize for recall
    n_jobs=-1,          # use all CPU cores
    verbose=1           # show progress
)
grid_search.fit(X, y)
grid_search.best_params_     # best combination found
grid_search.best_score_      # best CV score
grid_search.best_estimator_  # best trained model
```

### Results on Credit Risk Dataset
```
Before tuning: n_estimators=100, max_depth=5, min_samples_split=2 (default)
  CV Recall:   77.22%

After tuning:  n_estimators=50, max_depth=5, min_samples_split=10
  CV Recall:   77.46%  (+0.24%)
```

### GridSearchCV vs RandomizedSearchCV
```
GridSearchCV:       tries ALL combinations → exhaustive → slower
RandomizedSearchCV: tries random sample → faster → good for large grids
```

### Interview Answer
"I used GridSearchCV with StratifiedKFold to tune Random Forest hyperparameters. It tested all 27 combinations across 5 folds (135 runs total) and found max_depth=5, min_samples_split=10, n_estimators=50 with 77.46% CV recall. GridSearchCV is more reliable than single split evaluation because it tests on 100% of the data."

---

## Week 3 Day 5 — Sklearn Pipelines

### What is a Pipeline?
Chains preprocessing + model into one object. One `.fit()` call runs all steps in order.

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(...))
])
pipeline.fit(X_train, y_train)   # scales then trains
pipeline.predict(X_test)         # scales then predicts automatically
```

### Why Use a Pipeline?
```
Without pipeline:
  scaler.fit_transform(X_train) → train model → save model + scaler separately
  predict: load model + load scaler → manually scale → predict

With pipeline:
  pipeline.fit(X_train, y_train) → done
  predict: pipeline.predict(X) → done (scaling happens automatically)
```

### Key Benefits
- **Prevents data leakage** — scaler fits only on training data, not test data
- **One object to save** — no more separate model.pkl + scaler.pkl
- **Cleaner prediction** — can't accidentally forget to scale

### Data Leakage
When test data "leaks" into training.
```
Wrong: scaler.fit_transform(X)        → learns mean/std from ALL data including test
Right: pipeline.fit(X_train, y_train) → scaler only sees training data
```

### Interview Q&A

**Q: What is data leakage?**
"When information from test/future data leaks into model training. For example, fitting a scaler on the full dataset means the scaler has seen test data statistics — the test is no longer truly unseen. Pipeline prevents this by fitting the scaler only on X_train."

**Q: Why is Pipeline better than manual scaling?**
"Manual scaling has two problems: you must remember to scale at prediction time, and you risk fitting the scaler on test data. Pipeline makes scaling automatic and guarantees the same transformation is always applied."

**Q: What happens inside pipeline.predict()?**
"It applies each step in order. First StandardScaler transforms the input using the mean/std learned during training. Then the model predicts on the scaled data. Both steps happen automatically in one call."

**Interview Answer:**
"A Pipeline bundles preprocessing and modeling steps into a single object. It prevents data leakage by ensuring transformations are fit only on training data. It also simplifies deployment — you ship one object instead of separate model and scaler, so prediction can never accidentally skip the scaling step."

---

## Week 4 Day 6 — Regression (Linear Regression, MAE, RMSE, R²)

### Classification vs Regression
```
Classification → predicts a category   (will this person default? Yes/No)
Regression     → predicts a number     (how much will this person borrow? $5,000? $20,000?)
```

### Linear Regression
Finds the best straight line through the data.
```
loan_amount = (w1 × income) + (w2 × loan_grade) + ... + bias
```
Learns weights (w1, w2...) that minimize prediction error.
No hyperparameters to tune — just fits the line.

### Regression Metrics

**MAE — Mean Absolute Error**
Average of how far off predictions are.
```
Predicted $10,000. Actual $12,000. Error = $2,000.
MAE = average of all errors
```
Simple and interpretable. "On average, off by $X."

**RMSE — Root Mean Squared Error**
Same as MAE but squares errors first — punishes big mistakes harder.
```
Error of $1,000  → squared = 1,000,000
Error of $10,000 → squared = 100,000,000  ← punished much more
Then square root to bring back to dollars.
```
Use RMSE when big errors are especially costly.

**R² — R-Squared**
How much better your model is vs just guessing the mean every time.
```
R² = 1.0  → perfect
R² = 0.8  → explains 80% of why values vary
R² = 0.0  → no better than guessing the mean
R² < 0    → worse than guessing the mean
```

### Results on Loan Amount Dataset
```
MAE:  $2,846  — off by $2,846 on average
RMSE: $4,041  — big errors penalized
R²:    0.598  — explains 59.8% of loan amount variation
```

### Interview Q&A

**Q: What is the difference between classification and regression?**
"Classification predicts a discrete category — default or not default. Regression predicts a continuous number — how much someone will borrow. The metrics are completely different: classification uses accuracy/recall/precision, regression uses MAE, RMSE, and R²."

**Q: What is MAE vs RMSE — when would you use each?**
"MAE is the average absolute error — easy to interpret, treats all errors equally. RMSE squares errors first so it penalizes large mistakes more heavily. I'd use RMSE when big prediction errors are costly — like predicting loan amounts where a $20,000 error is far worse than a $2,000 error."

**Q: What does R² of 0.6 mean?**
"It means the model explains 60% of the variation in loan amounts. The remaining 40% is driven by factors not in the dataset — like spending habits or employment stability."

**Q: Why does Linear Regression need feature scaling but Random Forest doesn't?**
"Linear Regression calculates a weighted sum of features. If income is 50,000 and loan_grade is 3, the model assumes income is more important just because its magnitude is larger. StandardScaler brings all features to the same scale. Random Forest uses threshold comparisons so magnitude doesn't affect it."

---

## Week 4 Day 7 — Ridge and Lasso Regression

### The Problem with Linear Regression
Linear Regression can assign very large weights to some features — over-relying on them. This causes overfitting and fragile predictions on new data.

### Ridge Regression
Adds a penalty for large weights. Forces model to keep all weights small and spread across features.
```
Linear Regression: minimize error only
Ridge:             minimize error + penalty for large weights (keeps all features)
```
No feature is removed — everyone stays in the game but nobody dominates.

### Lasso Regression
Same idea but can shrink weights all the way to **zero** — removes useless features entirely.
```
Lasso: minimize error + penalty that can zero out weights (removes weak features)
```
Effectively does automatic feature selection.

### Alpha — The Strictness Knob
```
alpha = 0    → same as Linear Regression (no penalty)
alpha = 0.1  → mild penalty
alpha = 10   → heavy penalty → Ridge keeps all but tiny, Lasso zeros out many
```

### Code
```python
from sklearn.linear_model import Ridge, Lasso
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge(alpha=10))
]).fit(X_train, y_train)

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(alpha=10))
]).fit(X_train, y_train)
```

### Results on Loan Amount Dataset
```
Model              MAE      RMSE     R²
Linear Regression  $2,846   $4,041   0.5982
Ridge              $2,847   $4,042   0.5982
Lasso              $2,849   $4,044   0.5977
```
All three virtually identical — regularization wasn't the bottleneck. Data quality (outliers) was.

### Interview Q&A

**Q: What is the difference between Ridge and Lasso?**
"Both are regularized versions of Linear Regression that add a penalty for large weights. Ridge shrinks all coefficients towards zero but keeps them all — no feature is fully removed. Lasso can shrink coefficients to exactly zero, effectively performing automatic feature selection. Use Lasso when you suspect many features are irrelevant."

**Q: What is alpha in Ridge/Lasso?**
"Alpha controls the strength of the regularization penalty. Alpha=0 means no penalty — same as Linear Regression. Higher alpha means stronger penalty, forcing smaller weights. It's a hyperparameter you tune with cross validation."

**Q: When would you choose Ridge over Lasso?**
"Ridge when all features are likely relevant — it keeps them all but reduces their impact. Lasso when you suspect many features are noise — it zeros them out and gives a simpler model. In practice, Elastic Net combines both."

**Q: Your Ridge and Lasso gave same results as Linear Regression — why?**
"Because regularization only helps when overfitting is the problem. In our dataset, the bottleneck was data quality — outliers like emp_length=123 years causing numerical instability. All three models hit the same ceiling at R²=0.598. The fix is feature engineering and outlier removal, not regularization."

**Q: What is overfitting?**
"When a model learns the training data too well — including noise — and performs poorly on new data. Signs: high training score, low test score. Fixes: Ridge/Lasso regularization, more data, simpler model, feature selection."

---

## Month 2 Week 1 — Overfitting, Underfitting, Bias-Variance Tradeoff

### Overfitting

**Layman:** A student who memorizes last year's exam paper. Scores 100% on practice. Fails on slightly different questions. Memorized answers, not concepts.

**Technical:** Model is too complex for the data. It has enough capacity to memorize every training data point — including noise and random quirks that don't represent the real world. Result: high training accuracy, low test accuracy.

---

#### 1. Why Complexity Causes Memorization

```
Person 1: income=50k, age=25, loan_grade=A → no default
Person 2: income=50k, age=25, loan_grade=A → default
```
Same features, opposite outcomes. Real data has this.

Simple model → finds general pattern that works for most cases
Complex model → creates a unique rule for every single row → memorizes contradictions

**In a Decision Tree:**
```
max_depth=3  → asks 3 questions → finds general patterns
max_depth=50 → creates unique path for every row → 100% train accuracy → useless on new data
```

---

#### 2. How Regularization Stops Overfitting

Without regularization, model free to make weights huge:
```
loan_amount = 999 × income + (-888 × age) + 777 × loan_grade
```
Huge weights = over-relying on specific features = memorizing.

**Ridge:**
```
Minimize: prediction error + λ × (sum of squared weights)
Two goals: be accurate + keep weights small → they fight → model generalizes
```

**Lasso:**
```
Minimize: prediction error + λ × (sum of absolute weights)
Some weights pushed to exactly 0 → features removed → simpler model
```

**Dropout (Neural Networks):**
```
Randomly switch off 20% of neurons each pass
→ can't rely on any one neuron → learns distributed patterns → less memorization
```

Key idea: make the model's life harder during training so it can't take shortcuts.

---

#### 3. How to Detect Overfitting

**Method 1 — Train vs Test gap:**
```
Training = 99%, Test = 72% → gap = 27% → overfitting
Training = 88%, Test = 86% → gap = 2%  → healthy ✅
```

**Method 2 — Learning Curves:**
```
Overfitting:           training stays high, test stays low, big gap doesn't close
Healthy model:         training comes down slightly, test comes up, lines converge
```

**Method 3 — Cross Validation:**
```
CV score = 72%, Training score = 99% → performs badly on unseen folds → overfitting
```

---

#### 4. Real Example — max_depth on Credit Risk Dataset

```
max_depth   Train Accuracy   Test Accuracy   Gap
─────────────────────────────────────────────────
2           72%              71%             1%   ← underfitting
5           91%              88%             3%   ← healthy ✅
10          98%              85%             13%  ← slight overfit
None        100%             82%             18%  ← heavy overfit
```

This is why we set max_depth=5 in Project 1 — sweet spot between learning and memorizing.

---

#### Causes of Overfitting

| Cause | Example |
|---|---|
| Model too complex | Decision tree depth=100 |
| Too little data | 50 rows, 20 features |
| Too many features | Noise features confuse model |
| Training too long | NN trained 1000 epochs on small data |

#### Fixes for Overfitting
- Reduce model complexity (lower max_depth)
- Get more data
- Remove noisy features
- Regularization (Ridge, Lasso, Dropout)

#### Interview Answer
"Overfitting happens when the model is too complex relative to the data — it memorizes training examples including noise, so it performs well on training data but poorly on new data. I detect it by comparing training vs test accuracy — a large gap indicates overfitting. Fixes include reducing model complexity, regularization, and cross validation."

---

### Underfitting

**Layman:** A student who didn't study at all. Fails everything — practice AND real exam.

**Technical:** Model is too simple to capture patterns in the data. Performs badly on BOTH training and test data.

```
Overfitting:   train = 99%,  test = 72%  ← big gap
Underfitting:  train = 72%,  test = 71%  ← no gap, both bad
```

#### Causes of Underfitting

| Cause | Example |
|---|---|
| Model too simple | Linear Regression on complex non-linear data |
| max_depth too low | Decision tree only asks 2 questions |
| Too few features | Only 1-2 columns used |
| Too much regularization | alpha=10000 → weights zeroed out → predicts mean every time |
| Too little training | Stopped before model could learn |

**Important — too much regularization causes underfitting:**
```
alpha=0      → no penalty → can overfit
alpha=0.1    → mild penalty → good balance ✅
alpha=10000  → extreme penalty → all weights → 0 → underfitting
```

#### Fixes for Underfitting
- Increase model complexity (more depth, more trees)
- Add more features
- Reduce regularization (lower alpha)
- Train longer
- Feature engineering — create better features

#### Detection
```
Training = 72%, Test = 71% → both bad, no gap → underfitting
Model hasn't even learned training data properly
```

#### The Sweet Spot — Generalization
The point between underfitting and overfitting where the model is neither too simple nor too complex. Performs well on both training AND unseen data. This is what we always aim for.

```
Underfitting ←————————— Sweet Spot ——————————→ Overfitting
too simple                generalized              too complex
high bias                 low bias + low variance  high variance
```

---

### Bias-Variance Tradeoff

**Bias — Layman:**
How wrong your model is on average. Like an archer whose arrows always land far from the bullseye but clustered together — consistently wrong.

**Bias — Technical:**
Error from wrong assumptions. Too-simple model assumes world is simpler than it is → misses patterns consistently → underfitting.

**Variance — Layman:**
How unstable your model is. Like an archer whose arrows scatter all over — inconsistent and unpredictable.

**Variance — Technical:**
How much predictions change with different training data. Too-complex model learns noise → changes drastically with different datasets → overfitting.

```
Simple model   → High Bias,  Low Variance  → consistent but wrong
Complex model  → Low Bias,   High Variance → right sometimes, unstable
Sweet spot     → Low Bias,   Low Variance  → right AND stable ✅
```

**Real example — Credit Risk Dataset:**
```
max_depth   Train    Test     Bias      Variance
────────────────────────────────────────────────
2           72%      71%      High      Low      ← underfitting
5           91%      88%      Low       Low      ← sweet spot ✅
None        100%     82%      Low       High     ← overfitting
```

---

### Model Selection — Which Model to Deploy

**The real ML engineer workflow:**
```
Step 1: Train multiple models
Step 2: Compare accuracy, recall, precision, F1
Step 3: Check stability — CV std dev
Step 4: Consider business impact — false alarms, missed cases
Step 5: Consider production constraints — speed, memory, explainability
Step 6: Make a decision with justification
Step 7: Monitor after deployment — drift detection
```

**Credit Risk — Full Comparison:**
```
Model               Accuracy  Recall  False Alarms  CV Std
──────────────────────────────────────────────────────────
Logistic Regression  79.5%    78%     1,024         ±0.66%
Random Forest        88.4%    77%     430           ±1.14%
XGBoost              92.4%    77%     173           ±1.44%
```

**Why RF over XGBoost despite lower accuracy:**
- Both have identical recall (77%) — the critical metric
- XGBoost has higher variance (±1.44%) — more sensitive to data changes
- RF better stability-accuracy tradeoff
- XGBoost worst case (90.96%) still beats RF best case (89.54%) — so XGBoost better for stable production batch systems

**High variance in production:**
```
XGBoost on stable data    → safe, best choice
XGBoost on shifting data  → risky, RF safer
Data drift (2020 model on 2024 data) → both fail → need drift detection
```

**Interview Answer:**
"Both Random Forest and XGBoost achieved identical recall of 77% — our most critical metric in credit risk. XGBoost had better accuracy at 92.4% vs 88.4% but higher variance at ±1.44% vs ±1.14% in cross validation. We chose Random Forest for its better stability-accuracy tradeoff. However this is context dependent — for batch predictions with stable data, XGBoost is stronger. For real-time predictions with shifting data, Random Forest is safer."

**The three things that make this answer great:**
```
1. Backed by numbers    → 77% recall, ±1.44% vs ±1.14%
2. Business context     → recall matters most in credit risk
3. "It depends"         → shows maturity, no dogmatic thinking
```

---

---

### SVM — Support Vector Machine

**Layman:**
Imagine two groups of students in a classroom — good students on the left, bad on the right. You put a rope between them. The smartest position for the rope is right in the middle — maximum gap on both sides. Even if someone shifts slightly, they're still on the right side.

```
⭕⭕⭕    [rope]    ❌❌❌
         ↑
    maximum gap on both sides = maximum margin
```

- **Rope** = decision boundary
- **Gap on each side** = margin — SVM maximizes this
- **Students sitting closest to the rope** = Support Vectors — they define exactly where the rope goes

**What if groups are mixed and a straight rope won't work?**
SVM lifts the data into higher dimensions where it becomes separable, draws the boundary there, maps back. This is the **Kernel Trick.**

```
Common Kernels:
Linear → straight line      → simple, fast
RBF    → curved boundary    → most common, handles complex patterns
```

**Why SVM needs scaling:**
SVM uses distances to find the margin. Large values (income=50,000) dominate over small ones (age=25). StandardScaler makes the distance calculation fair.

**When to use SVM:**
```
✅ Small to medium datasets
✅ High dimensional data (text, many features)
✅ Clear margin of separation exists
❌ Large datasets (slow)
❌ Need probability outputs
```

**SVM vs Random Forest:**
| | SVM | Random Forest |
|---|---|---|
| Needs scaling | ✅ Yes | ❌ No |
| Speed | Slow on large data | Fast |
| Best for | Small, high-dimensional | Large tabular data |

**C Parameter (penalty):**
```
C = how strictly SVM penalizes misclassifications

Low C  → lenient → allows mistakes → wide margin → underfitting risk  (high bias)
High C → strict  → no mistakes    → narrow margin → overfitting risk (high variance)
```
This is the bias-variance tradeoff built into SVM as a single parameter.

**Gamma (rbf/poly kernels only):**
```
gamma = how far each point's influence reaches

High gamma → point only influences nearby points → complex boundary → overfitting
Low gamma  → point influences far away points    → smooth boundary → underfitting

'scale' = 1 / (n_features × X.var())  ← recommended default
'auto'  = 1 / n_features
```

**Why SVM is slow on large data:**
```
RF:   looks at subsets → O(n log n) → fast
SVM:  computes distances between ALL pairs of points → O(n²) to O(n³) → explodes

26k rows: 26,000 × 26,000 = 676 million comparisons per fit
```

**When companies actually use SVM:**
```
✅ Small medical/genomics datasets (<10k rows, many features)
✅ Text classification (sparse, high-dimensional)
✅ Legacy codebases + interview questions
❌ Large tabular data (>50k rows) — RF/XGBoost win
```

**Interview Answer:**
"SVM finds the optimal decision boundary that maximizes the margin between classes. The data points closest to the boundary are called support vectors — they define the boundary. SVM uses the kernel trick to handle non-linearly separable data. It requires feature scaling because it's distance-based. It works best on small to medium, high-dimensional datasets but is slow on large data — O(n²) complexity means 26k rows requires hundreds of millions of distance computations per fold. That's why RF and XGBoost dominate large tabular ML in production."

---

### Naive Bayes

**Why "Naive":**
It assumes every feature is completely independent of every other feature. That assumption is oversimplified — naive. But it still works surprisingly well.

**Layman:**
Looks at each word/feature separately, calculates probability of each, multiplies them together, picks the class with highest probability.

```
Email: "Free Money Winner Click"

P(spam)     = P(Free|spam) × P(Money|spam) × P(Winner|spam) × P(Click|spam)
            = 0.90 × 0.85 × 0.80 × 0.75 = 0.459

P(not spam) = 0.01 × 0.02 × 0.01 × 0.05 = very small

Spam wins → goes to spam folder
```

---

#### Real Life Use Cases

**1. Email Spam Detection**
Gmail, Outlook — learn from thousands of emails which words appear in spam vs normal. New email arrives → multiply probabilities → spam or not.

**2. Medical Diagnosis**
Patient has: high blood sugar + overweight + frequent urination
```
P(diabetes)  = 0.85 × 0.70 × 0.75 = 0.446
P(no diabetes) = 0.10 × 0.30 × 0.15 = 0.0045
→ diabetes flagged
```
Works well with small medical datasets.

**3. Sentiment Analysis**
Amazon reviews, Twitter sentiment — is this positive or negative?
```
"amazing fast great" → P(positive) wins → positive review ✅
```

**4. News Categorization**
Google News — article contains "election, president, vote" → P(politics) wins → tagged as politics.

**5. Customer Churn (Project 3)**
Low usage + complaints + no recent purchase → P(churn) vs P(no churn) → flag for retention.

---

**Why Naive Bayes wins despite being naive:**
```
Algorithm      Speed      Data needed    Best for
──────────────────────────────────────────────────
Naive Bayes    ⚡ Fast    Very little    Text, high-dimensional
Random Forest  Medium     Medium         Tabular data
XGBoost        Medium     Medium-Large   Tabular data
Neural Network 🐢 Slow   Massive        Complex patterns
```

**When to use:**
```
✅ Text classification
✅ Small datasets
✅ Need speed
✅ Baseline model before trying complex algorithms
❌ Features have strong relationships (naive assumption breaks)
```

**Interview Answer:**
"Naive Bayes calculates the probability of each feature independently and multiplies them to find the most likely class. Despite its naive assumption of feature independence, it works exceptionally well for text classification — spam detection, sentiment analysis, news categorization — because it handles high dimensional data efficiently and works well with small datasets. It's often used as a baseline model before trying more complex algorithms."

---

## Month 2 Session 1 — Roadmap Review Q&A

### Review Q1: Median vs Mean for Imputation
**Q:** Dataset has missing values in `person_income`. Median or mean — why?
**A:** Median — because mean is pulled towards outliers (skewed data). Median ignores extremes and gives the realistic middle value.

---

### Review Q2: Label Encoding vs One Hot Encoding
**Q:** `loan_grade` (A,B,C,D,E,F,G) and `home_ownership` (RENT,OWN,MORTGAGE,OTHER) — which encoding for each?

**loan_grade → Label Encoding**
Because **order matters** — A > B > C > D. Model needs to know A is better than D. Label encoding preserves that order.

**home_ownership → One Hot Encoding**
Because **no order exists** — RENT is not better or worse than OWN. Label encoding would create a false ordering (RENT=0 < OWN=1 < MORTGAGE=2) which is wrong. One hot avoids that.

**Interview lead:** Always say "because order matters / doesn't matter" first.

---

### Review Q3: StandardScaler — Which Algorithms Need It?

| Algorithm | Needs Scaling? | Why |
|---|---|---|
| Logistic Regression | ✅ Yes | Uses equations — magnitude matters |
| SVM | ✅ Yes | Uses distances — magnitude matters |
| Neural Networks | ✅ Yes | Uses gradient descent |
| Random Forest | ❌ No | Uses thresholds — magnitude irrelevant |
| XGBoost | ❌ No | Tree-based — same as RF |

**Common misconception:** RF does NOT automatically scale data — it simply doesn't need it because it splits on thresholds, not distances or equations.

**Interview answer:** "Tree-based models don't require scaling because they split on thresholds — the absolute value doesn't matter. Distance and equation-based models like LR and SVM do require scaling because magnitude directly affects their calculations."

---

## Month 2 Week 1 — SVM Deep Dive, Naive Bayes, Interview Q&A

### SVM — C Parameter, Gamma, Kernels (Deep Dive)

**C Parameter (penalty for misclassification):**
```
Low C  → lenient → allows mistakes → wide margin → underfitting (High Bias)
High C → strict  → no mistakes    → narrow margin → overfitting (High Variance)
```
C is the bias-variance tradeoff built into SVM as a single knob.

**Gamma (rbf/poly only — influence radius):**
```
High gamma → point only influences nearby neighbors → complex boundary → overfitting
Low gamma  → point influences far away points       → smooth boundary → underfitting

'scale' = 1 / (n_features × X.var())  ← recommended
'auto'  = 1 / n_features
```

**Kernels:**
```
linear → straight hyperplane. Fast. Good for high-dimensional data (text).
rbf    → Radial Basis Function. Maps to infinite dimensions. Default. Most used.
poly   → polynomial boundary. Less common. More compute.
```

**Why SVM is slow on large data:**
```
SVM computes distances between ALL pairs of points → O(n²) to O(n³)
32k rows = 32,000 × 32,000 = ~1 billion comparisons per fit
RF = O(n log n) → fast

Rule: SVM practical on < 10k rows. Use RF/XGBoost on larger datasets.
```

**Interview Answer:**
"SVM finds the maximum margin hyperplane. C controls the penalty for misclassification — low C allows a wider margin with some errors (high bias), high C enforces strict classification with a narrow margin (high variance). Gamma controls the influence radius of each training point for the rbf kernel. SVM's O(n²) complexity makes it impractical on large datasets — on our 32k row credit risk dataset, even 5-fold CV took 20+ minutes. For large tabular data, RF and XGBoost are preferred."

---

### Interview Q&A — Week 1 Concepts

**Q: Your model gets 99% train accuracy, 71% test accuracy. What's happening?**
A: Overfitting — high variance. Model memorized training data including noise. Fix: reduce complexity (lower max_depth), regularization, cross validation, more data.
Connect to bias-variance: 99% train → 71% test = huge gap = High Variance.

**Q: What is the bias-variance tradeoff?**
A: Layman — student analogy:
- Overfitting = memorized the book → fails new questions (High Variance)
- Underfitting = didn't study → fails everything (High Bias)
- Sweet spot = understood concepts → answers new questions (Generalized)
Project example: RF gives 88% train, 86% test → small gap → well generalized.

**Q: Why does SVM need scaling but RF doesn't?**
A: SVM is distance-based — computes distances between points to find margin. Large magnitude features (income=50k) dominate distance calculation unfairly.
RF is threshold-based — splits on "is feature X > value Y?" — absolute magnitude irrelevant, only relative order matters.

**Q: A colleague suggests Naive Bayes for credit risk. How do you respond?**
A: Naive Bayes assumes all features are independent. Credit risk data has strongly correlated features — income and loan amount are correlated, loan grade and interest rate are correlated. This assumption breaks completely. I tested it — NB got 34.9% recall vs 77.4% for RF on the same dataset. The numbers speak for themselves.

**Q: When would you choose Naive Bayes over RF?**
A: Text classification (words mostly independent), very small datasets, need instant predictions/baseline, real-time streaming. For tabular financial data with correlated features → always RF/XGBoost.

**Q: Why is cross validation better than single train/test split?**
A: Single split = lucky or unlucky with one partition. Easy test set → inflated score. Hard test set → deflated score. CV tests on 5 different subsets → average is reliable. Std dev shows consistency. Critical on small datasets (<1k rows) where single split = only ~200 test examples.

**Q: What is the risk of using GridSearchCV incorrectly?**
A: Overfitting to the validation set. GridSearch tries many combinations on the same validation data — the "best" params might just be lucky on that data. Fix: strict 3-way split — train (model learns) → validation (GridSearch picks params) → test (never touched during tuning, final evaluation only).

**Q: Manager says 88% accuracy isn't good enough for production. What do you do?**
A: Accuracy alone is not the right metric. For credit risk, recall on defaulters matters more — missing a defaulter costs the bank far more than a false alarm. My model achieves 77.39% recall on defaulters. To increase recall further, lower the classification threshold from 0.5 to 0.3 — catches more defaulters but more false alarms too. The business decides the tradeoff.

**Q: 500 rows, 150 features, binary classification. Which model?**
A: Start with baseline first (Naive Bayes → instant, cheap). Then Logistic Regression. Then SVM with rbf kernel — small data + high dimensions = SVM sweet spot. Cross validation is critical here — single split on 500 rows = only 100 test examples, very unreliable.

---

## Month 2 Week 2 — Outliers

### Outliers

**Layman:**
In a company salary dataset, the CEO's $2M salary and a new hire's $30k salary are outliers — far outside the range of typical employee salaries ($45k-$55k).

**Why outliers matter:**
```
1. Distort the mean → median imputation protects against this
2. Mess up scaling  → StandardScaler uses mean+std, both pulled by outliers
3. Confuse models   → Linear models try to fit ALL points including outliers
                      → decision boundary gets pulled toward outlier → wrong predictions
```

**Models sensitive to outliers:**
```
Sensitive:     Linear Regression, Logistic Regression, SVM, KMeans
NOT sensitive: Random Forest, XGBoost (threshold-based splits)
```

**IQR Method (Interquartile Range) — robust, recommended for skewed data:**
```python
Q1 = df[column].quantile(0.25)   # 25th percentile
Q3 = df[column].quantile(0.75)   # 75th percentile
IQR = Q3 - Q1

lower_fence = Q1 - 1.5 * IQR
upper_fence = Q3 + 1.5 * IQR

# Anything outside fences = outlier
mask = (df[column] >= lower_fence) & (df[column] <= upper_fence)
df = df[mask]
```

**Z-Score Method — use when data is normally distributed:**
```python
from scipy import stats
z_scores = stats.zscore(df[column])
df = df[abs(z_scores) < 3]   # keep rows within 3 std devs
```

**Why IQR beats Z-Score for financial data:**
```
Z-Score uses mean + std → both get pulled by the outlier → outlier looks less extreme
IQR uses median + quartiles → unaffected by extreme values → outlier stands out clearly
```

**How much to remove:**
```
< 5%   → safe
5-15%  → acceptable, monitor performance
> 20%  → danger zone — consider capping instead of removing
```

**Project 2 result:** Removed 4,825 rows (14.9%) from loan dataset. R² improved to 0.8025.

**Code pattern:**
```python
def remove_outliers(df, columns):
    rows_before = len(df)
    for column in columns:
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_fence = Q1 - 1.5 * IQR
        upper_fence = Q3 + 1.5 * IQR
        mask = (df[column] >= lower_fence) & (df[column] <= upper_fence)
        df = df[mask]
    logger.info(f"Rows removed: {rows_before - len(df)}")
    return df
```

**Interview Answer:**
"I used IQR-based outlier removal because the loan dataset has skewed financial data — mean and std are unreliable when outliers are extreme. IQR uses quartiles which are robust to extreme values. I applied it to person_age, person_income, person_emp_length, loan_amnt, and loan_int_rate — removing 4,825 rows (14.9%). The model's R² improved from baseline after removal."

---

### Feature Engineering (applied to Project 2)

**Layman:**
Raw ingredients (flour, eggs, butter) vs a baked cake. Feature engineering = baking — combining raw features into something more meaningful for the model.

**Three types:**
```
1. Ratios/interactions → loan_to_income_ratio = loan_amnt / person_income
2. Binning            → age: 20-30 → "young", 30-50 → "middle", 50+ → "senior"
3. Domain-based       → use domain knowledge to create meaningful features
```

**Why it matters:**
```
person_income = 50,000  and  loan_amnt = 10,000  → useful individually
loan_to_income_ratio = 0.2  → tells model something neither feature could alone
Same $10k loan is very different for someone earning $50k vs $12k
```

**Feature created in Project 2:**
```python
df["income_per_year_emp"] = df["person_income"] / (df["person_emp_length"] + 1)
# +1 avoids division by zero AND prevents extreme values from tiny denominators
```

**Why `income_per_year_emp` is useful:**
```
Person A: $80,000 income, 10 years employed → $8,000/year  ← stable, slow growth
Person B: $80,000 income, 1 year employed  → $80,000/year ← new job, potentially unstable

Same income, different stability — raw person_income can't show this.
```

---

### The +1 Trick — Avoiding Division by Zero and Overflow

**Problem with small denominators:**
```
60,000 / 0      = infinity       ← crashes
60,000 / 0.001  = 60,000,000     ← extreme value, overflows during matrix multiplication
60,000 / 0.1    = 600,000        ← still too large
```

**Why 1e-6 (0.000001) is NOT enough:**
```
60,000 / (0 + 0.000001) = 60,000,000,000  ← even worse
```

**+1 solves both problems:**
```
60,000 / (0 + 1)   = 60,000    ← safe
60,000 / (0.1 + 1) = 54,545    ← safe
60,000 / (5 + 1)   = 10,000    ← safe
```

Use `+1` when dividing by columns that can be zero or very small.

---

### Data Leakage in Feature Engineering

**The rule:** If you can't recreate a feature at prediction time, don't train with it.

**Example — `loan_to_income_ratio` in Project 2:**
```
loan_to_income_ratio = loan_amnt / (person_income + 1)
```
We're predicting `loan_amnt` — the user doesn't have it at prediction time. So the model trains with real ratio values but at prediction time always gets 0 (filled by missing column handler). The model makes decisions based on a feature that's always wrong in production.

**What we did:**
- Removed `loan_to_income_ratio` from training — can't use target variable in features
- Kept `income_per_year_emp` — both `person_income` and `person_emp_length` are available at prediction time

**Interview Answer:**
"I initially created `loan_to_income_ratio` but removed it because the target variable `loan_amnt` is in the formula — I can't recreate it at prediction time. This is a form of data leakage — using information you won't have in production. A feature is only useful if you can compute it both during training and during prediction."

---

### Prediction Pipeline — Regression vs Classification

**Classification (Project 1 — Credit Risk):**
```python
predictions = model.predict(df)           # 0 or 1
probabilities = model.predict_proba(df)   # probability between 0-1
status = "WILL DEFAULT" if pred == 1 else "WILL NOT DEFAULT"
```

**Regression (Project 2 — Loan Amount):**
```python
predictions = model.predict(df)           # dollar amount
# NO predict_proba — regression outputs a number, not a class
logger.info(f"Predicted loan amount: ${pred:,.2f}")
```

**Key differences:**
```
                    Classification          Regression
Output              category (0/1)          continuous number ($)
predict_proba       ✅ available             ❌ not available
Metrics             accuracy, recall, F1    MAE, RMSE, R²
Output format       "WILL DEFAULT"          "$9,300.04"
```

**Preprocessing at prediction time must match training:**
- Same encoding (label + one hot)
- Same feature engineering (income_per_year_emp)
- Same column order (reindex to match training features)
- Missing columns filled with 0

---

## Week 2 Day 3 — SMOTE & Class Imbalance (2026-04-20)

---

### Revision Q&A — Feature Engineering (Day 2 Recap)

**Q1. What is feature engineering, and why is it often more impactful than trying a fancier model?**

Feature engineering is the process of creating, transforming, or combining features from raw data to expose patterns the model can learn from more easily. It includes:
- Creating new features (ratios, interactions)
- Transforming existing ones (log, scaling)
- Encoding categoricals (one-hot, label)
- Combining features (e.g., `income_per_year_emp`)

**Why more impactful than fancier models:**
> "Better data beats better algorithms."

Models can only learn patterns that **exist in the data**. If useful signal is hidden (ratios, interactions), the model wastes capacity trying to discover it. Engineered features hand the signal to the model on a silver platter.

**Example:** Raw `person_income` + `person_emp_length` → model has to learn the relationship. Engineered `income_per_year_emp` → model directly sees "income stability."

---

**Q2. Why is `loan_to_income_ratio` data leakage?**

It's computed as `loan_amount / income` — but `loan_amount` IS the target we're predicting. At prediction time, the user doesn't have `loan_amount` yet.

**Critical misconception:** Data leakage **INFLATES** metrics, it doesn't reduce them. That's what makes it dangerous.
- Test R² looks amazing (0.95+)
- Deploy → fails in production

**Analogy:** A student cheating on a practice exam by peeking at the answer key. Practice = 100%, real exam = 30%.

**Interview answer:**
> "Data leakage happens when information from the target variable leaks into training features. It inflates metrics — your model looks brilliant but fails in production because the leaked info isn't available at prediction time. Rule of thumb: ask 'would this feature be available at prediction time?' — if no, it's leakage."

**Two flavors:**
| Type | Example |
|------|---------|
| Target leakage | Using target variable in features |
| Train-test leakage | Fitting scaler on full data before split |

---

**Q3. Two features from `date_of_birth`?**

1. **`age`** = `current_date - date_of_birth` — continuous variable capturing life stage
2. **`age_group`** = bins like 18-25, 26-40, 41-60, 60+ — useful when relationship is non-linear
3. **`years_until_retirement`** = `65 - age` — domain-specific, captures repayment capacity for loans
4. **`generation`** = Gen Z, Millennial, Gen X, Boomer — captures behavioral cohorts
5. **`is_senior`** = binary flag for age > 60

**Key lesson:** From ONE raw column, you can generate 5+ engineered features. Always give 3+ ideas in an interview.

---

**Q4. Feature Engineering vs Feature Selection**

| | Feature Engineering | Feature Selection |
|---|---|---|
| **Goal** | CREATE new features | REMOVE useless features |
| **Direction** | Adds to dataset | Shrinks dataset |
| **Question** | "What signals am I missing?" | "Which features matter?" |

**Feature Selection techniques:**
1. **Filter methods** — correlation matrix, chi-square, ANOVA
2. **Wrapper methods** — Recursive Feature Elimination (RFE), forward/backward selection
3. **Embedded methods** — Random Forest `feature_importances_`, Lasso (L1 regularization)

**Analogy:** Cooking — feature engineering adds spices; feature selection removes spoiled ingredients.

---

**Q5. How do you decide which features to engineer?**

**4-step framework:**
```
1. Business problem  → "What would a human expert ask?"
2. Domain knowledge  → Create ratios, bins, interactions
3. Validate          → CV score with vs without feature
4. Leakage check     → "Is this available at prediction time?"
```

**Interview answer:**
> "My process has four steps. First, I start with the business problem — what would a human expert look at? For credit risk, a loan officer checks income stability and debt-to-income ratio. Second, apply domain knowledge to create ratios and interactions. Third, validate with cross-validation — if CV score doesn't improve, drop it. Fourth, check for data leakage — every feature must be available at prediction time. I learned this in Project 2 with `loan_to_income_ratio`."

---

### The Class Imbalance Problem

**Analogy:** Training a doctor with 95 healthy + 5 sick patient files. The doctor learns *"Say 'healthy' — I'll be right 95% of the time!"* Gets 95% accuracy but zero ability to detect the disease.

**In your credit risk project:**
- 78% non-defaulters (majority, class 0)
- 22% defaulters (minority, class 1)

Model leans toward predicting "no default." Why defaulters matter more:
- Miss a defaulter (FN) = bank loses $50,000 loan
- Wrongly flag non-defaulter (FP) = small opportunity cost

→ **Recall on defaulters** is the business-critical metric.

---

### 3 Ways to Handle Class Imbalance

| Approach | What it does | Example |
|----------|-------------|---------|
| **1. Class weights** | Punish minority errors more | `class_weight='balanced'` |
| **2. Undersampling** | Delete majority class rows | Keep fewer non-defaulters |
| **3. Oversampling** | Create more minority rows | **SMOTE** |

---

### SMOTE — Synthetic Minority Oversampling Technique

**Naive oversampling** duplicates minority rows → model memorizes → overfits.
**SMOTE** creates **synthetic** (fake but realistic) minority samples.

**Algorithm:**
1. Pick minority sample A
2. Find its k nearest neighbors (k=5) among other minority samples
3. Randomly pick one neighbor B
4. Draw imaginary line between A and B in feature space
5. Create a synthetic sample at a random point on that line
6. Repeat until minority class is balanced

```
Defaulter A  ●─────────●  Defaulter B
                ↑
                ●  ← synthetic defaulter (on the line)
```

**Why SMOTE > Naive Duplication:**
- Duplication: model sees same row 10x → memorizes → decision boundary wraps tightly around one point → fails on unseen defaulters
- SMOTE: model sees interpolated variations → learns the **concept** of a defaulter
- Duplication adds ZERO new information — basically a clumsy `class_weight`

**Analogy:** Teaching "cat" using same photo 100 times vs 100 different cat photos.

---

### SMOTE vs `class_weight='balanced'` — Key Differences

| Aspect | `class_weight='balanced'` | SMOTE |
|--------|---------------------------|-------|
| How it works | Multiplies minority loss by weight | Generates synthetic samples |
| Data size | Same | Larger |
| New info added | None (reweighting) | Yes (interpolated) |
| Training time | Same | Slower |
| Overfitting risk | Low | Medium (can amplify noise) |
| Works for all models? | Only weight-supporting models | Any model |
| Best for | Mild imbalance (70/30) | Severe imbalance (99/1) |

**Class weight math:**
```
weight = n_samples / (n_classes × n_samples_in_class)
For 78/22: non-default weight = 0.64, default weight = 2.27
```

**One-liner to remember:**
> "class_weight changes how the model **listens**; SMOTE changes what the model **hears**."

---

### When NOT to Use SMOTE ⚠️

1. **On test data** — NEVER! Only training data → avoid data leakage
2. **Before train-test split** — synthetic samples leak across split
3. **Highly noisy data** — SMOTE amplifies noise
4. **Small datasets** — synthetic samples may not reflect reality
5. **Categorical-heavy features** — use SMOTE-NC variant instead
6. **Mild imbalance** — `class_weight` often better (proven in Project 1!)

---

### Why SMOTE on Full Data = Data Leakage

SMOTE creates synthetic samples by interpolating between neighbors. If real sample A is in **test set** and SMOTE used A to generate synthetic A' → A' goes into training data → model trained on a point derived from test sample → textbook leakage.

**Also:** Test set should reflect real-world distribution (imbalanced). An artificially balanced test set gives metrics that don't match production.

**Rule:** Any transformation that "learns" from data (scaling, SMOTE, feature selection) must be fit on training data only, then applied to test.

**Correct pipeline order:**
```
1. Load data
2. Train-test split      ← FIRST
3. SMOTE on X_train only ← then
4. Scale (fit on X_train, transform X_test)
5. Train model
6. Evaluate on untouched X_test
```

---

### `imblearn.Pipeline` vs `sklearn.Pipeline`

**Why sklearn.Pipeline BREAKS with SMOTE:**
- sklearn Pipeline calls `.transform()` on intermediate steps during both `.fit()` AND `.predict()`
- SMOTE has `.fit_resample()` (changes both X and y), not `.transform()`
- During `.predict()`, only X is available — sklearn doesn't know how to "resample" without y

**Why imblearn.Pipeline WORKS:**
> It treats resampling steps as **training-only** steps — skips them during `.predict()`.

**Behavior:**
```
.fit(X_train, y_train):   Scaler → SMOTE → Model     ✓
.predict(X_test):         Scaler → [SMOTE skipped] → Model   ✓
```

**CV-safe:** `imblearn.Pipeline` inside `cross_val_score` automatically applies SMOTE only to train folds, never test folds → no leakage.

**Drop-in replacement:**
```python
from imblearn.pipeline import Pipeline   # just change the import
```

---

### Implementation — Adding SMOTE to Project 1

**`src/models/pipeline.py`:**
```python
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

def build_and_train_pipeline(X_train, y_train, params: dict):
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=42)),   # random_state for reproducibility
        ("model", RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            random_state=params["random_state"],
        ))
    ]).fit(X_train, y_train)
    return pipeline
```

**Always set `random_state`** on anything random (SMOTE, RandomForest, train_test_split) for reproducibility.

---

### The A/B Experiment — Results

| Strategy | Accuracy | Recall (defaulters) | F1 |
|----------|----------|---------------------|-----|
| class_weight only (baseline) | 88.48% | **77.39%** ✅ | 74.51% |
| SMOTE + class_weight | 89.05% | 75.41% | 74.98% |
| SMOTE only | 89.05% | 75.41% | 74.98% |

**Finding 1:** SMOTE **reduced recall by ~2%** vs class_weight alone.

**Finding 2:** SMOTE + class_weight = SMOTE alone (identical metrics) — class_weight becomes a no-op once SMOTE balances training data (weights compute to ~1.0 for both classes).

---

### Key Lesson & Interview Answer

**The nuanced insight:**
> "SMOTE is NOT always better than `class_weight='balanced'`. For mild imbalance (70/30 to 80/20), class_weight is usually sufficient and safer. SMOTE shines with severe imbalance (95/5, 99/1). Always A/B test."

**Interview answer (gold):**
> "In my credit risk project, I tested SMOTE against `class_weight='balanced'` on a 78/22 imbalanced dataset. Counterintuitively, SMOTE reduced recall from 77.4% to 75.4%. I also discovered empirically that SMOTE + class_weight produced identical metrics to SMOTE alone — because once SMOTE balances the training data, class_weight computes near-equal weights and becomes a no-op. The takeaway: SMOTE isn't always an improvement. For mild imbalance, class_weight is often sufficient, since synthetic samples can introduce noise that distorts the decision boundary. SMOTE shines with severe imbalance (95/5 or more)."

**Why this answer wins:**
- Shows empirical rigor (A/B testing)
- Shows theoretical understanding (why class_weight becomes no-op)
- Shows judgment (knowing when NOT to use SMOTE)
- Most candidates parrot *"SMOTE handles imbalance"* — this shows nuance

---

### SMOTE Variants (For Severe Imbalance)

When plain SMOTE isn't enough:
- **BorderlineSMOTE** — focuses on borderline minority samples (hard cases)
- **ADASYN** — generates MORE synthetic samples in hard-to-classify regions
- **SMOTE-NC** — works with mixed numerical + categorical features
- **SMOTETomek** — SMOTE + Tomek links (removes noisy majority samples)
- **SMOTEENN** — SMOTE + Edited Nearest Neighbors (removes noise)

---

### Final Decision for Project 1

**Reverted to `class_weight='balanced'`** — proven winner for this dataset (78/22 imbalance).

**Takeaway rule of thumb:**
```
Imbalance severity    | Best approach
---------------------|------------------
70/30 - 80/20 (mild) | class_weight='balanced'
90/10 - 95/5 (mod)   | SMOTE or class_weight (test both)
99/1+ (severe)       | SMOTE, ADASYN, SMOTETomek
```

---

## Week 2 Day 4 — Metrics Deep Dive

### Why F1 is the Harmonic Mean (not Arithmetic)

**Layman:**
Harmonic mean **punishes imbalance**. Arithmetic mean averages politely; harmonic mean tells the truth when one of P/R is bad.

Imagine a model with **precision = 99%, recall = 1%**. It almost never flags a defaulter, but the few it flags are nearly always right. In practice — useless. It catches only 1% of actual defaulters.

| Metric | Calculation | Result |
|---|---|---|
| Arithmetic mean | (0.99 + 0.01) / 2 | **0.50** ← "looks OK" |
| Harmonic mean (F1) | 2 × (0.99 × 0.01) / (0.99 + 0.01) | **0.0198** ← "this is trash" |

Arithmetic says "50% — middling." Harmonic says "2% — dumpster fire." Harmonic tells the truth.

**Technical:**
Harmonic mean **pulls toward the smaller value**. If either P or R is low, F1 is low. You can't average out a bad value with a great value.

> **F1 demands BOTH precision and recall to be high. If either is weak, F1 is weak.**

**Formula (two equivalent forms):**

```
F1 = 2 · P · R / (P + R)

       2
F1 = -------------
     1/P + 1/R
```

The second form makes it clearer *why* it's harmonic: invert each value, average the inverses, invert the result. Inverting blows up small values, so a tiny P or R **dominates** the calculation.

**What it protects you from:**

A model that gets gamed on one metric:
- Predict "default" for **everyone** → recall = 100%, precision ≈ base rate (22%). Arithmetic ≈ 61%, F1 ≈ 36%.
- Predict "default" for **only the most certain case** → precision ≈ 100%, recall ≈ 0%. Arithmetic ≈ 50%, F1 ≈ 0%.

Both models are useless. F1 calls them useless. Arithmetic mean lets them pass.

**Sanity check on Project 3 (churn):**
P = 0.726, R = 0.763 (close, balanced)
- Arithmetic: 0.745
- Harmonic (F1): 0.744 → almost identical, because P and R are balanced.

The harmonic-arithmetic gap only widens when P and R diverge. That's the whole point of F1.

**Interview answer:**
> "F1 is the harmonic mean of precision and recall, not arithmetic, because the harmonic mean is dominated by the smaller value. If a model has precision 99% but recall 1%, arithmetic mean would say 50% — sounds fine. F1 would say 2% — correctly flagging the model as useless. This protects you from gaming a single metric: a model that predicts 'positive' for everyone has perfect recall but terrible precision, and a model that flags only one certain case has perfect precision but near-zero recall. Both have arithmetic mean ~50% but F1 near zero."

---

### FP vs FN — Business Cost Asymmetry

**The principle:**
> "Optimize the error you can't afford."

In real systems, FP and FN have very different costs. The model's loss function should reflect that — usually via choosing recall vs precision, threshold tuning, or class weighting.

**The mnemonic that prevents confusion:**

The letter **N**/**P** in FN/FP tells you what the **model predicted**, not what reality is.
- **F**alse **N**egative = predicted **N**egative, was wrong → reality was positive → **MISS**
- **F**alse **P**ositive = predicted **P**ositive, was wrong → reality was negative → **FALSE ALARM**

```
FN = MISS (model missed a real positive)
FP = FALSE ALARM (model raised a false flag)
```

Now ask: *"Is a miss worse, or a false alarm worse?"*

**Scenario-by-scenario:**

| Scenario | Costly error | Why |
|---|---|---|
| Credit risk (positive = defaulter) | **FN (miss)** | Lend to a defaulter → actual money lost. FP = reject a good borrower → just lost interest revenue. |
| Spam filter (positive = spam) | **FP (false alarm)** | Real email marked spam → user misses a job offer / client message. FN = annoying spam reaches inbox → user hits delete. |
| Cancer screening (positive = cancer) | **FN (miss)** | Miss real cancer → patient dies. FP = false alarm → biopsy → anxious week, then cleared. |
| Criminal justice (positive = guilty) | **FP (false alarm)** | Innocent person convicted → jailed wrongly. FN = guilty walks free. *Blackstone's ratio: "better that ten guilty escape than one innocent suffer."* |

**Pattern recognition:**
- **Miss costs lives or money** → optimize **recall** (Credit risk, Cancer)
- **False alarm costs trust or freedom** → optimize **precision** (Spam, Justice)

**How this maps to model design:**

| Want to reduce | Optimize | Levers |
|---|---|---|
| Misses (FN) | Recall ↑ | `class_weight='balanced'`, lower threshold, oversample minority (SMOTE) |
| False alarms (FP) | Precision ↑ | Higher threshold, stricter decision boundary |

For Project 1 (credit risk) we chose `class_weight='balanced'` precisely because FN is the costly error → recall is the key metric → 77.39% recall is what we report, not just 88.4% accuracy.

For Project 3 (churn), the cost depends on the business:
- **Retention campaign is cheap** → false alarms are fine → optimize recall (catch every churner)
- **Retention campaign is expensive** (e.g., big discount) → false alarms cost money → optimize precision

**Interview answer:**
> "Choosing the right metric depends on which error type is more expensive in production. The principle I follow is 'optimize the error you can't afford.' For credit risk, a False Negative — missing a real defaulter and lending to them — costs the bank actual money. A False Positive — rejecting a good borrower — only costs lost interest revenue. So we optimize for recall, even at the cost of some precision. For spam filters or criminal justice, the asymmetry flips: a False Positive — flagging a real email or convicting an innocent person — is the costly error, so we optimize for precision."

---

### Translating Recall for a Non-Technical Stakeholder

**The trick:** state the catch rate AND the miss rate AND the consequence of the misses.

**Bad (jargon):** "Our model has 77.39% recall on the positive class."
**Better:** "Our model identifies 77% of defaulters."
**Best (interview gold):**
> "Out of every 100 people who would have actually defaulted, our model correctly catches about 77 of them — so the bank can reject those applications before issuing a loan. The remaining 23 still slip through, get approved, and become losses on the books."

**Why this version wins:**
1. Concrete count ("out of every 100") not abstract percentages
2. Names the action ("reject those applications") — ties metric to decision
3. Names the consequence of the failure ("losses on the books") — quantifies the gap
4. No technical terms (recall, TP, FN, positive class)

**General template for any classification recall:**
> "Out of every 100 [actual positives], our model catches about [recall%]. The remaining [100−recall%] slip through and [business consequence of missing them]."

---

## Week 2 Day 4 (cont.) — Threshold Tuning + ROC/PR Curves

### ROC-AUC vs PR-AUC

**ROC curve** plots **TPR (recall)** vs **FPR** at every threshold.
- TPR = TP / (TP + FN) → recall
- FPR = FP / (FP + TN) → "of all real negatives, how many did I falsely flag"

**ROC-AUC** = area under ROC curve. Range [0, 1]. 0.5 = random, 1.0 = perfect.

**PR curve** plots **precision** vs **recall** at every threshold.
**PR-AUC (Average Precision)** = area under PR curve. Same range, different baseline.

**Critical difference — the random baselines:**
- ROC random baseline = 0.5 (a diagonal line)
- PR random baseline = **base rate of positive class** (a horizontal line at `y_test.mean()`)

**Why PR-AUC matters more for imbalanced data:**

Imagine 1% positives (rare disease). A model that randomly assigns probabilities still gets ROC-AUC ≈ 0.5. But because negatives massively dominate, **FPR stays low even with bad models** — the ROC curve looks deceptively good. The PR curve doesn't lie: precision tanks the moment you try to catch any real positives.

**Rule of thumb:**
- **Balanced data (50/50):** ROC-AUC is fine
- **Imbalanced data (≥80/20):** prefer PR-AUC

**Project 3 numbers (43/57, mildly imbalanced):**
- ROC-AUC = 0.7615
- PR-AUC = 0.7761

**Interview answer:**
> "ROC-AUC measures how well the model ranks positives above negatives across all thresholds. It's the standard metric for balanced data. But on imbalanced data — say 95% negatives — ROC-AUC overstates model quality because FPR stays low even when the model is poor. PR-AUC, which plots precision vs recall, is more honest in that case because precision drops the moment you start mis-flagging negatives. For Project 3 the data is mildly imbalanced (57/43), so I report both — 0.76 ROC-AUC and 0.78 PR-AUC."

---

### The Threshold Concept — One Sentence

> "Threshold is the dial that decides where the model's 'maybe' becomes 'yes'."

The model produces probabilities (`predict_proba`). The threshold is the **rule applied to those probabilities** to produce a hard prediction:

```
Threshold = 0.5 means: predict positive if probability ≥ 0.5, else negative.
```

The threshold is **upstream** of the prediction. Predictions are upstream of metrics.

```
probability → [threshold rule] → prediction → [compare to truth] → P/R/F1
```

**Important:** changing the threshold does NOT retrain the model. The probabilities stay the same. Only the cut-point changes.

---

### The Two Extremes — Pin the Dial

| Threshold | Behavior | Recall | Precision |
|-----------|----------|--------|-----------|
| **0.0** | Flag everyone | 1.0 | base rate of positives |
| **1.0** | Flag nobody | ~0.0 | undefined (sklearn calls it 1.0) |

**Why this matters:** every threshold lives between these two extremes. Tuning is just sliding the dial between them.

**Common intuition trap:** "low threshold = strict = high precision" → **WRONG**. It's the opposite. Low threshold = loose net = high recall, low precision.

---

### How the Four Cells Move as Threshold Rises

| As threshold ↑ | Direction | Why |
|----------------|-----------|-----|
| TP | ↓ | fewer customers flagged → catch fewer real positives |
| FN | ↑ | more real positives missed (MISS count rises) |
| FP | ↓ | fewer false alarms |
| TN | ↑ | more correct rejections |

**Conservation law:** TP + FN is **constant** (= total positives in test set), and FP + TN is **constant** (= total negatives). The threshold doesn't change reality — it just shuffles each customer to a different cell.

---

### The Precision/Recall Trade-off

- **Threshold ↓ (looser net)** → recall ↑, precision ↓
- **Threshold ↑ (stricter net)** → precision ↑, recall ↓

These move in **opposite directions**. There is no threshold where both go up — the model only has so much signal.

---

### F1 Forms a Bell Curve

F1 is **not monotonic** in threshold. It rises, peaks somewhere (usually NOT at 0.5), then falls. The peak is the F1-optimal threshold.

**Project 3 sweep:**
```
0.10 → 0.7498
0.20 → 0.7563
0.30 → 0.7617
0.38 → 0.7651   ← F1 peak
0.50 → 0.7462
0.70 → 0.6781
0.90 → 0.4025
```

This is why F1 went **up** when we shifted from 0.5 → 0.38 — the default 0.5 wasn't F1-optimal.

---

### Accuracy Hides the Trade-off

In the Project 3 sweep, threshold 0.38 and 0.50 produced **identical accuracy (0.702)** but radically different behavior:

| | 0.38 | 0.50 |
|---|---|---|
| Accuracy | 0.702 | 0.702 |
| Recall | 0.858 | 0.774 |
| Precision | 0.690 | 0.720 |
| Churners caught | 513 | 463 |
| Churners missed | 85 | 135 |

**Lesson:** accuracy collapses 4 cells into 1 number and throws away the trade-off. For asymmetric-cost or imbalanced problems, **never use accuracy as the deciding metric**. Use precision/recall/F1, weighted by business cost.

---

### The 1-for-1 Cost of Recall

Going from threshold 0.50 → 0.38 in Project 3:
- TP: 463 → 513 (gained **+50** churners caught)
- FP: 180 → 230 (gained **+50** false alarms)

Roughly **1:1 trade** — every extra churner caught costs one extra false alarm. As you push threshold lower (toward 0.1), the trade gets worse: TP gains slow but FP keeps climbing.

**Interview soundbite:**
> "Tuning the threshold from 0.5 to 0.38 lifted recall from 0.77 to 0.86 — eight percentage points more churners caught — at the cost of three percentage points of precision. In customer counts, that's 50 extra churners saved for 50 extra false alarms. Whether that's a good trade depends on the cost of the action: a retention email is essentially free, so it's a clear win; a $200 retention call would need a precision-aware threshold."

---

### Business-Driven Threshold Choice

The threshold is a **business decision, not a math decision**. The model gives you the trade-off curve; you pick the point.

| Cost of action | Pick threshold | Logic |
|---|---|---|
| ~Free (email) | 0.1–0.2 | catch 95–98% of positives, FPs cost nothing |
| Cheap (coupon) | 0.3–0.4 | balance recall and precision |
| Moderate (call) | 0.5–0.6 | default zone |
| Expensive (concierge) | 0.7+ | only act on highly confident flags |

**Project 3 decision:** chose 0.38 because retention email is cheap → optimize recall → target ≥ 0.85 recall → highest threshold meeting that target.

---

### `rf.predict()` vs `(predict_proba >= 0.5)` — Subtle Tie Handling

`rf.predict()` uses **argmax** on class probabilities, which for binary equals `p1 > 0.5` (strictly greater).
`(y_proba_pos >= 0.5).astype(int)` uses **`>=`** (greater-than-or-equal).

Difference shows up when `p1 == 0.5` exactly:
- `rf.predict()` → tie goes to class 0
- Manual `>= 0.5` → tie goes to class 1

For Random Forests, ties at 0.5 are common (e.g., 50/100 trees vote each side). In Project 3, this gap was ~7 customers:

| Source | TP | Recall | Precision |
|--------|-----|--------|-----------|
| `rf.predict()` | 456 | 0.7625 | 0.7261 |
| Manual `>= 0.5` (sweep) | 463 | 0.7742 | 0.7201 |

**For lift comparisons:** use the **manual sweep baseline** — same code path, apples-to-apples.
**For deployment story:** mention `rf.predict()` original baseline if comparing to legacy behavior.

---

### Threshold Tuning Workflow (Reusable Recipe)

```
1. Train model normally (fit on X_train, y_train)
2. Get probabilities on test:
     y_proba_pos = model.predict_proba(X_test)[:, 1]
3. Plot ROC + PR curves (visual context)
4. Compute precision_recall_curve(y_test, y_proba_pos)
   → returns prec_arr, rec_arr, thresh_arr
5. Pick selection criterion (driven by business cost):
     - "highest threshold with recall ≥ X" (recall-bias)
     - "argmax of F1" (balanced)
     - "highest threshold with precision ≥ Y" (precision-bias)
6. Find the threshold that satisfies criterion
7. Document decision (criterion + threshold + lift) in notebook markdown
8. Save threshold to artifact JSON in the TRAINING PIPELINE (not the notebook)
9. Prediction pipeline loads threshold + applies: (proba >= threshold).astype(int)
```

**Selection-criterion code pattern (recall ≥ target):**
```python
target_recall = 0.85
mask = rec_arr[:-1] >= target_recall    # slice to align with thresh_arr
valid_indices = np.where(mask)[0]
last_idx = valid_indices[-1]            # highest threshold meeting bar
chosen_threshold = thresh_arr[last_idx]
```

Why `[:-1]` on `rec_arr`: `precision_recall_curve` returns `prec` and `rec` of length `N+1`, but `thresholds` of length `N`. The extra precision/recall pair at the end has no associated threshold. Slice to align.

Why "highest threshold meeting bar": you want the **strictest** model that still hits the recall target. Lower thresholds also meet the bar but waste precision unnecessarily.

---

### Project 3 — Threshold Tuning Result

| | Baseline (sweep, thr=0.50) | Tuned (thr=0.38) | Δ |
|---|---|---|---|
| Recall | 0.7742 | 0.8579 | **+8.4 pp** |
| Precision | 0.7201 | 0.6904 | −3.0 pp |
| F1 | 0.7462 | 0.7651 | +1.9 pp |
| Accuracy | 0.7020 | 0.7020 | 0.0 pp |

Confusion-matrix shift: TP 463 → 513 (+50 caught), FP 180 → 230 (+50 false alarms).

**Interview answer for "why did F1 go up after threshold tuning?":**
> "The default threshold of 0.5 isn't always the F1-optimal point. It's just sklearn's default cut-point for argmax. In Project 3, F1 peaked at 0.38, so when I tuned the threshold to hit my recall target, I happened to move closer to the F1 maximum at the same time. F1 went from 0.746 to 0.765. If my recall target had been more aggressive — say 0.95 — I'd have moved past the F1 peak into recall-dominant territory and F1 would have dropped."

---

### Engineering Principle — Notebook vs Pipeline

**Don't save production artifacts (model, scaler, threshold, metrics JSON) from notebook cells.** Notebooks explore; pipelines persist.

| Notebook (exploration) | Training Pipeline (production) |
|---|---|
| Try things, plot, decide | Re-train deterministically and save |
| Document decisions in markdown | Write all artifacts to `artifacts/` |
| Reads → prints → screenshots | Reads → trains → writes |
| `print()` is fine | `joblib.dump`, `json.dump` here |

**Why:**
- Notebook artifacts are **orphans** — not tied to a reproducible run
- They drift from what the pipeline actually produces
- Mixing exploration writes with production writes makes "source of truth" unclear

**Signal to watch:** if you're typing `json.dump`, `joblib.dump`, `pickle.dump`, or `to_csv` inside a notebook cell during development → pause. The pipeline should do this.

---

### Interview Cheat Sheet — Threshold Tuning

**Q: Walk me through how you'd tune a threshold.**
> "I train the model normally, then on the test set I compute predicted probabilities and run `precision_recall_curve` to get the trade-off. I plot ROC and PR curves to get a visual feel. Then I pick a selection criterion driven by business cost — for a churn model where retention emails are cheap, I optimize for recall, so I'd pick the highest threshold that achieves my recall target, say 0.85. I document the decision and save the chosen threshold as an artifact, which the prediction pipeline then loads and applies."

**Q: Why not just use 0.5?**
> "0.5 is sklearn's default cut-point for argmax, but it's only optimal when (a) classes are balanced, (b) FP and FN have equal cost, and (c) you don't have a specific business target. None of those held in Project 3 — classes are 43/57, missing a churner is more expensive than a false retention email, and the business wanted to catch ≥85% of churners. So I tuned down to 0.38."

**Q: What's the cost of a lower threshold?**
> "Lower threshold means a looser net — you catch more real positives (higher recall) but also flag more real negatives as positives (lower precision). In Project 3, dropping from 0.5 to 0.38 caught 50 more churners but generated 50 more false alarms — a 1:1 trade in customer counts, which was acceptable because the cost of contacting a happy customer is essentially zero."

**Q: Why does PR-AUC matter more than ROC-AUC for imbalanced data?**
> "ROC-AUC measures how well the model separates classes via TPR vs FPR. On heavily imbalanced data, FPR stays low even with bad models because negatives dominate, so ROC-AUC looks deceptively high. PR-AUC plots precision vs recall directly, so precision drops the moment the model starts confusing classes. PR-AUC is the more honest measure of useful performance on rare-positive problems."

---

## Week 2 Day 5 — Revision Sharpenings (2026-05-10)

A revision day, not a new-concept day. Below are the spots where the recall walk-through caught a slip — saved as anchors so the same flips don't return.

### Sharpening 1 — FP wording: subject is the **non-defaulter**, not the defaulter

**Slip:** "FP states how many defaulters did the model falsely classify."

**Fix:** A False Positive is a **non-defaulter falsely flagged AS a defaulter**. The first word of the metric (`Positive`) is what the *model* said; the *actual* label is the opposite.

| | Model says **default (1)** | Model says **no default (0)** |
|---|---|---|
| **Actually default (1)** | TP — caught it | **FN — MISS** |
| **Actually no default (0)** | **FP — FALSE ALARM** | TN — correctly cleared |

**Anchor #1:** "First word = what the model said." FP → model said positive, reality disagreed → so the actual person was a *non-defaulter*.
**Anchor #2:** "TP on top of the table" — both TP and FP are rows where the *model fired the alarm*.

### Sharpening 2 — PR-AUC baseline = `y_test.mean()` (prevalence), NOT `y_test.min()`

**Slip:** "PR-AUC baseline is the horizontal line at `y_test.min()`."

**Fix:** With labels `{0, 1}`, `y_test.min()` is just `0`. The real baseline is **the proportion of positives in the test set** — i.e. `y_test.mean()` for binary {0,1} labels.

```python
pr_baseline = y_test.mean()        # ≈ 0.22 for Project 3 (e-comm churn)
roc_baseline = 0.5                 # always — diagonal of the ROC curve
```

> *A "random" PR classifier on a 22%-positive dataset gets PR-AUC ≈ 0.22, not 0.5. The PR floor moves with imbalance — that's why PR-AUC is harsher than ROC-AUC on rare-positive problems.*

### Sharpening 3 — A threshold isn't a percent; it's a probability cutoff

**Slip:** "On the threshold of 0.38 percent..."

**Fix:** `0.38` is **not 0.38%**. It's the cutoff applied to `predict_proba`:

> *"If the model thinks there's at least a 38% chance this customer churns, flag them."*

Lowering the threshold = more aggressive flagging = recall ↑, precision ↓.

### Sharpening 4 — The 0.50 → 0.38 trade is **asymmetric in our favor**, not "equal"

**Slip:** "Worth it because in confusion matrix numbers it was an equal trade."

**Fix:** The trade is **asymmetric** — that's why it's worth it.

```
Recall +8.4pp × HIGH FN cost (lost customer, lost LTV)
            >>
Precision −3.0pp × LOW FP cost (one wasted retention email)
```

A "fair" 1-for-1 trade only makes sense when FN and FP cost the same. They don't. **Cost asymmetry → recall is more valuable than precision → lowering threshold is a strict win**, even before F1 confirms it numerically.

### Sharpening 5 — Why F1 went *up* despite precision dropping (mechanical answer)

**Slip:** "F1 went up because the threshold was the optimal one."

**Fix:** That's restating the conclusion, not the mechanism. Plug into $F_1 = 2PR/(P+R)$:

| Threshold | Precision | Recall | F1 (computed) |
|---|---|---|---|
| 0.50 | 0.720 | 0.774 | 2(0.720)(0.774)/(0.720+0.774) = 1.114/1.494 = **0.746** |
| 0.38 | 0.690 | 0.858 | 2(0.690)(0.858)/(0.690+0.858) = 1.184/1.548 = **0.765** |

The numerator (P × R) climbed because **recall +8.4pp outweighed precision −3.0pp**. The denominator climbed less. Result: F1 ↑.

> *F1 doesn't reward or punish — it just computes the harmonic mean. It only collapses when one of P or R becomes very small (recall the 0.10/1.00 → F1 = 0.18 case from Day 4). Here both stayed in 0.69–0.86, so F1 tracked the average movement, which was net upward.*

**One-liner for notes:** *F1 punishes imbalance, not change. Both metrics moved together → F1 stayed happy.*

### Day 5 also handled (non-concept)
- Project 1 SMOTE branch decision: **kept as documented experiment branch**, pushed to `origin/smote`. README on `main` updated with experiment branch index.
- Project 3 Day 4 work pushed.
- Week 3 clustering placeholder added below.

---

## Week 3 — Clustering (placeholder, to fill in as Days 1–4 land)

> Convention reminder for each section below: **Layman → Technical → Code → Why it matters → Interview Q&A**.
> Apply each concept to **Project 3 (e-comm churn)** the same day, per the learn+apply rule.

### Day 1 — K-Means (2026-05-14)

#### Layman — the playground analogy

You walk into a playground with 300 kids running around, all mixed up. The principal says: *"Split them into 3 friend-groups."* Nobody is wearing a t-shirt saying which group they belong to. You figure it out by **watching where they're standing**.

How you'd do it:
1. **Plant 3 flags** (red, blue, green) randomly in the playground.
2. **Send every kid to their nearest flag** → 3 groups form.
3. **Move each flag to the middle of its kids.**
4. Because flags moved, some kids are now closer to a different flag → reassign.
5. Repeat until nothing changes.

That's K-Means. Flags = **centroids**. "Nearest flag" = **Euclidean distance**. The reassign-and-move loop = the algorithm's main iteration. When flags stop moving = **convergence**.

The big shift from everything before: **no labels.** K-Means discovers groupings by watching the data's geometry, not by being told the right answer. That's the definition of **unsupervised learning**.

#### Technical layer

##### 1. Distance — what "closest flag" actually computes

For an `n`-feature problem:

$$\text{distance}(p, c) = \sqrt{\sum_{i=1}^{n}(p_i - c_i)^2}$$

Expanded for RFM (n=3):
```
distance(kid, flag) = √[ (R_kid − R_flag)² + (F_kid − F_flag)² + (M_kid − M_flag)² ]
```

This is **Pythagoras in n dimensions**. Recipe = **Subtract → Square → Sum → Square-root (SSSS)**.

Why squaring? Two reasons: (1) kills minus signs (distance is never negative), (2) enables Pythagorean composition across axes.

##### 2. Feature scaling is mandatory (the K-Means leap from trees)

K-Means is **distance-based** → Euclidean distance is dominated by the feature with the largest numeric range. Trees ask threshold questions (`x > t`), which depend only on relative ordering — that's why trees are scale-invariant and K-Means is not.

Project 3 example without scaling:

| Feature | Range | Squared range |
|---|---|---|
| Recency | 0–365 | up to 133,225 |
| Frequency | 1–50 | up to 2,500 |
| Monetary | $5–$50,000 | up to **2.5 billion** |

Without scaling, **Monetary alone determines clusters** — Recency and Frequency become mathematical dust. Fix: `StandardScaler` (every feature → mean 0, std 1) before fitting.

> **Trap to avoid:** scaling is **not** about outliers. A feature with no outliers but a large range will still dominate. Outliers are a separate problem (use IQR/Z-score removal or `RobustScaler`).

##### 3. WCSS / inertia — what K-Means minimises

$$\text{WCSS} = \sum_{j=1}^{k} \sum_{p \in C_j} \|p - c_j\|^2$$

In English: *for every point, square its distance to its assigned centroid, then add all those up.*

- Tight clusters → small WCSS ✅
- Sprawling clusters → big WCSS ❌

Every iteration reduces WCSS or leaves it unchanged — never increases. That's why convergence is guaranteed. **`km.inertia_` exposes WCSS** on a fitted sklearn `KMeans` model.

> Direction matters in interviews: K-Means **minimises** WCSS. "Pushes towards convergence" describes the *event*, not the *direction* — lead with **"minimises"**.

##### 4. Convergence — guaranteed, but to a *local* minimum

K-Means promises *a* clustering where moving any flag would make WCSS worse — not the *best* possible one. Result depends on initial centroid positions. Bad luck on init → stuck in suboptimal clustering.

Fixes baked into sklearn defaults:
- `init='k-means++'` — smart starting positions (spreads flags far apart)
- `n_init=10` — runs the algorithm 10 times with different random starts, keeps the run with lowest inertia. Hedges against unlucky initialisation.

##### 5. Failure modes to remember

| Failure | Symptom |
|---|---|
| Non-spherical clusters (crescents, rings) | K-Means assumes blobs — fails on weird shapes |
| Very different cluster densities | Dense clusters get split, sparse ones absorbed |
| Outliers | A single extreme point can pull a centroid out of position |
| Wrong `k` | Too few → forced merges. Too many → meaningless splits |

For RFM-style data, K-Means usually works because customer segments are roughly blob-shaped. When it fails → DBSCAN (Day 3).

#### Code — applied to Project 3

```python
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 1. Select RFM features
X_rfm = rfm[['Recency', 'Frequency', 'Monetary']]

# 2. Scale (non-negotiable — K-Means is distance-based)
scaler = StandardScaler()
X_rfm_scaled = scaler.fit_transform(X_rfm)

# 3. Fit K-Means (k=3 baseline; tune k in Day 2)
km = KMeans(n_clusters=3, random_state=42, n_init=10)
km.fit(X_rfm_scaled)

# 4. Attach cluster labels to the *original* (unscaled) DataFrame
#    so we can interpret in real R/F/M units
rfm['cluster'] = km.labels_

# 5. Summarise each cluster (business-readable)
cluster_summary = rfm.groupby('cluster')[['Recency', 'Frequency', 'Monetary']].mean()
print(cluster_summary)

# 6. Log inertia (WCSS) for Day 2's Elbow Method
print(f"Inertia (k=3): {km.inertia_:.2f}")
```

#### Project 3 result — Day 1 baseline

`k = 3`, `inertia = 6493.96`

| Cluster | Recency (days) | Frequency | Monetary ($) | Size | Interpretation |
|---|---|---|---|---|---|
| 0 | 169.06 | 7.47 | 3,031.41 | 3,053 (57.5%) | **Regulars** — moderate engagement, slightly cooling |
| 1 | 476.43 | 2.22 | 772.23 | 2,207 (41.5%) | **Lapsed / churned** — 15+ months gone, low spend |
| 2 | 111.19 | 126.52 | **141,493.76** | 21 (0.4%) | **B2B / wholesale outliers** — not a real "segment" |

**Key finding:** Cluster 2 has only 21 customers but their Monetary is 50× Cluster 0. K-Means did its math correctly but produced a misleading business result — it allocated one centroid to soak up extreme outliers rather than splitting customers into 3 balanced segments.

This is exactly the **outlier-sensitivity failure mode** the technical layer flagged. Plan:
- **Day 2 (Elbow Method)** — likely confirms `k=2` is the real underlying structure for the bulk of customers.
- **Day 3 (DBSCAN)** — should tag those 21 B2B customers as noise (`-1`) instead of forcing them into a cluster. That contrast is a good interview story about *when to choose which algorithm*.

#### Why it matters

The business value of clustering isn't prediction — it's **strategy**. Without segmentation, every customer gets the same retention email. With it:

| Cluster | Action |
|---|---|
| 2 (VIP / B2B) | Account managers, custom pricing, white-glove service |
| 0 (Regulars) | Loyalty programs, targeted upsell, referral incentives |
| 1 (Lapsed) | One low-cost win-back attempt, then deprioritise |

That's the difference between spraying $1 of retention budget evenly across 5,000 customers vs. spending $20 each on the 21 VIPs, $0.50 each on the 3,053 regulars, and $0.10 each on the 2,207 lapsed.

#### Interview Q&A — Day 1 anchors

**Q: Why does feature scaling matter for K-Means but not for tree-based models?**
> *"K-Means uses Euclidean distance, which is dominated by features with the largest numeric range — so without scaling, the biggest-unit feature alone decides the clusters. Trees are scale-invariant because they ask threshold questions (`x > t`), which depend only on relative ordering, not magnitude."*

**Q: What is `inertia_` and what direction does K-Means push it?**
> *"Inertia is WCSS — the sum of squared distances from every point to its assigned centroid. K-Means **minimises** it. The algorithm stops (converges) when no reassignment would shrink it further."*

**Q: Why does `n_init=10` exist?**
> *"K-Means converges to a local minimum that depends on the initial centroid positions, so running it 10 times with different starts and keeping the lowest-inertia result protects against unlucky initialisation."*

**Q: K-Means is unsupervised — what does that mean?**
> *"No labels at all. Supervised models learn to predict y from X; K-Means discovers groupings inside X by minimising within-cluster distance. There's no answer-key to score against — the algorithm's success is measured by cluster compactness (WCSS), not by accuracy against ground truth."*

**Q: You ran K-Means on RFM and got an unbalanced split. What does that tell you?**
> *"It told me the data has outliers — in this case, ~21 B2B/wholesale customers with Monetary 50× larger than retail customers. K-Means is sensitive to extremes, so it allocated one of three centroids to soak them up rather than producing three balanced segments. This is a known failure mode. Plan was to use the Elbow Method to find the real `k` for the bulk, then DBSCAN to tag the outliers as noise rather than forcing them into a cluster."*

**Q: What's the difference between a class and a cluster?**
> *"A class is a label that exists in your data (e.g., `defaulter`, `non-defaulter`) — supervised learning predicts these. A cluster is a grouping the algorithm **discovers** in unlabelled data. Clusters don't have semantic meaning by default — assigning them business meaning (`VIPs`, `lapsed`) is a human interpretation step that happens after clustering."*

### Day 2 — Elbow Method + K-Means++ (2026-05-16)

#### Layman — why the Elbow Method exists

You ran K-Means at `k=3` on Day 1. But how do you know 3 is right? Why not 4? Why not 5? Guessing is bad. The **Elbow Method** runs K-Means multiple times with different `k` values, plots **WCSS vs k**, and the *shape of the curve tells you the right `k`*.

The pattern: WCSS always drops as `k` increases (more clusters = tighter groups = smaller distances). But the *amount* of drop shrinks each step. The first few clusters reveal real structure; eventually you're just slicing already-tight clusters into smaller pieces with no real information gain. The point where the curve **bends from steep to flat** is the elbow — pick `k` there.

Donkey-level mnemonic: *"Elbow = kink. Past the kink = no more learning. Before the kink = real structure. Pick the kink."*

#### Technical layer

##### 1. Why WCSS monotonically decreases in k

WCSS is **non-increasing** in `k` — always. Why? Because with `k+1` clusters available, K-Means could always re-use the optimal `k`-cluster solution and ignore the extra centroid → same WCSS. Any *other* arrangement is only chosen if it gives *lower* WCSS. So:

> *"More clusters can never hurt WCSS — only help (or tie."*

This is why `k = N` (one cluster per point) gives WCSS = 0 but is meaningless: the metric is gameable. The elbow exists precisely as a defense against gaming WCSS by inflating `k`.

##### 2. The shape — elbow = the bend, not the flat region

The elbow is the **transition point**, not the flat tail. Like a human arm:

```
shoulder    elbow      hand
   •─────────•─────────•
              ↑
       sharp bend
```

If you say *"the elbow is where the curve is flat"* in an interview, the trap is: *"Then why not pick a very large k? The curve is even flatter there."* Saying *"the elbow is the bend / transition point"* immediately answers that — the bend only happens once.

##### 3. K-Means++ initialization

Day 1 introduced `n_init=10` as a hedge against unlucky initial centroid placement. **K-Means++** attacks the same problem from the root by making the initial placement *smart*.

How K-Means++ picks the first `k` centroids:
1. **Flag 1:** picked uniformly at random from your data points.
2. **Flag 2:** for every remaining point, compute distance to Flag 1. Pick a point as Flag 2 with probability proportional to **D²** (squared distance to the nearest existing flag). Far-away points are much more likely to be picked.
3. **Flag 3:** same idea — pick with probability proportional to D² from the *nearest* of the already-placed flags.

Result: initial flags are **spread out** across the data, not bunched in one corner. K-Means then runs as usual from this smart start. Combined with `n_init=10` (which re-runs the whole process 10 times because step 2 is probabilistic), sklearn's defaults effectively neutralize most local-minimum risk.

`init='k-means++'` is the **sklearn default** — you've been using it since Day 1.

##### 4. Ambiguous elbows — tie-breaker tools

Sometimes the curve has a smooth bend instead of a sharp kink. Three fallbacks:

- **Relative drop check:** compute % drop in WCSS at each step. Elbow is just before the drop becomes marginal.
- **Silhouette Score** (Day 3 topic): a separate metric in `[−1, +1]` that asks "how well-separated are the clusters?" Pick the `k` that maximises silhouette. This is the main tie-breaker.
- **Business sanity check:** sometimes math is ambiguous but constraints decide for you (e.g., "marketing can only run 3 campaigns this quarter" → `k=3` even if `k=4` is slightly better on inertia).

In real practice: try all three. The chosen `k` should make sense across at least two.

##### 5. Why the elbow exists — the data's truth

If the data has **m natural clusters**:
- Going from k=1 to k=m → each new centroid captures a real cluster → WCSS drops a lot
- Going from k=m to k=m+1 → the new centroid has no real cluster to capture → it splits an existing tight cluster → WCSS drops only a little

The elbow is exactly where you cross from "centroids capturing real clusters" to "centroids slicing already-captured clusters." It's the data telling you how many true groups it contains.

#### Code — applied to Project 3

```python
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# 1. Loop over candidate k values, collecting inertia
inertias = []
k_range = range(2, 9)

for k in k_range:
    km_elbow = KMeans(n_clusters=k, random_state=42, n_init=10)
    km_elbow.fit(X_rfm_scaled)
    inertias.append(km_elbow.inertia_)

# 2. Plot — save BEFORE show (show clears the figure buffer)
plt.plot(k_range, inertias, marker='o')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Inertia (WCSS)')
plt.title('Elbow Method — RFM Clusters')

import os
os.makedirs("artifacts/plots", exist_ok=True)
plt.savefig("artifacts/plots/elbow_curve.png", dpi=120, bbox_inches="tight")
plt.show()
```

**Two gotchas locked in:**
1. **`.fit()` returns the fitted estimator, not the inertia.** Use `km.fit(X); km.inertia_` or chain `KMeans(...).fit(X).inertia_`.
2. **`plt.savefig` must come BEFORE `plt.show`.** `show` clears the figure buffer; saving after gives a blank PNG. Mnemonic: *"Save before show. Show closes the curtain."*

#### Project 3 result — Day 2 elbow

| k | Inertia | Drop | % drop |
|---|---|---|---|
| 2 | 10,758.40 | — | — |
| **3** | **6,493.96** | **−4,264.44** | **−39.6%** |
| 4 | 4,655.80 | −1,838.16 | −28.3% |
| 5 | 3,538.74 | −1,117.06 | −24.0% |
| 6 | 2,803.96 | −734.78 | −20.8% |
| 7 | 2,276.42 | −527.54 | −18.8% |
| 8 | 1,961.20 | −315.22 | −13.8% |

The `k=2 → k=3` drop is **2.3× the next-biggest drop**. Clear elbow at **k=3**.

**Caveat — the elbow is outlier-driven.** The k=2→k=3 drop happens because K-Means dedicates its third centroid to the 21 B2B/wholesale customers from Day 1's finding. If those were stripped as outliers first, the elbow would shift to k=2 (regulars vs lapsed). Day 3's DBSCAN will give that alternative view by tagging the 21 as noise (-1).

**Day 1's k=3 baseline is the right choice for this dataset as-is.** The interview story: *"My elbow showed k=3, but I noticed the third cluster was 21 outliers — so I followed up with DBSCAN to get a noise-aware view. Both views are useful: k=3 if B2B is a real segment to serve, k=2 if you want a clean B2C segmentation."*

#### Why it matters

The elbow is the **most common K-Means tuning step you'll be asked about in interviews**. Three things to land cleanly:

1. **What it is** — a plot of WCSS vs k, pick the bend.
2. **Why it's needed** — WCSS can be gamed (k=N → WCSS=0); the elbow defends against that gaming.
3. **When it fails** — ambiguous bends, outlier-driven elbows. Have a fallback (Silhouette or business constraint).

Saying *"I just picked k=3 because it felt right"* fails interviews. Saying *"I plotted the elbow, saw the bend at k=3, noticed it was driven by outliers, and cross-checked with DBSCAN to confirm"* lands the job.

#### Interview Q&A — Day 2 anchors

**Q: How do you pick `k` for K-Means?**
> *"Run K-Means across a range of k values, plot WCSS vs k, look for the bend where the curve flattens — that's the elbow. Combine with Silhouette Score as a tie-breaker if the elbow is ambiguous, and sanity-check against any business constraints."*

**Q: Why does WCSS always decrease as k increases?**
> *"Because with k+1 clusters available, the algorithm could always re-use the optimal k-cluster solution and ignore the extra centroid — giving the same WCSS. So adding clusters can never hurt the metric, only help or tie. That's also why WCSS alone can't tell you the right k — you need the *shape* of the curve."*

**Q: What is K-Means++ and why is it used?**
> *"K-Means++ is a smart initialization for the centroids: the first one is random, and each subsequent one is picked with probability proportional to its squared distance from the nearest existing centroid. This spreads the initial flags across the data, dramatically reducing the chance of converging to a bad local minimum compared to uniform random init. It's the sklearn default."*

**Q: Your elbow plot showed k=3 but the third cluster has 21 customers — is k=3 the right answer?**
> *"Mathematically yes — the elbow signal at k=3 is genuine. But business-wise it depends. K-Means dedicated its third centroid to extreme outliers (avg $141k spend vs $3k for regulars). If B2B is a real segment to serve, k=3 is correct. If you want clean B2C segmentation, strip the 21 outliers first and re-run — you'll likely get k=2. I cross-checked with DBSCAN, which tags the outliers as noise instead of forcing them into a cluster."*

**Q: Why can't you just pick the k with the lowest WCSS?**
> *"Because WCSS always decreases as k grows — at k = number of data points, WCSS = 0 (every point is its own cluster). That's a perfect score on the metric but zero useful information. The lowest WCSS is the most overfit clustering. The elbow exists to find the point where adding more clusters stops giving real information and starts gaming the metric."*

---

## Engineering Milestone — Prediction Pipeline + `--predict` CLI (2026-05-19, Project 3)

Not a new ML concept — a reusable architecture pattern. Same shape as Project 1 + Project 2, but with the threshold and feature-alignment artifacts wired in for the first time.

### The 8-step prediction pipeline

```
1. Load config         → src/config/config.yaml
2. Load input CSV      → pd.read_csv(args.predict)
3. Preprocess          → reuse preprocess() from training (same cleaning rules)
4. Feature engineer    → NEW function: feature_engineer_predict()
5. Align features      → X = X[features.json column list]
6. Load model + predict → model.predict_proba(X)[:, 1]
7. Apply threshold     → y_pred = (y_proba >= chosen_threshold).astype(int)
8. Save CSV            → artifacts/predictions/predictions.csv
```

### Why two feature_engineer functions?

`feature_engineer()` (training):
- Splits data on the churn window (last 90 days for label inference)
- Builds X (RFM features) AND y (churn label)

`feature_engineer_predict()` (prediction):
- **NO window split** — we don't know future behavior at prediction time
- **NO churn label** — that's what the model produces
- Returns `(X, customer_ids)` so predictions can be joined back to identity

Interview anchor: *"Training and prediction share preprocessing because cleaning is the same. Feature engineering forks because labels are training-only — at prediction time we have no future to inspect."*

### Why `predict_proba()` and not `predict()`

`.predict()` uses sklearn's default 0.5 threshold internally — it ignores any threshold you tuned. To use the chosen threshold (recall ≥ 0.85 → 0.38 in Project 3):

```python
y_proba = model.predict_proba(X)[:, 1]  # column 1 = positive class probabilities
y_pred = (y_proba >= chosen_threshold).astype(int)
```

Skip this and call `.predict()` → you silently revert to 0.5, and all your threshold tuning is dead.

### Feature alignment — `X = X[features.json]`

Models trained on feature order `[Recency, Frequency, Monetary, avg_basket_size, is_uk]` will misinterpret a DataFrame with columns in different order. Save the training feature list as `features.json`, then at predict time:

```python
X = X[feature_columns]
```

Two things this does: (a) reorders columns to match training, (b) raises KeyError if any expected feature is missing — fail fast instead of silent corruption.

### What to commit vs `.gitignore`

**Commit:**
- Code (`src/`)
- Configs (`config.yaml`)
- Small reference data
- Metrics (`metrics.json`) — keep these visible for the README story

**Gitignore (regenerable from the pipeline):**
- Models (`*.pkl`)
- Logs (`artifacts/logs/`)
- Predictions (`artifacts/predictions/`)
- Plots if large

Interview anchor: *"Anything the pipeline produces should be reproducible by running it. The repo holds the recipe, not the leftovers."*

Caught today: pushed `artifacts/predictions/predictions.csv` to GitHub by mistake. Fix: add path to `.gitignore`, `git rm --cached <file>`, commit, push. Untrack but keep the local file.

### Recurring bug pattern — cross-step variable handoffs

Hit twice in the same file in one session:
- **Step 4 bug:** passed raw `df` to `feature_engineer_predict()` instead of `clean_df` — skipped preprocessing entirely.
- **Step 6 bug:** passed raw `df` to `model.predict_proba()` instead of the aligned `X` — would silently corrupt predictions if shapes happened to align.

Mitigation: in a multi-step pipeline, the variable name *out of step N* is the variable name *into step N+1*. Don't reach back to the original raw variable mid-pipeline. Read each call's argument and trace it back to the most recent assignment.

### Verification — what "works" looks like

End-to-end run produced 5,281 customer predictions. Threshold logic spot-check:
- prob 0.38 → pred 1 (exactly at threshold, `>=` keeps it positive) ✓
- prob 0.37 → pred 0 (one tick below) ✓
- prob 0.41 → pred 1 ✓
- prob 0.18 → pred 0 ✓

The boundary check matters. A silent off-by-one (using `>` instead of `>=`, or loading the threshold as a dict instead of float) would only show up when a prediction is exactly at the threshold value.

---

### Day 3 — DBSCAN + Silhouette Score (2026-05-26)

Branch: `feat/kmeans-clustering` on Project 3 (notebook-only — segmentation = analysis, not prediction). Goal: get the noise-aware alternative view promised on Day 2, and learn the metric to grade a clustering when there's no answer key.

#### DBSCAN

##### Layman — the party analogy

Full name: **D**ensity-**B**ased **S**patial **C**lustering of **A**pplications with **N**oise. K-Means walked into a playground and said *"there will be exactly 3 groups, everyone go to your nearest flag"* — you pick `k` upfront and **every point is forced into a group**, even the lone weird kid by the fence.

DBSCAN throws that out. Picture a party in a dark hall where you can only see who's right next to you. People clump into dense knots (bar, dance floor) — **those tight clumps *are* the clusters.** Three people standing alone by the exit get a shrug: **"noise, they belong to nobody."**

Two fundamental differences from K-Means:
1. **No `k`.** It discovers the number of clusters from density.
2. **It can refuse a point** — outliers get labeled **noise = `-1`**. K-Means can never say "no."

##### Technical — core / border / noise points

Everything is built from the **ε-neighborhood**: for a point `p`, all other points within distance `eps` of `p`. From that, every point is one of three types — **and this classification is a property of a *point's own local density*, NOT of a cluster.** Clusters don't exist yet when you classify; the classification is what *builds* them.

| Type | Definition |
|------|-----------|
| **Core** | This point's *own* ε-neighborhood has **≥ `min_samples`** points (incl. itself). Sits in the interior of a dense region. |
| **Border** | This point's own neighborhood has **< `min_samples`** (not core), **but** it falls within the ε-radius of *a* core point. On the edge of a cluster. |
| **Noise** | Neither core nor border. Labeled **`-1`**. |

> **Anchor:** core/border/noise describe a *point's local density*, not a cluster. The clusters are the *result* of chaining core points together. Saying "if a cluster has ≥ min_samples..." gets the causality backwards.

**How a cluster grows:**
- **Density-reachable:** `q` is reachable from core point `p` through a **chain of core points**, each within `eps` of the next. Density spreads *only through core points*.
- **Density-connected:** two points are connected if some core point reaches both.
- **A cluster = a maximal set of density-connected points.**

Algorithm: grab an unvisited point → if its neighborhood has ≥ `min_samples`, open a new cluster and absorb everything density-reachable (walk core-to-core); else tag noise *for now* (a noise point can be promoted to border later if a core point's expansion reaches it). Repeat.

**Scaling still mandatory — and the precise reason:** `eps` is **one radius applied across all dimensions at once**, with Euclidean distance by default. If `income` spans 0–150k and `recency` spans 0–365, income dominates and `eps` is meaningless on the small-range feature. Scale to put features on a **comparable range** — same reason as K-Means: about **feature range**, not outliers.

**Choosing the two dials:**
- **`min_samples`** — rule of thumb `2 × features`. For 3 RFM features → **6**. Higher → more points pushed to noise / more robust.
- **`eps`** — the **k-distance graph** (the elbow trick in a new costume): for every point, compute the distance to its **k-th nearest neighbor** (k = `min_samples`), sort ascending, plot, and read the **knee**. The knee y-value = `eps`. Below the bend = distances *inside* clusters; the sharp climb = stepping into sparse noise. (Same rule: it's the **bend**, not the flat tail.)

**Strengths:** arbitrary-shaped clusters (crescents, rings), robust to outliers (isolates them as noise), no `k` needed.
**Failure modes (the "weaknesses" answer):** (a) **varying density** — one global `eps` can't serve clusters of very different densities → HDBSCAN fixes this; (b) **high dimensions** — Euclidean distance loses meaning, `eps` hard to set; (c) sensitive to the `eps`/`min_samples` pair (bad values → "all one cluster" or "all noise").

##### Code — the k-distance plot + fit

```python
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
import numpy as np

min_samples = 6   # 2 × 3 RFM features

# k-distance graph to find eps
nn = NearestNeighbors(n_neighbors=min_samples)
nn.fit(X_rfm_scaled)
distances, _ = nn.kneighbors(X_rfm_scaled)   # col 0 = distance to self (=0)
kth = np.sort(distances[:, -1])              # last col = distance to 6th neighbor
plt.plot(kth)
plt.ylim(0, 2)                               # CAP the y-axis — see gotcha below
plt.show()

# fit DBSCAN at the eps read off the knee
db = DBSCAN(eps=0.3, min_samples=6)
db.fit(X_rfm_scaled)
rfm['dbscan'] = db.labels_                    # -1 = noise
```

**Gotchas surfaced today:**
1. **`NearestNeighbors.fit(X)` called on the *class* → "missing argument X".** `.fit` is an *instance* method — `X` gets swallowed as `self`. Fix: instantiate first (`nn = NearestNeighbors(...)`), then `nn.fit(X)`. Same `instance = Class(...)` then `.fit()` pattern as `km`.
2. **k-distance y-axis squashed flat.** The extreme noise tail (a few points miles out) stretches the y-axis 0→26, hiding the knee on the floor. The dramatic tail is the *noise*, **not** `eps`. Cap with `plt.ylim(0, 2)` to read the real knee.
3. **`sort_values` takes the column *name* (`'Monetary'`), not the Series (`rfm['Monetary']`).**

##### Project 3 result — DBSCAN on RFM

`eps` sweep (`min_samples=6`), each row sums to 5,281 customers:

| `eps` | clusters | noise |
|-------|----------|-------|
| high  | 1 | 64 |
| 0.02  | 1 | 3,041 |
| 0.3   | 1 | **125** |

**The cluster count never moved off 1** no matter how `eps` was tuned. The finding: the RFM data is **one dense mass (97.6%) + a thin outlier tail (2.4%)** — there's no *second* dense region, so DBSCAN can never find more than one cluster.

> **Watch the inversion:** "one dense cluster + small noise tail" is **NOT** "the data is mostly outliers." At `eps=0.3` it's **5,156 in one cluster vs 125 noise = 97.6% signal, 2.4% noise.** (Slipped on this live — stated it backwards.)

**Verification — did DBSCAN quarantine the 21 B2B whales?** Sorted `rfm` by `Monetary` descending: every top spender ($456k, $426k, $294k, $229k, $176k…) had `dbscan = -1`. The lowest spenders (£2.90–£6.30) sat in `dbscan = 0`. **Confirmed: whales → noise.** And those same whales are K-Means **cluster 2** — so the two tools disagree on what to *call* them.

##### Why it matters — the K-Means vs DBSCAN interview story

> *"K-Means can't say 'no' — every point must join a cluster. So it manufactured a tiny cluster out of 21 anomalous whales, dressing up outliers as a real customer segment. DBSCAN can say 'no' — it labeled them noise (`-1`). DBSCAN is the more honest tool here: those 21 aren't a segment you'd build a campaign around, they're individual anomalies. This confirmed Day 2's caveat — the K-Means k=3 elbow was outlier-driven, not three genuine dense groups."*

The one-liner: **K-Means' inability to reject points forces it to invent clusters out of outliers; DBSCAN's noise label tells the truth when the data is one dense mass + a few anomalies.**

#### Silhouette Score

##### Layman — the party clique comfort score

Unsupervised = **no answer key**, so you can't use accuracy/recall to grade a clustering. Silhouette is the report card. For each point: *"am I standing **snug with my own group**, and is the **nearest *other* group far away**?"* If the nearest rival group is as close as your own friends, you're **on the fence** — the clustering didn't really separate you. Average that comfort over all points = the grade.

##### Technical — `a`, `b`, and the formula

For one point `i`:
- **`a` = cohesion** — avg distance to every *other* point in its **own** cluster. **Want small.**
- **`b` = separation** — avg distance to the **nearest *other* cluster** (smallest such average). **Want big.**

$$s(i) = \frac{b - a}{\max(a, b)}$$

`max(a,b)` is just a normalizer → squeezes the result into **[−1, +1]**. The story is in the numerator `b − a`:

| Case | `s` | Meaning |
|------|-----|---------|
| `a` ≪ `b` (snug, rivals far) | → **+1** | great fit |
| `a` ≈ `b` | → **0** | on the fence / overlap |
| `a` ≫ `b` (closer to a rival) | → **−1** | misassigned |

Overall score = **average of `s(i)` over all points.**

> **Sanity-check trick (same as F1):** plug in the perfect case `a=0`, `b` large → `(b−0)/max(0,b) = b/b = +1`. ✅ Matches "perfect fit." If you'd written `a−b` on top you'd get **−1** for a perfect point — nonsense. So the guardrail is: **perfect point must give +1**, and **always finish the division — the score never exceeds 1.** (Slipped live: computed numerator `12` and forgot to divide by `max(a,b)=12` → answer is **1**, not 12.)

**Two catches for DBSCAN:**
1. **Silhouette needs ≥ 2 clusters.** `b` is the distance to the *nearest other* cluster — with only one cluster there's no "other," so `b` is undefined. sklearn enforces `2 ≤ n_labels ≤ n_samples − 1`. → **Can't score today's single-cluster DBSCAN at all.**
2. Even when DBSCAN gives ≥2 clusters, silhouette treats the **`-1` noise label as just another cluster**, skewing the score → strip noise points before scoring.

##### Code

```python
from sklearn.metrics import silhouette_score
score = silhouette_score(X_rfm_scaled, km.labels_)   # data + cluster labels
```

##### Project 3 result — silhouette on K-Means k=3

**Score = 0.532.** Rough bands: `0.71–1.0` strong / **`0.51–0.70` reasonable ← here** / `0.26–0.50` weak / `<0.25` no real structure.

So K-Means k=3 has **genuine, reasonable separation** — not random, not textbook-crisp. **Nuance:** the 0.532 is **inflated by the far-flung whale cluster** — 21 points sitting miles out score `s ≈ +1` and drag the average up. So part of that 0.532 is "my outliers are very far away," not "my Regulars and Lapsed are cleanly split." **Same verdict as DBSCAN, now as a number: the structure in this data is dominated by outliers, not clean multi-group separation.** Two tools, one consistent story.

### Day 4 — Multi-Model Bake-off on Project 3 (Supervised)
- _Train RF, XGBoost, NB on the churn target._
- _Cross-validated recall as the selection metric (cost asymmetry continues to apply)._
- _Pick a winner, document why; preserve the others as A/B paper-trail (same pattern as the SMOTE branch on Project 1)._

### Day 5 — Push + Revision
- _Polish notebooks, push branch, revise full week._
- _Add Q&A entries here once each concept lands._

---

### Interview Q&A — Clustering (to fill)

- **Q: When would you reach for K-Means vs DBSCAN?**
  > *"K-Means when I know roughly how many segments I want, the clusters are blob-shaped, and every point should belong somewhere. DBSCAN when I don't know `k` upfront, clusters may be arbitrary shapes, and — crucially — when I want outliers labeled as noise instead of forced into a cluster. On my RFM churn data, K-Means forced 21 B2B whales into their own cluster; DBSCAN correctly tagged them as noise (`-1`), which was the more honest read. DBSCAN's weaknesses: it struggles with clusters of varying density (one global `eps`) and high dimensions."*
- **Q: How do you choose k for K-Means?** _(answer after Day 2 — Elbow + Silhouette + business sanity check)_
- **Q: Why does feature scaling matter for K-Means but not for tree-based models?** _(answer after Day 1)_
- **Q: What does a Silhouette Score of 0.2 mean — is it good?**
  > *"No, 0.2 is weak — it's in the 'no substantial structure / possibly artificial clusters' band. The score runs −1 to +1: near +1 means points are snug in their own cluster and far from the nearest other one; near 0 means clusters overlap and points sit on the fence; negative means points are likely misassigned. 0.2 says the clusters are barely separated — I'd revisit `k`, the features, or whether the data even has cluster structure. For reference, my K-Means k=3 on RFM scored 0.53 (reasonable), though that was partly inflated by far-flung outliers."*
- **Q: You ran clustering on churn data — what did you actually use the clusters for?** _(answer after Day 4 — the "so what?" question; tie clusters to retention strategy)_

---

## Month 3 — MLOps Track (Project 1)

Parallel-track work — alternating days with Month 2 Week 3+ ML work on Project 3. See `parallel_track_plan.md` for cadence.

### Day 1 — FastAPI Basics + `/health` Endpoint (2026-05-20)

Branch: `feat/fastapi` on `credit-risk-ml-cli-app`. Goal: stand up a working API that wraps the existing model and exposes a basic liveness endpoint.

#### What is an API? (layman → technical)

**Layman — restaurant analogy:**
- **You** = client (browser, mobile app, another service)
- **Kitchen** = server (model + preprocessing code)
- **Waiter** = the API
- **Menu** = documented endpoints (what you can ask for + how to ask)

You don't walk into the kitchen — you tell the waiter what you want, the waiter brings it back. **You never need to know how the kitchen works.** That's the entire point: separation between the *interface* (menu) and the *implementation* (recipe).

**For ML:** kitchen = your trained model + preprocessing. Menu = endpoints like `POST /predict`. A mobile app team can use your model **without ever seeing the model code** — they just hit the endpoint.

#### REST + HTTP verbs

**API** = the general idea. **REST** = a specific style of API that uses **HTTP** (same protocol your browser uses) as its transport. In REST you interact with **resources** using **HTTP verbs**:

| Verb | Meaning | Example |
|------|---------|---------|
| `GET` | "Give me something" (read) | `GET /customers/123` |
| `POST` | "Create something / submit something" | `POST /predict` |
| `PUT` | "Replace something" | `PUT /customers/123` |
| `DELETE` | "Delete something" | `DELETE /customers/123` |

For ML APIs: mostly `GET` (read-only checks like `/health`) and `POST` (submit data + get prediction back).

#### Separation of concerns — the load-bearing pattern

This is THE concept Day 1 locks in. Three layers:

```
┌─────────────────────────────────────────────────┐
│  TRANSPORT LAYER (multiple — one per interface) │
│  ┌──────────┐  ┌──────────┐  ┌──────────────┐   │
│  │   CLI    │  │   API    │  │ Streamlit... │   │
│  │ src/main │  │ api/main │  │              │   │
│  └─────┬────┘  └─────┬────┘  └──────┬───────┘   │
│        │             │              │           │
│        └─────────────┴──────────────┘           │
│                      │                          │
│                      ▼                          │
│  BUSINESS LOGIC (single source of truth)        │
│  ┌──────────────────────────────────────────┐   │
│  │  src/ — model, preprocessing, pipelines  │   │
│  └──────────────────────────────────────────┘   │
└─────────────────────────────────────────────────┘
```

**Rules:**
- Business logic lives in `src/` — one copy, untouched when adding new interfaces.
- Each new interface (CLI, API, dashboard, Slack bot) is a thin wrapper in its own directory at the **repo root** (not inside `src/`).
- Sibling structure (`src/` + `api/` + `tests/`) > nested (`src/api/`). API is **not** part of the brain.

**Why this matters (three angles):**
1. **No regression** — adding API doesn't touch the model code, so existing CLI + tests stay valid.
2. **Single source of truth — debugging** — a bug reproduces the same way through any interface. CLI says 0.42, API says 0.42. Without this, you have to debug two copies.
3. **Cheap to add interfaces** — each new transport is just a wrapper. The brain is reused; no duplication.

Interview anchor:
> *"My ML logic lives in `src/` — model, preprocessing, feature engineering. The CLI in `src/main.py` and the FastAPI app in `api/main.py` are both thin wrappers that import from `src/` and expose the same brain through different interfaces. Single source of truth, no code duplication, every interface gives the same answer for the same input."*

#### FastAPI vs Uvicorn — what's the difference?

Two separate packages, distinct roles. Interview-relevant distinction:

- **FastAPI = the chef.** A Python framework that defines what to do for each request (routing, request parsing, response serialization, auto-docs). It's *just code* — it doesn't open a network port on its own.
- **Uvicorn = the building + the doors.** An **ASGI server** that actually opens port 8000, accepts HTTP connections, and hands incoming requests to FastAPI. ASGI = Python's async server protocol (modern replacement for WSGI).

To run a FastAPI app:
```
uvicorn api.main:app --reload
            ↑       ↑   ↑
            |       |   --reload restarts server when code changes (dev only)
            |       the FastAPI instance variable inside the file
            Python module path to your FastAPI file (api/main.py)
```

Analogy: FastAPI is to Uvicorn what `RandomForestClassifier` is to numpy — high-level convenience built on a lower foundation.

#### The minimum FastAPI app

```python
# api/main.py
from fastapi import FastAPI

app = FastAPI()

@app.get("/health")
def health_check():
    return {"status": "ok"}
```

Three pieces:
1. **`from fastapi import FastAPI`** — the class. Note casing: `Fast` + `API` (acronym stays all-caps).
2. **`app = FastAPI()`** — instantiate. The variable name `app` is what uvicorn looks for by default.
3. **`@app.get("/health")`** — decorator. Maps HTTP `GET /health` to `health_check()`. The function returns a Python `dict`; FastAPI auto-serializes to JSON.

#### Directory scaffolding

```
api/
├── __init__.py    ← empty, marks api/ as a Python package
└── main.py        ← FastAPI app + endpoints
```

#### Why `/health`?

A trivial endpoint returning `{"status": "ok"}`. **Three reasons it exists (all interview-worthy):**

1. **Liveness check** — once deployed (Docker, AWS, k8s), an external monitor hits `/health` every 30s to verify the service is alive.
2. **Setup validation** — if `/health` works, your routing + server + framework are wired correctly. Isolates failure when `/predict` later breaks.
3. **Load balancer integration** — k8s, AWS ALB, etc. use a health endpoint to decide if a container should receive traffic. Sick container → pulled out of rotation.

#### Auto-generated docs — FastAPI's killer feature

FastAPI generates two routes for free, no code needed:

- **`/docs`** — interactive Swagger UI. Visit in browser → see all endpoints with "Try it out" buttons.
- **`/openapi.json`** — the OpenAPI spec (machine-readable). Swagger UI fetches this to render the playground.

Chain when you visit `/docs`:
```
Browser → GET /docs           (loads Swagger UI HTML+JS)
Swagger UI → GET /openapi.json (fetches the spec)
Swagger UI → renders interactive playground
```

Interview anchor:
> *"FastAPI auto-generates an OpenAPI spec from your type hints and decorators. I get interactive docs at `/docs` and a machine-readable spec at `/openapi.json` for free — no manual documentation. That's the killer feature compared to Flask."*

#### HTTP status codes — the must-know four

| Code | Name | Plain English | Fault |
|------|------|--------------|------|
| **200** | OK | The request succeeded | n/a (success) |
| **400** | Bad Request | Client sent invalid data (bad JSON, missing field, wrong type) | Client |
| **404** | Not Found | Path doesn't exist on this server | Client (asked wrong thing) |
| **422** | Unprocessable Entity | Validation failed (FastAPI's Pydantic-specific 4xx) | Client |
| **500** | Internal Server Error | Server crashed (unhandled exception) | **You** (API developer) |

**Memory aid:** *2 = success, 4 = "you (client) messed up", 5 = "I (server) messed up".*

**Important nuance** — 200 is **per-request**, not per-server. You can have 200 on `/health` and 500 on `/predict` on the same running server. Status code is the outcome of *this one request*.

#### Log-reading — what's real vs noise

Day 1's server log showed:
```
GET /              404  ← root URL hit, no endpoint defined → real, but expected
GET /favicon.ico   404  ← browser auto-requested favicon, we don't serve one → harmless noise
GET /health        200  ← endpoint worked ✓
GET /docs          200  ← Swagger UI loaded ✓
GET /openapi.json  200  ← Swagger UI fetched spec ✓
```

**Takeaway:** when you see a 404 in production logs, **check the path before panicking**. Some 404s are real (broken endpoint); some are noise (favicon, robots.txt, random scanners). Filter noise before tracking real issues.

#### Interview Q&A — Day 1 anchors

**Q: Walk me through how a request flows through your FastAPI app.**
> *"Client sends `POST /predict` with customer data. Uvicorn accepts the HTTP connection on port 8000. It hands the request to FastAPI, which matches the path + verb to the `predict` function via the `@app.post('/predict')` decorator. FastAPI parses the JSON body, validates it against my Pydantic model, calls my function. My function imports the model from `src/`, runs `model.predict_proba`, returns a Python dict. FastAPI serializes the dict to JSON, sets `200 OK`, and Uvicorn sends it back to the client."*

**Q: Why FastAPI over Flask?**
> *"Three reasons: (1) Native async support via ASGI — handles concurrent requests better for ML workloads. (2) Auto-generated OpenAPI docs from type hints, no manual maintenance. (3) Pydantic-based request validation — catches bad inputs at the API boundary with clear 422 errors, before your model code sees them."*

**Q: Why do you keep API code outside `src/`?**
> *"Separation of concerns. `src/` is business logic — the model, preprocessing, feature engineering. The API and CLI are transport layers that wrap that logic but don't belong inside it. Sibling structure (`src/` + `api/` + `tests/`) makes the three-way split explicit and means adding a new interface tomorrow doesn't touch the ML code."*

**Q: What does `/health` do and why does it exist?**
> *"It's a trivial endpoint returning `{'status': 'ok'}`. Three jobs: (1) liveness check for monitors and load balancers — they hit it every 30s to verify the service is alive, (2) setup validation — if `/health` works, routing + server + framework are wired correctly, so any later failure is in the application code not the infrastructure, (3) k8s and AWS use it to decide if a container should receive traffic."*

**Q: What's the difference between FastAPI and Uvicorn?**
> *"FastAPI is the framework — Python code that defines endpoints, validates requests, builds responses. Uvicorn is the ASGI server — it actually opens the network port, accepts HTTP connections, and runs the FastAPI app inside it. FastAPI on its own can't accept network traffic; Uvicorn provides the runtime."*

### Day 2 — Prediction Endpoint (`POST /predict`) + training-serving skew bug (2026-05-27)

Branch: `feat/fastapi`. Goal: client POSTs one loan applicant as JSON → API returns a default-risk prediction. The endpoint reuses the existing `src/` prediction logic — it owns **none** of the ML.

#### The request flow (designed top-down)

```
client sends RAW JSON (11 fields)
        ↓
Pydantic validates against LoanApplication  → 422 if bad (free, no code)
        ↓
application.model_dump() → 1-row DataFrame
        ↓
preprocess_input(df, feature_columns)   ← existing src/ translator: raw → 17 model columns
        ↓
model.predict_proba(...)  +  model.predict(...)
        ↓
return JSON: {prediction (label), probability (float)}
```

The API is a **thin transport layer**: validate → translate format (JSON→DataFrame) → delegate to `src/`. Same single-source-of-truth pattern as Day 1.

#### Pydantic — the request body (layman → technical)

**Layman — the order form.** Instead of the waiter accepting a napkin with scribbles, every customer fills a *fixed form*: "Income: ___ (number). Home ownership: ___ (text)." Blank or wrong-typed fields get rejected at the counter — they never reach the kitchen.

**Technical.** You declare a class inheriting `pydantic.BaseModel` with one **type-annotated** field per input. FastAPI reads those annotations to (1) validate incoming JSON, (2) auto-build the `/docs` form, (3) hand your endpoint a clean typed object. A param type-hinted with a `BaseModel` tells FastAPI "read this from the **request body**, validate it, throw 422 if bad."

```python
class LoanApplication(BaseModel):
    person_age: float
    person_income: float
    person_home_ownership: str   # raw category, NOT the one-hot columns
    person_emp_length: float
    loan_intent: str
    loan_grade: str              # raw "A".."G", NOT the encoded int
    loan_amnt: float
    loan_int_rate: float
    loan_percent_income: float
    cb_person_default_on_file: str  # raw "Y"/"N"
    cb_person_cred_hist_length: float
```

**Two traps caught while writing it:**
- **Don't put the target in the input.** Initial draft included `loan_status` — that's what the model *predicts*, the answer, not an input. A client filling a loan form doesn't know it. (Also: it's not in the 17-column trained-features list.) Rule: **the output never belongs in the input schema.**
- **Field names are a contract.** A typo (`cb_person_defualt_on_file`) becomes the DataFrame column name → `preprocess_input` reaches for the correct spelling → `KeyError` → 500. Field names must match the downstream pipeline's expected columns letter-for-letter.

#### THE design decision — raw schema, not the trained-feature schema

The model's `features.json` has **17** columns (`person_home_ownership_OWN`, `loan_intent_EDUCATION`, label-encoded `loan_grade`, …). But those are the **post-preprocessing output** of one-hot/label encoding. A real client doesn't know "`person_home_ownership_RENT=1`" — they know "this person **rents**."

So the Pydantic form mirrors the **~11 raw fields a human actually has**, and `preprocess_input` is the **bridge** that expands raw → 17. The endpoint **calls `preprocess_input`, never rewrites it** (single source of truth — if the API reimplemented preprocessing, the *same applicant* could get *different scores* through different doors = drift).

#### Why POST, not GET

`POST` because we *send* a structured payload (11 fields) in the **request body** as JSON. `GET` is for *retrieving* existing data and crams params into the **URL** (`?income=50000&...`) — clumsy and exposed for a 12-field application. The real distinction isn't "GET reads" — it's *where the data lives*: GET → URL, POST → body.

#### Load-once-at-startup (not per-request)

Loading a multi-MB model pickle **inside `predict()`** would re-read disk + deserialize on **every request** → slow, memory-heavy, crashes under load. Instead, load at **module level** in `api/main.py` — code there runs **once**, when Uvicorn imports the app at boot — and keep `model` / `feature_columns` in memory:

```python
app = FastAPI()

# load once at startup (module-level code runs once at import)
with open("src/config/config.yaml") as f: config = yaml.safe_load(f)
with open(config["artifacts"]["model_path"], "rb") as f: model = pickle.load(f)
with open(config["artifacts"]["features_path"]) as f: features_cols = json.load(f)
```

#### Endpoint body — three small gotchas

```python
@app.post("/predict")
def predict(application: LoanApplication):
    df = pd.DataFrame([application.model_dump()])        # (1)
    processed = preprocess_input(df, features_cols)
    prob_of_default = float(model.predict_proba(processed)[:, 1][0])  # (2)
    prediction      = int(model.predict(processed)[0])                # (2)
    prob_of_default = round(prob_of_default, 3)                       # (3)
    status = "WILL DEFAULT" if prediction == 1 else "WILL NOT DEFAULT"
    return {"prediction": status, "probability": prob_of_default}
```

1. **Pydantic → 1-row DataFrame:** `model_dump()` → dict; wrap in a **list** `[...]` so pandas reads it as *one row* (not columns). `preprocess_input` expects a DataFrame.
2. **NumPy → native Python for JSON:** sklearn returns `np.int64`/`np.float64`, which FastAPI's JSON serializer **can't serialize** (→ 500). Wrap in `int(...)`/`float(...)`. Match the wrapper to the number: probability `0.73` → **float**; class `0/1` → **int**. *(Slip caught: said/wrote these swapped — `int()` on a probability truncates `0.73`→`0`, destroying it. Same under-speed inversion family as FN/FP and P/R; fix = anchor to the actual number before writing the type.)*
3. **`round()` returns a value** — `round(x, 3)` on its own line does nothing; must **reassign** `x = round(x, 3)`. Same family as `.fit()` returns the estimator, `df.sort_values()` returns a new frame.

#### THE BIG BUG — training-serving skew (`fit` at predict time)

**Symptom (found empirically):** sent the same applicant with `loan_grade` C, then G → **identical** `0.188`. Grade had **zero effect** on the prediction.

**Root cause.** Both `preprocess.py` (training) and `preprocess_input` (prediction) did:
```python
le = LabelEncoder()
df["loan_grade"] = le.fit_transform(df["loan_grade"])   # ← fit at predict time
```
`fit_transform` = `fit` (learn categories *from this data*) + `transform`. At predict time you must **never `fit`** — it re-derives the mapping from whatever rows are present:
- **Single applicant (API):** one grade present → encoded `0` → model always saw grade **A**. Grade ignored entirely.
- **CSV batch (CLI `--predict`):** correct *only by luck* — if all 7 grades present, alphabetical sort coincidentally matches training; if only {C,D,F} present, they get renumbered `0,1,2` — scrambled.

**Why the model itself was fine.** Training ran on the *full dataset* (all A–G present), so `LabelEncoder` sorted A→0 … G→6 correctly and the model genuinely *learned* grade. The bug was **only at serving time** — preprocessing differed between train and serve. **This is training-serving skew:** the model expects inputs encoded one way; production fed it another. Silent and dangerous — no crash, just quietly-wrong predictions. The cause is almost always a transform that `fit`s on prediction data instead of reusing the training-time fit (encoders, scalers, imputers, vocabularies). Same family as the earlier **double-scaling bug**.

**The fix — a shared, deterministic mapping used identically on both sides:**
```python
# src/config/constants.py  (single source of truth)
LOAN_GRADE_MAP = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 6}
```
Imported and applied via `df["loan_grade"] = df["loan_grade"].map(LOAN_GRADE_MAP)` in **both** `preprocess.py` and `preprocess_input`. **No retrain needed** — the map reproduces the exact numbers training's `LabelEncoder` already produced (A→0…G→6); we only fixed how *prediction* encodes to match.

**Why option (b) explicit map over (a) save-the-encoder:** grade is *ordinal* (A<…<G), so a hardcoded map is deterministic, needs no artifact, is self-documenting, and is impossible to collapse on a single row. Option (a) — fit at training + pickle the encoder + `transform`-only at predict — is the right pattern when categories are *unordered* or unbounded.

**Why one-hot (`get_dummies`) survived but label-encoding didn't:** `preprocess_input` has a realignment net after the dummies (`for col in feature_columns: if col not in df: df[col]=0; df = df[feature_columns]`) that re-adds/reorders missing one-hot columns. `loan_grade` is a single always-present column that sails through that net with its wrong value intact — nothing catches it.

**Verification (bug dead):** post-fix, grade **C → 0.217** (WILL NOT DEFAULT), grade **G → 0.625** (WILL DEFAULT). Fixing one line moved G's default probability from a frozen `0.188` to `0.625` and flipped the verdict — proving grade is now live *and* that credit grade is a strong default predictor (matches domain knowledge).

**Edge case logged for later:** `.map()` returns `NaN` for any grade not in the dict (e.g. `"Z"`, lowercase `"c"`); Pydantic currently allows any `str`. Future hardening: constrain with `Literal["A",...,"G"]` / `Enum` so FastAPI bounces it with a clean 422 before `preprocess_input`.

#### Interview Q&A — Day 2 anchors

**Q: How does your `/predict` endpoint validate input?**
> *"I define a Pydantic `BaseModel` with one type-annotated field per raw input. I type-hint the endpoint parameter with that model, so FastAPI reads the request body, validates it against the schema, and returns a 422 with the exact offending field if it fails — all before my code runs. I write zero validation logic."*

**Q: Your schema has 11 fields but the model trained on 17 features. Why the mismatch?**
> *"The 17 are post-preprocessing — one-hot and label-encoded columns. A client only knows the raw fields: home ownership as one text value, grade as a letter. So my Pydantic schema mirrors the raw inputs, and I reuse the same `preprocess_input` function from `src/` to expand raw → 17. The API never reimplements preprocessing — single source of truth, so CLI and API give identical answers."*

**Q: Where do you load the model, and why?**
> *"At module level, so it loads once when Uvicorn imports the app at startup and stays in memory. Loading it inside the endpoint would deserialize a multi-MB pickle on every request — slow and a memory/crash risk under load."*

**Q: What is training-serving skew? Give an example.**
> *"It's when preprocessing at serving time differs from training time, so the model gets inputs encoded differently than it learned on — silently wrong predictions, no error. I hit it: my prediction code re-fit a `LabelEncoder` on the request data instead of reusing training's mapping. On a single applicant it collapsed every credit grade to 0 (grade A), so grade was ignored. Fix was a shared deterministic `LOAN_GRADE_MAP` applied identically in training and prediction. General cure: fit transforms once at training, persist them, and only `transform` at serve time — never `fit` on prediction data."*

**Q: Why did one-hot encoding survive the same single-row path but label encoding didn't?**
> *"My prediction preprocessing realigns to the saved feature list after `get_dummies` — re-adding any missing one-hot columns as 0 and reordering. That net repairs one-hot output. But `loan_grade` is a single always-present column, so it passes straight through the net carrying its wrongly-fit value. The realignment only protects column *presence*, not the *values* inside a column that's always there."*
