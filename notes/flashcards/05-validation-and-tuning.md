# Deck 05 — Cross Validation, Hyperparameter Tuning & Pipelines

> 14 cards · Source: `concepts.md` Week 2 Days 3–4, Week 3 Day 5

---

### Q1. What is cross validation and why is it better than a single split?
<details><summary>Answer</summary>

Split the data into **k folds**, train k times, each time testing on a different fold. Final score = **average of the k scores**.

```
K-Fold (k=5):
Fold 1: [TEST ] [train] [train] [train] [train] → score 1
Fold 2: [train] [TEST ] [train] [train] [train] → score 2
...
Final = mean of 5 scores ± std dev
```

**Why better:** a single split can be lucky or unlucky. Easy test set → inflated score; hard test set → deflated. CV tests on 5 different subsets → the average is reliable, and the std dev shows consistency. Critical on small datasets (<1k rows) where a single split leaves only ~200 test examples.

Every sample gets tested exactly once.

</details>

---

### Q2. KFold vs StratifiedKFold — which and when?
<details><summary>Answer</summary>

```
KFold:           random splits → some folds may have very few defaulters
StratifiedKFold: preserves the class ratio in EVERY fold (78/22 guaranteed)
```

**Always use StratifiedKFold on imbalanced datasets.**

```python
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv, scoring='recall')
print(scores.mean(), scores.std())
```

</details>

---

### Q3. What do mean and std tell you about CV scores?
<details><summary>Answer</summary>

```
scores = [0.77, 0.79, 0.76, 0.78, 0.80]
mean = 0.78   ← actual performance
std  = 0.015  ← STABILITY (small = consistent, large = fragile)
```

Project 1 CV recall:

| Model | Mean recall | Std |
|---|---|---|
| Logistic Regression | 78.04% | **±0.66%** (most stable) |
| Random Forest | 77.22% | ±1.14% |
| XGBoost | 77.20% | **±1.44%** (most variable) |

Insight: recall ~77% across ALL models → **data ceiling**, not model limitation.

</details>

---

### Q4. What is hyperparameter tuning and how does GridSearchCV work?
<details><summary>Answer</summary>

Finding the best model settings **automatically** instead of guessing.

```python
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7],
    'min_samples_split': [2, 5, 10]
}
→ 27 combinations × 5 folds = 135 training runs
→ picks the combination with the best CV score
```

It uses the **full dataset** via CV rotations, not just an 80/20 split.

</details>

---

### Q5. Name the key GridSearchCV parameters and result attributes.
<details><summary>Answer</summary>

```python
GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=cv,              # StratifiedKFold
    scoring='recall',   # optimise for recall
    n_jobs=-1,          # use all CPU cores
    verbose=1           # show progress
)
grid_search.fit(X, y)

grid_search.best_params_     # best combination found
grid_search.best_score_      # best CV score
grid_search.best_estimator_  # best trained model
```

</details>

---

### Q6. GridSearchCV vs RandomizedSearchCV?
<details><summary>Answer</summary>

```
GridSearchCV:       tries ALL combinations → exhaustive → slower
RandomizedSearchCV: tries a random sample → faster → good for large grids
```

</details>

---

### Q7. What's the risk of using GridSearchCV incorrectly?
<details><summary>Answer</summary>

**Overfitting to the validation set.** GridSearch tries many combinations on the same validation data — the "best" params might just be lucky on that particular data.

**Fix:** strict 3-way split —
```
train      → model learns
validation → GridSearch picks params
test       → NEVER touched during tuning, final evaluation only
```

</details>

---

### Q8. What did tuning actually buy you in Project 1?
<details><summary>Answer</summary>

```
Before: n_estimators=100, max_depth=5, min_samples_split=2  → CV recall 77.22%
After:  n_estimators=50,  max_depth=5, min_samples_split=10 → CV recall 77.46%  (+0.24%)
```

Small gain — consistent with the "data ceiling" finding. Worth knowing: **tuning is not always where the wins are.**

</details>

---

### Q9. What is an sklearn Pipeline and what does it do?
<details><summary>Answer</summary>

Chains preprocessing + model into **one object**. One `.fit()` runs all steps in order.

```python
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(...))
])
pipeline.fit(X_train, y_train)   # scales then trains
pipeline.predict(X_test)         # scales then predicts, automatically
```

</details>

---

### Q10. Name the three benefits of a Pipeline.
<details><summary>Answer</summary>

1. **Prevents data leakage** — the scaler is fit only on training data, never test data
2. **One object to save** — no separate `model.pkl` + `scaler.pkl`
3. **Cleaner prediction** — you *can't* accidentally forget to scale

**Interview answer:** *"A Pipeline bundles preprocessing and modelling into a single object. It prevents data leakage by fitting transformations only on training data, and it simplifies deployment — you ship one object instead of separate model and scaler, so prediction can never skip the scaling step."*

</details>

---

### Q11. What happens inside `pipeline.predict()`?
<details><summary>Answer</summary>

*"It applies each step in order. First StandardScaler transforms the input using the mean/std learned during training. Then the model predicts on the scaled data. Both happen automatically in one call."*

</details>

---

### Q12. Show the leakage-safe vs leaky scaling code.
<details><summary>Answer</summary>

```python
# WRONG — scaler learns mean/std from ALL data including test
scaler.fit_transform(X)

# RIGHT — scaler only ever sees training data
pipeline.fit(X_train, y_train)
```

**General rule:** *any transformation that "learns" from data (scaling, SMOTE, feature selection, imputation) must be **fit on training data only**, then applied to test.*

</details>

---

### Q13. Why do you save the fitted scaler as an artifact?
<details><summary>Answer</summary>

The model was trained on scaled data, so prediction must use the **exact same** scaling.

```
Training:   scaler.fit_transform(X)  → learns mean=60000, std=30000
            save scaler.pkl

Prediction: load scaler.pkl          → restores mean=60000, std=30000
            scaler.transform(input)  → applies the SAME scaling
```

**Interview answer:** *"The scaler learns mean and standard deviation from training data. If I fit a new scaler on prediction data it learns different parameters and produces incompatible values. So I save the fitted scaler as an artifact and reuse it."*

</details>

---

### Q14. You have 500 rows, 150 features, binary classification. Which model?
<details><summary>Answer</summary>

*"Start with a baseline — Naive Bayes, instant and cheap. Then Logistic Regression. Then SVM with an rbf kernel — small data plus high dimensions is SVM's sweet spot. Cross validation is critical here: a single split on 500 rows leaves only 100 test examples, which is very unreliable."*

</details>
