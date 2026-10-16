# Deck 07 — Regression (Linear, Ridge, Lasso, MAE/RMSE/R²)

> 12 cards · Source: `concepts.md` Week 4 Days 6–7

---

### Q1. Classification vs Regression?
<details><summary>Answer</summary>

```
Classification → predicts a CATEGORY  (will this person default? Yes/No)
Regression     → predicts a NUMBER    (how much will they borrow? $5,000? $20,000?)
```

| | Classification | Regression |
|---|---|---|
| Output | category (0/1) | continuous number ($) |
| `predict_proba` | ✅ available | ❌ not available |
| Metrics | accuracy, recall, precision, F1 | MAE, RMSE, R² |
| Output format | "WILL DEFAULT" | "$9,300.04" |

</details>

---

### Q2. What does Linear Regression do?
<details><summary>Answer</summary>

Finds the **best straight line** through the data.

```
loan_amount = (w1 × income) + (w2 × loan_grade) + ... + bias
```

Learns the weights that minimise prediction error. **No hyperparameters to tune** — it just fits the line.

</details>

---

### Q3. What is MAE?
<details><summary>Answer</summary>

**Mean Absolute Error** — the average of how far off the predictions are.

```
Predicted $10,000. Actual $12,000. Error = $2,000.
MAE = average of all such errors
```

Simple and interpretable: *"on average, off by $X."* Treats all errors equally.

</details>

---

### Q4. What is RMSE, and when do you prefer it over MAE?
<details><summary>Answer</summary>

**Root Mean Squared Error** — same as MAE but **squares the errors first**, so it punishes big mistakes much harder, then square-roots back to the original units.

```
Error of  $1,000 → squared =     1,000,000
Error of $10,000 → squared =   100,000,000   ← punished far more
```

**Use RMSE when big errors are especially costly** — e.g. predicting loan amounts, where a $20,000 miss is far worse than a $2,000 miss.

</details>

---

### Q5. What is R², and how do you read it?
<details><summary>Answer</summary>

How much better your model is than **just guessing the mean every time**.

```
R² = 1.0  → perfect
R² = 0.8  → explains 80% of why the values vary
R² = 0.0  → no better than guessing the mean
R² < 0    → WORSE than guessing the mean
```

**What does R² = 0.6 mean?** *"The model explains 60% of the variation in loan amounts. The remaining 40% is driven by factors not in the dataset — spending habits, employment stability."*

</details>

---

### Q6. What were the Project 2 regression results?
<details><summary>Answer</summary>

```
MAE:  $2,846  — off by $2,846 on average
RMSE: $4,041  — big errors penalized
R²:    0.598  — explains 59.8% of loan-amount variation
```

After IQR outlier removal (4,825 rows / 14.9%): **R² → 0.8025**.

</details>

---

### Q7. What problem do Ridge and Lasso solve?
<details><summary>Answer</summary>

Plain Linear Regression can assign **very large weights** to some features — over-relying on them. That causes **overfitting** and fragile predictions on new data.

```
Linear Regression: minimize error only
Ridge:  minimize error + penalty for large weights (KEEPS all features)
Lasso:  minimize error + penalty that can ZERO OUT weights (removes weak features)
```

</details>

---

### Q8. Ridge vs Lasso — the difference and when to use each?
<details><summary>Answer</summary>

- **Ridge** shrinks all coefficients toward zero but **keeps them all** — no feature is fully removed. *"Everyone stays in the game but nobody dominates."*
- **Lasso** can shrink coefficients to **exactly zero** → **automatic feature selection**.

**Choose Ridge** when all features are likely relevant — it keeps them but reduces their impact.
**Choose Lasso** when you suspect many features are noise.
In practice **Elastic Net** combines both.

</details>

---

### Q9. What is alpha?
<details><summary>Answer</summary>

The **strictness knob** — strength of the regularization penalty.

```
alpha = 0    → no penalty → same as Linear Regression
alpha = 0.1  → mild penalty
alpha = 10   → heavy penalty → Ridge keeps all but tiny; Lasso zeros out many
alpha = 10000 → extreme → underfitting
```

It's a **hyperparameter you tune with cross validation**.

</details>

---

### Q10. Write Ridge and Lasso as pipelines.
<details><summary>Answer</summary>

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

</details>

---

### Q11. Your Ridge and Lasso gave the same results as Linear Regression. Why?
<details><summary>Answer</summary>

```
Model              MAE      RMSE     R²
Linear Regression  $2,846   $4,041   0.5982
Ridge              $2,847   $4,042   0.5982
Lasso              $2,849   $4,044   0.5977
```

*"Because **regularization only helps when overfitting is the problem**. In this dataset the bottleneck was **data quality** — outliers like `emp_length=123 years` causing numerical instability. All three models hit the same ceiling at R²=0.598. The fix is feature engineering and outlier removal, not regularization."*

</details>

---

### Q12. Why does Linear Regression need scaling but Random Forest doesn't?
<details><summary>Answer</summary>

*"Linear Regression computes a **weighted sum** of features. If income is 50,000 and loan_grade is 3, the model treats income as more important purely because its magnitude is larger. StandardScaler brings all features to the same scale. Random Forest uses **threshold comparisons**, so magnitude doesn't affect it."*

</details>
