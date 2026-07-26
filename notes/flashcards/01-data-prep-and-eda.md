# Deck 01 — Data Prep, EDA & Feature Engineering

> 24 cards · Source: `concepts.md` Week 1, Month 2 Week 2

---

### Q1. What are the 5 EDA questions you ask on any new dataset?
<details><summary>Answer</summary>

1. **What do I have?** → `df.shape`, `df.info()`, `df.describe()`
2. **Is it clean?** → `df.isnull().sum()`, `df.duplicated().sum()`
3. **What does it look like?** → `df['col'].value_counts()`
4. **Are there patterns?** → `df.corr()`, `sns.heatmap()`
5. **What needs fixing?** → build a fix-list → becomes `preprocess.py`

</details>

---

### Q2. Why median and not mean for imputing missing values?
<details><summary>Answer</summary>

Mean is **pulled toward outliers**. Financial data is full of extremes.

```
Salaries: 20k, 22k, 25k, 23k, 500k (CEO)
Mean   = 118k  ← unrealistic
Median = 23k   ← realistic
```

**Interview answer:** *"I used median imputation because financial datasets contain outliers — very high incomes or loan amounts. Mean is pulled toward these extremes giving an unrealistic fill value. Median picks the middle value, unaffected by outliers and more representative of typical borrowers."*

</details>

---

### Q3. Label Encoding vs One-Hot Encoding — when do you use each?
<details><summary>Answer</summary>

| | Label Encoding | One-Hot Encoding |
|---|---|---|
| Form | A=0, B=1, C=2 | one binary column per category |
| Use when | **natural order exists** | **no order exists** |
| Example | `loan_grade` A>B>C>…>G | `person_home_ownership` RENT/OWN/MORTGAGE |

Label-encoding an unordered column invents a false ordering (RENT=0 < OWN=1) — wrong.

**Interview lead:** always say *"because order matters / doesn't matter"* **first**.

</details>

---

### Q4. What does `drop_first=True` do in one-hot encoding, and why?
<details><summary>Answer</summary>

Drops one category because it's **implied** when all the others are 0.

```
RENT, OWN, MORTGAGE, OTHER → keep _OWN, _MORTGAGE, _OTHER
all three = 0 → must be RENT
```

Prevents **redundancy and multicollinearity**.

</details>

---

### Q5. What does StandardScaler do — formula and result?
<details><summary>Answer</summary>

```
scaled = (value - mean) / std
→ mean = 0, std = 1
```

Without it the model reads `person_income = 50,000` as ~4000× more important than `loan_int_rate = 12.5` — purely because the number is bigger.

</details>

---

### Q6. Which algorithms need feature scaling and which don't — and why?
<details><summary>Answer</summary>

| Algorithm | Needs scaling? | Why |
|---|---|---|
| Logistic Regression | ✅ | weighted sum — magnitude matters |
| SVM | ✅ | distance-based |
| KNN | ✅ | distance-based |
| K-Means | ✅ | Euclidean distance |
| Neural Networks | ✅ | gradient descent |
| Random Forest | ❌ | threshold splits (`x > t`) |
| XGBoost | ❌ | tree-based, same as RF |

**Interview answer:** *"Tree-based models don't require scaling because they split on thresholds — absolute value doesn't matter, only relative order. Distance- and equation-based models like LR, SVM and K-Means do, because magnitude directly affects their calculations."*

**Common misconception:** RF does NOT auto-scale — it simply *doesn't need* scaling.

</details>

---

### Q7. Should you scale one-hot encoded columns?
<details><summary>Answer</summary>

**No.** They're already 0 or 1.

</details>

---

### Q8. Why do you need a train/test split at all? What does `random_state=42` do?
<details><summary>Answer</summary>

If you test on training data the model just **memorizes**. The test set simulates the real world.

```
80% train → model learns
20% test  → evaluated on unseen data
```

`random_state=42` → same split every run → **reproducible results**.

Alternatives: Cross Validation (5 folds, more reliable); Train/Val/Test 60/20/20 when tuning hyperparameters.

</details>

---

### Q9. What does correlation measure, and when do you drop a column?
<details><summary>Answer</summary>

Linear relationship between two columns. Range **−1 to 1**.

```
 1.0 = both rise together
-1.0 = one rises, other falls
 0.0 = no relationship
```

Drop rules of thumb:
```
> 0.90     → definitely drop one
0.75–0.90  → consider dropping
< 0.75     → keep both
```

Strongest predictors in Project 1: `loan_percent_income` 0.38, `loan_int_rate` 0.34 vs `loan_status`.

</details>

---

### Q10. What is an outlier and why does it matter (3 reasons)?
<details><summary>Answer</summary>

A value far outside the typical range (CEO's $2M in a dataset of $45–55k salaries).

1. **Distorts the mean** → median imputation protects against this
2. **Messes up scaling** → StandardScaler uses mean + std, both pulled by outliers
3. **Confuses models** → linear models try to fit ALL points → the decision boundary gets dragged toward the outlier

**Sensitive:** Linear Regression, Logistic Regression, SVM, K-Means
**Not sensitive:** Random Forest, XGBoost (threshold splits)

</details>

---

### Q11. Write the IQR outlier-removal method.
<details><summary>Answer</summary>

```python
Q1 = df[col].quantile(0.25)
Q3 = df[col].quantile(0.75)
IQR = Q3 - Q1

lower_fence = Q1 - 1.5 * IQR
upper_fence = Q3 + 1.5 * IQR

mask = (df[col] >= lower_fence) & (df[col] <= upper_fence)
df = df[mask]
```

</details>

---

### Q12. Why does IQR beat Z-Score for financial data?
<details><summary>Answer</summary>

- **Z-Score** uses **mean + std** → both get pulled by the outlier → the outlier looks *less* extreme than it is
- **IQR** uses **median + quartiles** → unaffected by extreme values → the outlier stands out clearly

Use Z-Score (`abs(z) < 3`) only when the data is roughly **normally distributed**.

</details>

---

### Q13. How many rows is it safe to remove as outliers?
<details><summary>Answer</summary>

```
< 5%    → safe
5–15%   → acceptable, monitor performance
> 20%   → danger zone — consider capping instead of removing
```

**Project 2:** removed 4,825 rows (14.9%) → R² improved to 0.8025.

</details>

---

### Q14. What is feature engineering, and why is it often more impactful than a fancier model?
<details><summary>Answer</summary>

Creating / transforming / combining features so patterns are easier for the model to learn.

> **"Better data beats better algorithms."**

Models can only learn patterns that **exist in the data**. If the signal is hidden (a ratio, an interaction), the model wastes capacity trying to discover it. Engineered features hand the signal over on a silver platter.

**Three types:** ratios/interactions · binning · domain-based.

</details>

---

### Q15. What feature did you engineer in Project 2, and why is it useful?
<details><summary>Answer</summary>

```python
df["income_per_year_emp"] = df["person_income"] / (df["person_emp_length"] + 1)
```

```
Person A: $80,000 income, 10 years employed → $8,000/yr  ← stable
Person B: $80,000 income, 1 year employed   → $80,000/yr ← new job, unstable
```

Same income, very different stability — raw `person_income` cannot show this.

</details>

---

### Q16. Why `+1` in the denominator instead of `1e-6`?
<details><summary>Answer</summary>

`+1` fixes **both** division-by-zero and extreme-value blowup.

```
60,000 / 0            = infinity           ← crash
60,000 / 0.000001     = 60,000,000,000     ← even worse
60,000 / (0 + 1)      = 60,000             ← safe
60,000 / (0.1 + 1)    = 54,545             ← safe
```

Tiny epsilons stop the crash but *create* an overflow-sized value that wrecks matrix multiplication.

</details>

---

### Q17. What is data leakage, and what are its two flavours?
<details><summary>Answer</summary>

Information the model won't have in production leaks into training.

| Type | Example |
|---|---|
| **Target leakage** | using the target variable inside a feature |
| **Train-test leakage** | fitting a scaler on the full data before the split |

**Critical misconception:** leakage **INFLATES** metrics — that's what makes it dangerous. Test R² looks amazing (0.95+), then it fails in production.

**Analogy:** a student peeking at the answer key on a practice exam. Practice = 100%, real exam = 30%.

</details>

---

### Q18. What's the one-line rule that catches leakage?
<details><summary>Answer</summary>

> **"If you can't recreate the feature at prediction time, don't train with it."**

Or as a question: *"Would this feature be available at prediction time?"* — if no, it's leakage.

</details>

---

### Q19. Why was `loan_to_income_ratio` leakage in Project 2?
<details><summary>Answer</summary>

`loan_to_income_ratio = loan_amnt / person_income` — but **`loan_amnt` IS the target** being predicted. The user doesn't have it at prediction time.

Result: the model trains on real ratios but at prediction time always receives 0 (filled by the missing-column handler) → decisions based on a feature that is always wrong in production.

**Kept instead:** `income_per_year_emp` — both inputs are available at prediction time.

</details>

---

### Q20. Feature Engineering vs Feature Selection?
<details><summary>Answer</summary>

| | Feature Engineering | Feature Selection |
|---|---|---|
| Goal | **CREATE** new features | **REMOVE** useless features |
| Direction | grows the dataset | shrinks the dataset |
| Question | "What signals am I missing?" | "Which features matter?" |

**Selection techniques:** filter (correlation, chi-square, ANOVA) · wrapper (RFE, forward/backward) · embedded (RF `feature_importances_`, Lasso L1).

**Analogy:** engineering adds spices; selection removes spoiled ingredients.

</details>

---

### Q21. How do you decide which features to engineer? (4-step framework)
<details><summary>Answer</summary>

```
1. Business problem  → "What would a human expert ask?"
2. Domain knowledge  → create ratios, bins, interactions
3. Validate          → CV score with vs without the feature
4. Leakage check     → "Is this available at prediction time?"
```

**Interview answer:** *"For credit risk, a loan officer checks income stability and debt-to-income ratio — so I start there. Then I validate with cross-validation; if the CV score doesn't improve, I drop it. Finally I check leakage — every feature must be computable at prediction time. I learned that the hard way in Project 2 with `loan_to_income_ratio`."*

</details>

---

### Q22. Name 3+ features you could derive from `date_of_birth`.
<details><summary>Answer</summary>

1. **`age`** = `current_date − date_of_birth` — continuous, life stage
2. **`age_group`** = bins 18-25 / 26-40 / 41-60 / 60+ — for non-linear relationships
3. **`years_until_retirement`** = `65 − age` — domain-specific repayment capacity
4. **`generation`** = Gen Z / Millennial / Gen X / Boomer — behavioural cohorts
5. **`is_senior`** = binary flag for age > 60

**Key lesson:** one raw column → 5+ engineered features. Always give **3+ ideas** in an interview.

</details>

---

### Q23. What must match between training-time and prediction-time preprocessing?
<details><summary>Answer</summary>

- Same **encoding** (label + one-hot)
- Same **feature engineering** (e.g. `income_per_year_emp`)
- Same **column order** (reindex to the training feature list)
- **Missing columns filled with 0**

Any mismatch = **training-serving skew** (see Deck 10).

</details>

---

### Q24. What's the difference between a relative and absolute path, and which should you use?
<details><summary>Answer</summary>

```
.   = current folder
..  = one folder up

Relative: ../artifacts/models/model.pkl
Absolute: /Users/vrushan/.../artifacts/models/model.pkl
```

Use **relative** paths → the code works on any machine.

</details>
