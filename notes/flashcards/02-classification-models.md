# Deck 02 — Classification Models

> 22 cards · Source: `concepts.md` Week 1 §6, Week 2 Days 1–2, Month 2 Week 1

---

### Q1. What is Random Forest in one sentence, and what do its two key params do?
<details><summary>Answer</summary>

An **ensemble of decision trees** — each tree votes, majority wins (**bagging**).

```
n_estimators=100  → 100 decision trees
max_depth=5       → each tree asks at most 5 questions
```

Too deep → memorizes → overfitting. Too shallow → learns nothing → underfitting. **5 is a safe start.**

**Pros:** handles mixed types, robust to outliers, gives feature importance
**Cons:** less interpretable, slower than logistic regression

</details>

---

### Q2. What does `class_weight='balanced'` do, and what's the formula?
<details><summary>Answer</summary>

Makes the model pay more attention to the minority class by penalising minority errors harder.

```
weight = total_samples / (n_classes × samples_in_class)

Class 0: 32416 / (2 × 25327) = 0.64
Class 1: 32416 / (2 ×  7089) = 2.28  ← defaulters weighted more
```

**Interview answer:** *"The dataset was 78% non-default vs 22% default. Without handling this, the model learns to always predict 'no default' and scores 78% accuracy while being useless. `class_weight='balanced'` assigns a higher penalty for misclassifying the minority class, forcing the model to pay attention to defaulters."*

</details>

---

### Q3. What is Logistic Regression, and what does it output?
<details><summary>Answer</summary>

A **classification** algorithm (despite the name) that outputs a **probability between 0 and 1**.

```
Step 1: z = weighted sum of features
Step 2: p = sigmoid(z) = 1 / (1 + e^-z)
Step 3: p > 0.5 → class 1, else class 0
```

</details>

---

### Q4. What is the sigmoid function?
<details><summary>Answer</summary>

```
sigmoid(z) = 1 / (1 + e^-z)
```

Squashes **any** real value into (0, 1).

```
sigmoid(-10) ≈ 0     sigmoid(0) = 0.5     sigmoid(10) ≈ 1
```

</details>

---

### Q5. Why is Logistic Regression called "regression" if it's a classifier?
<details><summary>Answer</summary>

It's built **on top of Linear Regression** — internally it computes a weighted sum (the regression part), then wraps it in a sigmoid to squash it to a probability. The name stuck historically.

</details>

---

### Q6. What does `max_iter=1000` do in LogisticRegression?
<details><summary>Answer</summary>

LR uses an **iterative** optimiser to find the best weights. The default 100 iterations is sometimes not enough to **converge**; 1000 gives it more time.

</details>

---

### Q7. When would a bank prefer Logistic Regression over Random Forest?
<details><summary>Answer</summary>

**Explainability.** RF is a black box — 100 trees voted, you can't say exactly why. LR has **coefficients** — you can explain every rejection to the customer and the regulator.

Banks and regulators *require* explainable decisions, so LR wins despite lower accuracy.

Also use LR as: a **baseline** for any classification project, and for simple linear problems.

</details>

---

### Q8. Interpret these LR coefficients from the credit-risk model.
<details><summary>Answer</summary>

```
loan_percent_income        = +1.35  ← strongest DEFAULT predictor
loan_grade                 = +0.92
person_home_ownership_OWN  = -1.56  ← strongest SAFETY predictor
loan_intent_VENTURE        = -1.10
```

Positive coefficient → pushes toward class 1 (default). Negative → pushes toward class 0.

</details>

---

### Q9. Bagging vs Boosting?
<details><summary>Answer</summary>

**Bagging (Random Forest):**
```
100 trees built INDEPENDENTLY, in parallel
Each votes → majority wins
Trees don't know what the others learned
```

**Boosting (XGBoost):**
```
Trees built SEQUENTIALLY
Tree 1 → finds errors
Tree 2 → fixes Tree 1's errors
Tree 3 → fixes Tree 2's errors
Final = sum of all trees
```

</details>

---

### Q10. What does `learning_rate=0.1` control in XGBoost?
<details><summary>Answer</summary>

How big each **correction step** is.

```
High LR → big steps → fast but may overshoot
Low LR  → small steps → slow but more precise
0.1 = safe default
```

</details>

---

### Q11. What is `scale_pos_weight` and how do you compute it?
<details><summary>Answer</summary>

XGBoost's version of `class_weight='balanced'`.

```
scale_pos_weight = non-defaulters / defaulters
                 = 25,327 / 7,089 ≈ 3
```

Tells the model each defaulter is 3× more important.

</details>

---

### Q12. Why does XGBoost beat Random Forest?
<details><summary>Answer</summary>

**Sequential error correction** — each tree specifically targets the mistakes that remain. RF's trees are independent, so some patterns never get corrected by anyone.

</details>

---

### Q13. All three models got ~77% recall. What does that tell you?
<details><summary>Answer</summary>

**The data is the bottleneck, not model complexity** — a *data ceiling*. Some defaults are caused by unpredictable life events that simply aren't in the dataset.

The real difference between the models is **precision**, not recall.

</details>

---

### Q14. Recite the full model comparison table (Project 1).
<details><summary>Answer</summary>

| Metric | Logistic Regression | Random Forest | XGBoost |
|---|---|---|---|
| Accuracy | 79.5% | 88.4% | **92.4%** |
| Recall | **78%** | 77% | 77% |
| Precision | 52% | 72% | **86%** |
| F1 | 62% | 74% | **81%** |
| False alarms | 1,024 | 430 | **173** |
| Missed defaulters | **306** | 321 | 322 |
| CV recall std | **±0.66%** | ±1.14% | ±1.44% |

</details>

---

### Q15. What is SVM — explain the intuition and name the key parts.
<details><summary>Answer</summary>

Two groups of students in a room; you lay a rope between them. The smartest rope position is where the **gap on both sides is maximised**.

```
⭕⭕⭕    [rope]    ❌❌❌
          ↑ maximum margin
```

- **Rope** = decision boundary (hyperplane)
- **Gap** = margin — SVM **maximises** this
- **Students closest to the rope** = **support vectors** — they alone define where it goes

</details>

---

### Q16. What is the Kernel Trick, and what are the common kernels?
<details><summary>Answer</summary>

When a straight boundary won't separate the data, SVM **lifts the data into higher dimensions** where it *is* separable, draws the boundary there, and maps back.

```
linear → straight hyperplane. Fast. Good for high-dimensional data (text).
rbf    → Radial Basis Function. Maps to infinite dimensions. Default, most used.
poly   → polynomial boundary. Less common, more compute.
```

</details>

---

### Q17. What does the `C` parameter do in SVM?
<details><summary>Answer</summary>

`C` = how strictly SVM penalises misclassifications.

```
Low C  → lenient → allows mistakes → WIDE margin   → underfitting (High Bias)
High C → strict  → no mistakes     → NARROW margin → overfitting (High Variance)
```

**`C` is the bias-variance tradeoff built into SVM as a single knob.**

</details>

---

### Q18. What does `gamma` do in SVM?
<details><summary>Answer</summary>

Only for `rbf`/`poly` kernels — how far each training point's **influence reaches**.

```
High gamma → influence only nearby → complex boundary → overfitting
Low gamma  → influence far away    → smooth boundary  → underfitting

'scale' = 1 / (n_features × X.var())   ← recommended default
'auto'  = 1 / n_features
```

</details>

---

### Q19. Why is SVM slow on large data? Give the number.
<details><summary>Answer</summary>

SVM computes distances between **all pairs** of points → **O(n²) to O(n³)**. RF is O(n log n).

```
32k rows → 32,000 × 32,000 ≈ 1 billion comparisons per fit
```

**Rule:** SVM is practical under ~10k rows. Above that use RF/XGBoost. On the 32k-row credit dataset, even 5-fold CV took 20+ minutes.

</details>

---

### Q20. What is Naive Bayes and why is it "naive"?
<details><summary>Answer</summary>

It assumes **every feature is completely independent** of every other — an oversimplification, hence "naive". It still works surprisingly well.

It computes the probability of each feature separately, multiplies them, and picks the highest-probability class.

```
Email: "Free Money Winner Click"
P(spam)     = 0.90 × 0.85 × 0.80 × 0.75 = 0.459
P(not spam) = 0.01 × 0.02 × 0.01 × 0.05 = tiny
→ spam
```

**Use for:** text classification, small datasets, when you need speed, as a baseline.
**Avoid when:** features have strong relationships (the naive assumption breaks).

</details>

---

### Q21. A colleague suggests Naive Bayes for credit risk. How do you respond?
<details><summary>Answer</summary>

*"Naive Bayes assumes all features are independent. Credit-risk data has strongly correlated features — income and loan amount, loan grade and interest rate. That assumption breaks completely. I tested it: NB got **34.9% recall vs 77.4% for RF** on the same dataset. The numbers speak for themselves."*

</details>

---

### Q22. Walk through the real model-selection workflow (7 steps), and justify RF over XGBoost.
<details><summary>Answer</summary>

```
1. Train multiple models
2. Compare accuracy, recall, precision, F1
3. Check stability — CV std dev
4. Consider business impact — false alarms, missed cases
5. Consider production constraints — speed, memory, explainability
6. Make a decision with justification
7. Monitor after deployment — drift detection
```

**Interview answer:** *"Both RF and XGBoost hit identical recall of 77% — our most critical metric. XGBoost had better accuracy (92.4% vs 88.4%) but higher variance (±1.44% vs ±1.14%) in cross-validation. We chose Random Forest for the better stability-accuracy tradeoff. But it's context-dependent: for batch predictions on stable data XGBoost is stronger; for real-time predictions on shifting data RF is safer."*

**Why that answer wins:** backed by numbers · business context · ends with "it depends" (shows maturity, not dogma).

</details>
