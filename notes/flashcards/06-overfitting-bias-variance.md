# Deck 06 — Overfitting, Underfitting & Bias-Variance

> 14 cards · Source: `concepts.md` Month 2 Week 1

---

### Q1. Explain overfitting in layman's terms and technically.
<details><summary>Answer</summary>

**Layman:** a student who memorises last year's exam paper. Scores 100% on practice, fails on slightly different questions. Memorised answers, not concepts.

**Technical:** the model is too complex for the data — it has enough capacity to memorise every training row *including noise and random quirks* that don't represent the real world. Result: **high training accuracy, low test accuracy.**

</details>

---

### Q2. Why does complexity cause memorisation?
<details><summary>Answer</summary>

Real data contains contradictions:
```
Person 1: income=50k, age=25, grade=A → no default
Person 2: income=50k, age=25, grade=A → default
```

- **Simple model** → finds the general pattern that works for most cases
- **Complex model** → creates a unique rule for every single row → memorises the contradictions

In a decision tree:
```
max_depth=3  → 3 questions → general patterns
max_depth=50 → unique path per row → 100% train accuracy → useless on new data
```

</details>

---

### Q3. Name three ways to detect overfitting.
<details><summary>Answer</summary>

**1. Train vs test gap:**
```
Train 99%, Test 72% → gap 27% → overfitting
Train 88%, Test 86% → gap  2% → healthy ✅
```

**2. Learning curves:** overfitting = training stays high, test stays low, the gap never closes. Healthy = training comes down slightly, test comes up, lines converge.

**3. Cross validation:** CV score 72% vs training 99% → performs badly on unseen folds → overfitting.

</details>

---

### Q4. Show the max_depth experiment on the credit-risk dataset.
<details><summary>Answer</summary>

```
max_depth   Train    Test     Gap    Verdict
─────────────────────────────────────────────
2           72%      71%      1%     underfitting
5           91%      88%      3%     healthy ✅
10          98%      85%      13%    slight overfit
None        100%     82%      18%    heavy overfit
```

**This is why Project 1 uses `max_depth=5`** — the sweet spot between learning and memorising.

</details>

---

### Q5. What causes overfitting, and how do you fix it?
<details><summary>Answer</summary>

| Cause | Example |
|---|---|
| Model too complex | decision tree depth=100 |
| Too little data | 50 rows, 20 features |
| Too many features | noise features confuse the model |
| Training too long | NN trained 1000 epochs on small data |

**Fixes:** reduce complexity (lower `max_depth`) · get more data · remove noisy features · regularization (Ridge, Lasso, Dropout).

</details>

---

### Q6. How does regularization stop overfitting? Give the three forms.
<details><summary>Answer</summary>

Without it, the model is free to make weights huge — over-relying on specific features = memorising:
```
loan_amount = 999 × income + (−888 × age) + 777 × loan_grade
```

**Ridge:** `minimize: error + λ × (sum of SQUARED weights)`
Two goals — be accurate AND keep weights small. They fight → the model generalises.

**Lasso:** `minimize: error + λ × (sum of ABSOLUTE weights)`
Some weights are pushed to **exactly 0** → features removed → simpler model.

**Dropout (NNs):** randomly switch off 20% of neurons each pass → can't rely on any one neuron → learns distributed patterns.

> **Key idea: make the model's life harder during training so it can't take shortcuts.**

</details>

---

### Q7. What is underfitting, and how do you tell it apart from overfitting?
<details><summary>Answer</summary>

**Layman:** a student who didn't study at all. Fails everything — practice AND real exam.

**Technical:** the model is too simple to capture the patterns. Performs badly on **both** training and test.

```
Overfitting:   train 99%, test 72%  ← BIG GAP
Underfitting:  train 72%, test 71%  ← NO GAP, both bad
```

</details>

---

### Q8. What causes underfitting?
<details><summary>Answer</summary>

| Cause | Example |
|---|---|
| Model too simple | Linear Regression on non-linear data |
| `max_depth` too low | tree asks only 2 questions |
| Too few features | only 1–2 columns used |
| **Too much regularization** | alpha=10000 → weights zeroed → predicts the mean |
| Too little training | stopped before it could learn |

```
alpha=0      → no penalty → can overfit
alpha=0.1    → mild penalty → good balance ✅
alpha=10000  → extreme → all weights → 0 → underfitting
```

**Fixes:** more complexity (depth, trees) · more features · less regularization · train longer · **feature engineering**.

</details>

---

### Q9. What is the "sweet spot"?
<details><summary>Answer</summary>

The point between underfitting and overfitting where the model is neither too simple nor too complex — performs well on training AND unseen data. **Generalization.**

```
Underfitting ←———————— Sweet Spot ————————→ Overfitting
too simple              generalized            too complex
high bias           low bias + low variance    high variance
```

</details>

---

### Q10. Define bias and variance — layman and technical.
<details><summary>Answer</summary>

**Bias — layman:** an archer whose arrows always land far from the bullseye but clustered together. **Consistently wrong.**
**Bias — technical:** error from wrong assumptions. A too-simple model assumes the world is simpler than it is → misses patterns consistently → **underfitting**.

**Variance — layman:** an archer whose arrows scatter all over. **Inconsistent and unpredictable.**
**Variance — technical:** how much predictions change with different training data. A too-complex model learns noise → changes drastically with a different dataset → **overfitting**.

</details>

---

### Q11. State the bias-variance tradeoff in three lines.
<details><summary>Answer</summary>

```
Simple model  → High Bias, Low Variance  → consistent but wrong
Complex model → Low Bias,  High Variance → right sometimes, unstable
Sweet spot    → Low Bias,  Low Variance  → right AND stable ✅
```

Mapped to the credit-risk experiment:
```
max_depth   Train    Test     Bias    Variance
2           72%      71%      High    Low      ← underfitting
5           91%      88%      Low     Low      ← sweet spot ✅
None        100%     82%      Low     High     ← overfitting
```

</details>

---

### Q12. Your model gets 99% train and 71% test accuracy. What's happening and what do you do?
<details><summary>Answer</summary>

**Overfitting — high variance.** The model memorised the training data including noise.

**Fixes:** reduce complexity (lower `max_depth`), regularization, cross validation, more data.

**Connect it to bias-variance in the answer:** 99% train → 71% test = huge gap = **High Variance**.

</details>

---

### Q13. Explain the bias-variance tradeoff using the student analogy.
<details><summary>Answer</summary>

- **Overfitting** = memorised the book → fails new questions → **High Variance**
- **Underfitting** = didn't study → fails everything → **High Bias**
- **Sweet spot** = understood the concepts → answers new questions → **Generalized**

Project anchor: RF gives 88% train, 86% test → small gap → **well generalized**.

</details>

---

### Q14. Why does high variance matter in production?
<details><summary>Answer</summary>

```
XGBoost on stable data   → safe, best choice
XGBoost on shifting data → risky, RF is safer
Data drift (2020 model on 2024 data) → both fail → you need drift detection
```

A high-variance model is more sensitive to the data changing underneath it — which is exactly what happens in production over time.

</details>
