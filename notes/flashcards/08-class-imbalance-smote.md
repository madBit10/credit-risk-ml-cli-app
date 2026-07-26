# Deck 08 — Class Imbalance & SMOTE

> 13 cards · Source: `concepts.md` Week 2 Day 3 (2026-04-20)

---

### Q1. Explain the class-imbalance problem with an analogy.
<details><summary>Answer</summary>

Training a doctor with **95 healthy + 5 sick** patient files. The doctor learns *"say 'healthy' — I'll be right 95% of the time!"* Gets 95% accuracy with **zero ability to detect the disease**.

Project 1: 78% non-defaulters (class 0), 22% defaulters (class 1).
- Miss a defaulter (FN) = bank loses a $50,000 loan
- Wrongly flag a non-defaulter (FP) = small opportunity cost

→ **Recall on defaulters is the business-critical metric.**

</details>

---

### Q2. Name the three ways to handle class imbalance.
<details><summary>Answer</summary>

| Approach | What it does | Example |
|---|---|---|
| **1. Class weights** | punish minority errors more | `class_weight='balanced'` |
| **2. Undersampling** | delete majority-class rows | keep fewer non-defaulters |
| **3. Oversampling** | create more minority rows | **SMOTE** |

</details>

---

### Q3. What is SMOTE, and what does the acronym stand for?
<details><summary>Answer</summary>

**S**ynthetic **M**inority **O**versampling **TE**chnique — creates **synthetic** (fake but realistic) minority samples rather than duplicating existing ones.

**Algorithm:**
1. Pick a minority sample **A**
2. Find its **k nearest neighbours** (k=5) among other minority samples
3. Randomly pick one neighbour **B**
4. Draw an imaginary line between A and B in feature space
5. Create a synthetic sample at a **random point on that line**
6. Repeat until the minority class is balanced

```
Defaulter A ●─────────● Defaulter B
                ↑
                ● ← synthetic defaulter (on the line)
```

</details>

---

### Q4. Why is SMOTE better than naive duplication?
<details><summary>Answer</summary>

- **Duplication:** the model sees the same row 10× → memorises → the decision boundary wraps tightly around one point → fails on unseen defaulters. **Adds ZERO new information** — it's basically a clumsy `class_weight`.
- **SMOTE:** the model sees interpolated variations → learns the **concept** of a defaulter.

**Analogy:** teaching "cat" using the same photo 100 times vs 100 different cat photos.

</details>

---

### Q5. SMOTE vs `class_weight='balanced'` — full comparison.
<details><summary>Answer</summary>

| Aspect | `class_weight='balanced'` | SMOTE |
|---|---|---|
| How it works | multiplies minority loss by a weight | generates synthetic samples |
| Data size | same | larger |
| New info added | none (reweighting) | yes (interpolated) |
| Training time | same | slower |
| Overfitting risk | low | medium (can amplify noise) |
| Works for all models? | only weight-supporting models | any model |
| Best for | mild imbalance (70/30) | severe imbalance (99/1) |

> **One-liner:** *"class_weight changes how the model **listens**; SMOTE changes what the model **hears**."*

</details>

---

### Q6. When should you NOT use SMOTE? (6 cases)
<details><summary>Answer</summary>

1. **On test data** — NEVER. Training data only → avoids leakage
2. **Before the train-test split** — synthetic samples leak across the split
3. **Highly noisy data** — SMOTE amplifies noise
4. **Small datasets** — synthetic samples may not reflect reality
5. **Categorical-heavy features** — use **SMOTE-NC** instead
6. **Mild imbalance** — `class_weight` is often better (proven in Project 1)

</details>

---

### Q7. Why is SMOTE on the full dataset data leakage?
<details><summary>Answer</summary>

SMOTE interpolates between neighbours. If real sample **A** is in the **test set** and SMOTE used A to generate synthetic **A′** → A′ goes into training → the model trained on a point **derived from a test sample**. Textbook leakage.

**Also:** the test set should reflect the **real-world (imbalanced) distribution**. An artificially balanced test set gives metrics that don't match production.

**Correct order:**
```
1. Load data
2. Train-test split       ← FIRST
3. SMOTE on X_train only  ← then
4. Scale (fit on X_train, transform X_test)
5. Train model
6. Evaluate on untouched X_test
```

</details>

---

### Q8. Why does `sklearn.Pipeline` break with SMOTE, and what do you use instead?
<details><summary>Answer</summary>

**Why sklearn breaks:** sklearn's Pipeline calls `.transform()` on intermediate steps during **both** `.fit()` AND `.predict()`. But SMOTE has `.fit_resample()` (which changes **both X and y**), not `.transform()`. During `.predict()` only X is available — sklearn can't "resample" without y.

**Why `imblearn.Pipeline` works:** it treats resampling steps as **training-only** and **skips them during `.predict()`**.

```
.fit(X_train, y_train):  Scaler → SMOTE → Model            ✓
.predict(X_test):        Scaler → [SMOTE skipped] → Model  ✓
```

**Drop-in replacement:**
```python
from imblearn.pipeline import Pipeline   # just change the import
```

**CV-safe:** inside `cross_val_score` it applies SMOTE only to train folds, never test folds → no leakage.

</details>

---

### Q9. Write the SMOTE pipeline used in Project 1.
<details><summary>Answer</summary>

```python
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

def build_and_train_pipeline(X_train, y_train, params: dict):
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=42)),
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

</details>

---

### Q10. What did the SMOTE A/B experiment actually find?
<details><summary>Answer</summary>

| Strategy | Accuracy | Recall (defaulters) | F1 |
|---|---|---|---|
| class_weight only (baseline) | 88.48% | **77.39%** ✅ | 74.51% |
| SMOTE + class_weight | 89.05% | 75.41% | 74.98% |
| SMOTE only | 89.05% | 75.41% | 74.98% |

**Finding 1:** SMOTE **reduced recall by ~2%** vs class_weight alone.
**Finding 2:** SMOTE + class_weight = SMOTE alone (identical metrics) — **class_weight becomes a no-op** once SMOTE balances the training data, because the weights compute to ~1.0 for both classes.

**Decision: reverted to `class_weight='balanced'`.**

</details>

---

### Q11. Give the gold interview answer on SMOTE.
<details><summary>Answer</summary>

> *"In my credit-risk project I tested SMOTE against `class_weight='balanced'` on a 78/22 imbalanced dataset. Counterintuitively, SMOTE **reduced** recall from 77.4% to 75.4%. I also discovered empirically that SMOTE + class_weight produced identical metrics to SMOTE alone — because once SMOTE balances the training data, class_weight computes near-equal weights and becomes a no-op. The takeaway: SMOTE isn't always an improvement. For mild imbalance, class_weight is often sufficient, since synthetic samples can introduce noise that distorts the decision boundary. SMOTE shines with severe imbalance — 95/5 or more."*

**Why it wins:** empirical rigour (A/B test) · theoretical understanding (why class_weight goes no-op) · judgment (knowing when NOT to use it). Most candidates just parrot *"SMOTE handles imbalance."*

</details>

---

### Q12. What's the rule of thumb for imbalance severity?
<details><summary>Answer</summary>

```
Imbalance severity     | Best approach
-----------------------|--------------------------------
70/30 – 80/20 (mild)   | class_weight='balanced'
90/10 – 95/5  (moderate)| SMOTE or class_weight (test both)
99/1+         (severe) | SMOTE, ADASYN, SMOTETomek
```

</details>

---

### Q13. Name the SMOTE variants and what each is for.
<details><summary>Answer</summary>

- **BorderlineSMOTE** — focuses on borderline minority samples (the hard cases)
- **ADASYN** — generates MORE synthetic samples in hard-to-classify regions
- **SMOTE-NC** — works with mixed numerical + categorical features
- **SMOTETomek** — SMOTE + Tomek links (removes noisy majority samples)
- **SMOTEENN** — SMOTE + Edited Nearest Neighbours (removes noise)

</details>
