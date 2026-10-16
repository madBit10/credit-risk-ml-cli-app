# Deck 12 — Project Numbers Rapid-Recall Drill

> The numbers interviewers make you defend. Answer out loud, fast.
> 16 cards · Source: numbers scattered across `concepts.md` — consolidated here.

---

### Q1. Project 1 — what's the dataset and the class balance?
<details><summary>Answer</summary>

**Credit risk** — predict loan default (binary classification).

```
32,416 rows total
78% non-defaulters (class 0) = 25,327
22% defaulters     (class 1) =  7,089
```

That ratio drives: `class_weight='balanced'`, `scale_pos_weight ≈ 3`, and recall-first metric choice.

</details>

---

### Q2. Project 1 — the three-model comparison, from memory.
<details><summary>Answer</summary>

| Metric | LR | RF | XGBoost |
|---|---|---|---|
| Accuracy | 79.5% | 88.4% | **92.4%** |
| Recall | **78%** | 77% | 77% |
| Precision | 52% | 72% | **86%** |
| F1 | 62% | 74% | **81%** |
| False alarms | 1,024 | 430 | **173** |
| Missed defaulters | **306** | 321 | 322 |
| CV recall (mean) | 78.04% | 77.22% | 77.20% |
| CV recall (std) | **±0.66%** | ±1.14% | ±1.44% |

**Headline:** recall is flat ~77% across all three → **data ceiling**. The real difference is **precision**.

</details>

---

### Q3. Project 1 — the balanced RF confusion matrix.
<details><summary>Answer</summary>

```
TN = 4,643   correctly said no default
FP =   430   wrongly flagged
FN =   321   MISSED actual defaulters  ← most costly
TP = 1,090   correctly caught defaulters
```

Recall = 1090 / (1090 + 321) = **77.4%**

</details>

---

### Q4. Project 1 — what did `class_weight='balanced'` change?
<details><summary>Answer</summary>

```
Original model: recall 65%  (missed 499 defaulters), accuracy 91%
Balanced model: recall 77%  (missed 321 defaulters), accuracy 88%
```

**+12pp recall for −3pp accuracy** — a clear win given FN >> FP in cost.

Weights: class 0 = 0.64, class 1 = **2.28**

</details>

---

### Q5. Project 1 — the SMOTE A/B result.
<details><summary>Answer</summary>

| Strategy | Accuracy | Recall | F1 |
|---|---|---|---|
| class_weight only | 88.48% | **77.39%** ✅ | 74.51% |
| SMOTE + class_weight | 89.05% | 75.41% | 74.98% |
| SMOTE only | 89.05% | 75.41% | 74.98% |

SMOTE **cost ~2pp recall**. SMOTE + class_weight ≡ SMOTE alone (class_weight goes no-op). **Reverted to class_weight.**

</details>

---

### Q6. Project 1 — GridSearchCV before/after.
<details><summary>Answer</summary>

```
Before: n_estimators=100, max_depth=5, min_samples_split=2  → CV recall 77.22%
After:  n_estimators=50,  max_depth=5, min_samples_split=10 → CV recall 77.46%  (+0.24%)
```

27 combinations × 5 folds = **135 training runs**.

</details>

---

### Q7. Project 1 — the max_depth overfitting table.
<details><summary>Answer</summary>

```
max_depth   Train    Test     Gap
2           72%      71%      1%    ← underfitting
5           91%      88%      3%    ← healthy ✅ (what we ship)
10          98%      85%      13%   ← slight overfit
None        100%     82%      18%   ← heavy overfit
```

</details>

---

### Q8. Project 1 — Naive Bayes vs RF recall?
<details><summary>Answer</summary>

**NB 34.9% recall vs RF 77.4%** — because credit-risk features are strongly correlated (income↔loan amount, grade↔interest rate), which breaks NB's independence assumption completely.

</details>

---

### Q9. Project 1 — top LR coefficients.
<details><summary>Answer</summary>

```
loan_percent_income        = +1.35  ← strongest DEFAULT predictor
loan_grade                 = +0.92
person_home_ownership_OWN  = -1.56  ← strongest SAFETY predictor
loan_intent_VENTURE        = -1.10
```

Correlations with `loan_status`: `loan_percent_income` 0.38, `loan_int_rate` 0.34.

</details>

---

### Q10. Project 2 — what's the task and the results?
<details><summary>Answer</summary>

**Loan amount prediction** — regression.

```
MAE:  $2,846
RMSE: $4,041
R²:    0.598  → after IQR outlier removal: 0.8025
```

Ridge and Lasso (alpha=10) gave **virtually identical** results (R² 0.5982 / 0.5977) — regularization wasn't the bottleneck, **data quality was**.

Outliers removed: **4,825 rows = 14.9%**.

</details>

---

### Q11. Project 3 — what's the task, the balance, and the AUCs?
<details><summary>Answer</summary>

**E-commerce churn** — binary classification, plus RFM clustering.

```
Class balance: 43/57 (mildly imbalanced)
ROC-AUC = 0.7615
PR-AUC  = 0.7761
```

Baseline P = 0.726, R = 0.763 (well balanced, so F1 ≈ arithmetic mean).

</details>

---

### Q12. Project 3 — threshold tuning result.
<details><summary>Answer</summary>

| | Baseline (0.50) | Tuned (0.38) | Δ |
|---|---|---|---|
| Recall | 0.7742 | 0.8579 | **+8.4 pp** |
| Precision | 0.7201 | 0.6904 | −3.0 pp |
| F1 | 0.7462 | 0.7651 | +1.9 pp |
| Accuracy | 0.7020 | 0.7020 | **0.0 pp** |

TP 463 → 513 (**+50 caught**), FP 180 → 230 (**+50 false alarms**) — a 1:1 trade in counts, **asymmetric in value**.

F1 peak was at **0.38** (F1 = 0.7651). Criterion used: *highest threshold with recall ≥ 0.85*.

</details>

---

### Q13. Project 3 — the K-Means k=3 clusters.
<details><summary>Answer</summary>

| Cluster | Recency | Frequency | Monetary | Size |
|---|---|---|---|---|
| 0 Regulars | 169.06 | 7.47 | $3,031 | 3,053 (57.5%) |
| 1 Lapsed | 476.43 | 2.22 | $772 | 2,207 (41.5%) |
| 2 B2B whales | 111.19 | 126.52 | **$141,494** | **21 (0.4%)** |

Total = **5,281 customers**. Inertia at k=3 = **6,493.96**. Silhouette = **0.532** (reasonable band, inflated by the whales).

</details>

---

### Q14. Project 3 — the elbow numbers.
<details><summary>Answer</summary>

| k | Inertia | % drop |
|---|---|---|
| 2 | 10,758.40 | — |
| **3** | **6,493.96** | **−39.6%** |
| 4 | 4,655.80 | −28.3% |
| 5 | 3,538.74 | −24.0% |
| 6 | 2,803.96 | −20.8% |
| 7 | 2,276.42 | −18.8% |
| 8 | 1,961.20 | −13.8% |

k=2→3 drop is **2.3× the next-biggest**. But it's **outlier-driven** (the 21 whales).

</details>

---

### Q15. Project 3 — DBSCAN result.
<details><summary>Answer</summary>

`min_samples = 6` (= 2 × 3 RFM features), `eps = 0.3` read off the k-distance knee.

```
1 cluster, 125 noise points
= 5,156 in cluster (97.6%) vs 125 noise (2.4%)
```

The cluster count **never moved off 1** at any `eps`. Every top spender ($456k, $426k, $294k, $229k, $176k) → `dbscan = -1`.

</details>

---

### Q16. The training-serving skew numbers.
<details><summary>Answer</summary>

```
BEFORE FIX: grade C → 0.188 ; grade G → 0.188   (identical — grade ignored)
AFTER FIX:  grade C → 0.217 (WILL NOT DEFAULT)
            grade G → 0.625 (WILL DEFAULT)      ← verdict flipped
```

Cause: `LabelEncoder().fit_transform()` at predict time collapsed a single applicant's grade to 0 (= grade A).
Fix: shared `LOAN_GRADE_MAP = {"A":0,...,"G":6}` in `src/config/constants.py`.

**Raw input fields: 11 · trained features: 17.**

</details>
