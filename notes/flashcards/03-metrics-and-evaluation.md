# Deck 03 — Metrics & Evaluation

> 18 cards · Source: `concepts.md` Week 1 §8–9, Week 2 Day 4, Week 2 Day 5 sharpenings

---

### Q1. Define accuracy, precision, recall, F1 in one line each.
<details><summary>Answer</summary>

- **Accuracy** — % of all predictions that were correct. *Misleading on imbalanced data.*
- **Precision** — when the model says "default", how often is it right? *High precision = few false alarms.*
- **Recall** — out of all actual defaulters, how many did we catch? *High recall = catches more real defaulters.*
- **F1** — harmonic mean of precision and recall: `2PR / (P + R)`

</details>

---

### Q2. Draw the confusion matrix and label all four cells.
<details><summary>Answer</summary>

```
                Predicted NO      Predicted YES
Actual NO   →   True Negative     False Positive
Actual YES  →   False Negative    True Positive
```

Project 1 balanced model:
```
TN = 4,643   correctly said no default
FP =   430   wrongly flagged as default
FN =   321   MISSED actual defaulters  ← most costly
TP = 1,090   correctly caught defaulters
```

</details>

---

### Q3. What's the mnemonic that stops you flipping FP and FN?
<details><summary>Answer</summary>

> **The N/P in FN/FP tells you what the MODEL PREDICTED, not what reality is.**

- **F**alse **N**egative = predicted **N**egative, was wrong → reality was positive → **MISS**
- **F**alse **P**ositive = predicted **P**ositive, was wrong → reality was negative → **FALSE ALARM**

```
FN = MISS
FP = FALSE ALARM
```

**Anchor 2:** "TP on top" — TP and FP are the row where the *model fired the alarm*.

</details>

---

### Q4. ⚠️ Sharpening — describe a False Positive correctly.
<details><summary>Answer</summary>

**Slip:** *"FP is how many defaulters the model falsely classified."* ❌

**Fix:** A False Positive is a **NON-defaulter falsely flagged AS a defaulter**. The first word (`Positive`) is what the *model* said; the actual label is the opposite.

| | Model says default (1) | Model says no default (0) |
|---|---|---|
| **Actually default (1)** | TP — caught it | **FN — MISS** |
| **Actually no default (0)** | **FP — FALSE ALARM** | TN — correctly cleared |

</details>

---

### Q5. Why does recall matter more than accuracy in credit risk?
<details><summary>Answer</summary>

```
Missing a defaulter = bank gives loan = person can't pay = bank loses the money
False alarm         = good customer rejected = bank loses interest revenue
```

Missing a defaulter is **far more costly** → prioritise recall.

```
Original model: recall 65% (missed 499)
Balanced model: recall 77% (missed 321)  ← chosen
```

**Interview answer:** *"I prioritised recall over accuracy because in credit risk missing a defaulter is more costly than a false alarm. The balanced model catches 77% of defaulters vs 65%, at a slight cost to overall accuracy — 88% vs 91%."*

</details>

---

### Q6. State the general principle for choosing a metric.
<details><summary>Answer</summary>

> **"Optimise the error you can't afford."**

Then ask: *"Is a MISS worse, or a FALSE ALARM worse?"*

</details>

---

### Q7. For each scenario, which error is costly — and why?
<details><summary>Answer</summary>

| Scenario (positive =) | Costly error | Why |
|---|---|---|
| Credit risk (defaulter) | **FN — miss** | Lend to a defaulter → real money lost. FP only costs interest revenue. |
| Spam filter (spam) | **FP — false alarm** | Real email marked spam → user misses a job offer. FN → user hits delete. |
| Cancer screening (cancer) | **FN — miss** | Miss real cancer → patient dies. FP → biopsy, anxious week, cleared. |
| Criminal justice (guilty) | **FP — false alarm** | Innocent person jailed. *Blackstone: "better ten guilty escape than one innocent suffer."* |

**Pattern:** miss costs lives or money → optimise **recall**. False alarm costs trust or freedom → optimise **precision**.

</details>

---

### Q8. Which levers raise recall, and which raise precision?
<details><summary>Answer</summary>

| Want to reduce | Optimise | Levers |
|---|---|---|
| Misses (FN) | Recall ↑ | `class_weight='balanced'`, **lower** threshold, oversample minority (SMOTE) |
| False alarms (FP) | Precision ↑ | **Higher** threshold, stricter decision boundary |

</details>

---

### Q9. Why is F1 the HARMONIC mean and not the arithmetic mean?
<details><summary>Answer</summary>

Because the harmonic mean is **dominated by the smaller value** — it punishes imbalance.

Model with precision 99%, recall 1% (useless — catches 1% of defaulters):

| Metric | Calculation | Result |
|---|---|---|
| Arithmetic | (0.99 + 0.01) / 2 | **0.50** ← "looks OK" |
| Harmonic (F1) | 2(0.99)(0.01)/(0.99+0.01) | **0.0198** ← "this is trash" |

> **F1 demands BOTH precision and recall to be high. If either is weak, F1 is weak.**

</details>

---

### Q10. Write F1 in the form that shows *why* it's harmonic.
<details><summary>Answer</summary>

```
F1 = 2 · P · R / (P + R)

              2
F1 = ──────────────────
       1/P  +  1/R
```

The second form makes it clear: invert each value, average the inverses, invert the result. **Inverting blows up small values**, so a tiny P or R dominates the calculation.

</details>

---

### Q11. What gaming does F1 protect you from?
<details><summary>Answer</summary>

- Predict "default" for **everyone** → recall 100%, precision ≈ base rate 22%. Arithmetic ≈ 61%, **F1 ≈ 36%**
- Predict "default" for **only the single most certain case** → precision ≈ 100%, recall ≈ 0%. Arithmetic ≈ 50%, **F1 ≈ 0%**

Both models are useless. F1 calls them useless; the arithmetic mean lets them pass.

</details>

---

### Q12. When does F1 ≈ the arithmetic mean?
<details><summary>Answer</summary>

When P and R are **close**. Project 3: P = 0.726, R = 0.763 → arithmetic 0.745, F1 0.744 — almost identical.

**The harmonic–arithmetic gap only widens when P and R diverge.** That's the whole point of F1.

</details>

---

### Q13. What do ROC and PR curves plot?
<details><summary>Answer</summary>

**ROC curve:** TPR (recall) vs FPR at every threshold
- TPR = TP / (TP + FN) → recall
- FPR = FP / (FP + TN) → "of all real negatives, how many did I falsely flag"

**PR curve:** precision vs recall at every threshold.

**AUC** = area under the curve, range [0, 1]. PR-AUC is also called **Average Precision**.

</details>

---

### Q14. What are the random baselines for ROC-AUC and PR-AUC?
<details><summary>Answer</summary>

```python
roc_baseline = 0.5              # always — the diagonal
pr_baseline  = y_test.mean()    # the BASE RATE of the positive class
```

⚠️ **Sharpening:** the PR baseline is `y_test.mean()`, **NOT** `y_test.min()`. With labels {0,1}, `.min()` is just 0.

> *A "random" PR classifier on a 22%-positive dataset gets PR-AUC ≈ 0.22, not 0.5. The PR floor moves with imbalance — that's why PR-AUC is harsher on rare-positive problems.*

</details>

---

### Q15. Why does PR-AUC matter more than ROC-AUC for imbalanced data?
<details><summary>Answer</summary>

With 1% positives, negatives massively dominate, so **FPR stays low even for a bad model** — the ROC curve looks deceptively good. The PR curve doesn't lie: **precision tanks the moment you try to catch any real positives.**

**Rule of thumb:**
- Balanced (50/50) → ROC-AUC is fine
- Imbalanced (≥80/20) → prefer PR-AUC

Project 3 (43/57): ROC-AUC 0.7615, PR-AUC 0.7761 — report both.

</details>

---

### Q16. Explain 77% recall to a non-technical stakeholder.
<details><summary>Answer</summary>

**Bad (jargon):** "Our model has 77.39% recall on the positive class."
**Better:** "Our model identifies 77% of defaulters."
**Best:**

> *"Out of every 100 people who would have actually defaulted, our model correctly catches about 77 of them — so the bank can reject those applications before issuing a loan. The remaining 23 still slip through, get approved, and become losses on the books."*

**Why it wins:** concrete count ("out of every 100") · names the action ("reject those applications") · names the consequence ("losses on the books") · zero jargon.

**Template:** *"Out of every 100 [actual positives], our model catches about [recall%]. The remaining [100−recall%] slip through and [business consequence]."*

</details>

---

### Q17. Your manager says 88% accuracy isn't good enough for production. What do you say?
<details><summary>Answer</summary>

*"Accuracy alone isn't the right metric here. For credit risk, recall on defaulters matters more — missing a defaulter costs the bank far more than a false alarm. The model achieves 77.39% recall on defaulters. To push recall higher I can lower the classification threshold from 0.5 to 0.3 — that catches more defaulters but generates more false alarms too. The business decides that tradeoff."*

</details>

---

### Q18. Why should you never use accuracy as the deciding metric on asymmetric-cost problems?
<details><summary>Answer</summary>

**Accuracy collapses 4 confusion-matrix cells into 1 number and throws away the tradeoff.**

Project 3 — thresholds 0.38 and 0.50 gave **identical accuracy (0.702)** but radically different behaviour:

| | 0.38 | 0.50 |
|---|---|---|
| Accuracy | 0.702 | 0.702 |
| Recall | 0.858 | 0.774 |
| Precision | 0.690 | 0.720 |
| Churners caught | **513** | 463 |
| Churners missed | **85** | 135 |

Use precision/recall/F1 weighted by business cost instead.

</details>
