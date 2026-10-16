# Deck 04 — Threshold Tuning

> 16 cards · Source: `concepts.md` Week 2 Day 4 (cont.), Week 2 Day 5 sharpenings

---

### Q1. What is a threshold, in one sentence?
<details><summary>Answer</summary>

> **"The threshold is the dial that decides where the model's 'maybe' becomes 'yes'."**

The model produces probabilities (`predict_proba`); the threshold is the **rule applied to those probabilities** to produce a hard prediction.

```
probability → [threshold rule] → prediction → [compare to truth] → P/R/F1
```

</details>

---

### Q2. Does changing the threshold retrain the model?
<details><summary>Answer</summary>

**No.** The probabilities stay exactly the same. Only the **cut-point** changes.

</details>

---

### Q3. ⚠️ Sharpening — is a threshold of 0.38 the same as 0.38%?
<details><summary>Answer</summary>

**No.** `0.38` is **not** 0.38%. It's the cutoff applied to `predict_proba`:

> *"If the model thinks there's at least a **38% chance** this customer churns, flag them."*

</details>

---

### Q4. What happens at threshold 0.0 and threshold 1.0?
<details><summary>Answer</summary>

| Threshold | Behaviour | Recall | Precision |
|---|---|---|---|
| **0.0** | flag everyone | 1.0 | base rate of positives |
| **1.0** | flag nobody | ~0.0 | undefined (sklearn calls it 1.0) |

Every threshold lives between these two extremes — tuning is just sliding the dial.

</details>

---

### Q5. ⚠️ Common intuition trap — "low threshold = strict = high precision". True or false?
<details><summary>Answer</summary>

**FALSE — it's the opposite.**

```
Low threshold = LOOSE net → high recall, LOW precision
High threshold = STRICT net → high precision, LOW recall
```

</details>

---

### Q6. As the threshold rises, how do TP / FN / FP / TN move?
<details><summary>Answer</summary>

| As threshold ↑ | Direction | Why |
|---|---|---|
| TP | ↓ | fewer flagged → catch fewer real positives |
| FN | ↑ | more real positives missed |
| FP | ↓ | fewer false alarms |
| TN | ↑ | more correct rejections |

**Conservation law:** `TP + FN` is constant (= total positives) and `FP + TN` is constant (= total negatives). The threshold doesn't change reality — it just shuffles each customer into a different cell.

</details>

---

### Q7. Can any threshold raise both precision and recall?
<details><summary>Answer</summary>

**No.** They move in **opposite directions**. The model only has so much signal — the threshold just decides how you spend it.

</details>

---

### Q8. Is F1 monotonic in the threshold? Where does it peak?
<details><summary>Answer</summary>

**No — F1 forms a bell curve.** It rises, peaks somewhere (usually **not** at 0.5), then falls.

Project 3 sweep:
```
0.10 → 0.7498
0.20 → 0.7563
0.30 → 0.7617
0.38 → 0.7651   ← F1 peak
0.50 → 0.7462
0.70 → 0.6781
0.90 → 0.4025
```

</details>

---

### Q9. Why not just use 0.5?
<details><summary>Answer</summary>

*"0.5 is sklearn's default cut-point for argmax, but it's only optimal when (a) classes are balanced, (b) FP and FN cost the same, and (c) you have no specific business target. None of those held in Project 3 — classes are 43/57, missing a churner costs more than a false retention email, and the business wanted ≥85% of churners caught. So I tuned down to 0.38."*

</details>

---

### Q10. Give the reusable threshold-tuning workflow (9 steps).
<details><summary>Answer</summary>

```
1. Train the model normally (fit on X_train, y_train)
2. Get probabilities on test: y_proba = model.predict_proba(X_test)[:, 1]
3. Plot ROC + PR curves (visual context)
4. precision_recall_curve(y_test, y_proba) → prec_arr, rec_arr, thresh_arr
5. Pick a selection criterion driven by BUSINESS COST:
     - "highest threshold with recall ≥ X"     (recall-bias)
     - "argmax of F1"                          (balanced)
     - "highest threshold with precision ≥ Y"  (precision-bias)
6. Find the threshold satisfying the criterion
7. Document the decision (criterion + threshold + lift)
8. Save the threshold as an artifact JSON in the TRAINING PIPELINE (not the notebook)
9. Prediction pipeline loads it: (proba >= threshold).astype(int)
```

</details>

---

### Q11. Write the "recall ≥ target" selection code — and explain the two gotchas.
<details><summary>Answer</summary>

```python
target_recall = 0.85
mask = rec_arr[:-1] >= target_recall    # slice to align with thresh_arr
valid_indices = np.where(mask)[0]
last_idx = valid_indices[-1]            # highest threshold meeting the bar
chosen_threshold = thresh_arr[last_idx]
```

**Why `[:-1]`:** `precision_recall_curve` returns `prec`/`rec` of length **N+1** but `thresholds` of length **N**. The last precision/recall pair has no associated threshold — slice to align.

**Why the HIGHEST threshold meeting the bar:** you want the **strictest** model that still hits the recall target. Lower thresholds also meet it but waste precision unnecessarily.

</details>

---

### Q12. What was the cost of the 0.50 → 0.38 move in Project 3?
<details><summary>Answer</summary>

| | Baseline (0.50) | Tuned (0.38) | Δ |
|---|---|---|---|
| Recall | 0.7742 | 0.8579 | **+8.4 pp** |
| Precision | 0.7201 | 0.6904 | −3.0 pp |
| F1 | 0.7462 | 0.7651 | +1.9 pp |
| Accuracy | 0.7020 | 0.7020 | 0.0 pp |

Confusion shift: **TP 463 → 513 (+50 caught), FP 180 → 230 (+50 false alarms)** — roughly a **1:1 trade**. As you push lower (toward 0.1) the trade gets worse: TP gains slow, FP keeps climbing.

</details>

---

### Q13. ⚠️ Sharpening — was the 0.50 → 0.38 trade "equal"?
<details><summary>Answer</summary>

**No — it's ASYMMETRIC in our favour. That's exactly why it's worth it.**

```
Recall +8.4pp × HIGH FN cost (lost customer, lost LTV)
            >>
Precision −3.0pp × LOW FP cost (one wasted retention email)
```

A "fair" 1-for-1 trade only makes sense when FN and FP cost the same. **They don't.** Cost asymmetry → recall is more valuable → lowering the threshold is a strict win, *before* F1 even confirms it numerically.

</details>

---

### Q14. ⚠️ Sharpening — mechanically, why did F1 go UP even though precision dropped?
<details><summary>Answer</summary>

Not "because 0.38 was the optimal threshold" — that restates the conclusion. **Plug into F1 = 2PR/(P+R):**

| Threshold | P | R | F1 |
|---|---|---|---|
| 0.50 | 0.720 | 0.774 | 2(0.720)(0.774)/1.494 = **0.746** |
| 0.38 | 0.690 | 0.858 | 2(0.690)(0.858)/1.548 = **0.765** |

The numerator (P × R) climbed because **recall +8.4pp outweighed precision −3.0pp**; the denominator climbed less. Result: F1 ↑.

> **One-liner:** *F1 punishes imbalance, not change. Both metrics stayed in 0.69–0.86, so F1 just tracked the net upward movement.*

</details>

---

### Q15. How do you pick a threshold from business cost?
<details><summary>Answer</summary>

The threshold is a **business decision, not a math decision.** The model gives you the tradeoff curve; you pick the point.

| Cost of the action | Threshold | Logic |
|---|---|---|
| ~Free (email) | 0.1–0.2 | catch 95–98%, FPs cost nothing |
| Cheap (coupon) | 0.3–0.4 | balance recall and precision |
| Moderate (phone call) | 0.5–0.6 | default zone |
| Expensive (concierge) | 0.7+ | only act on highly confident flags |

**Project 3:** chose 0.38 — retention email is cheap → optimise recall → target ≥0.85 recall → take the highest threshold meeting it.

</details>

---

### Q16. `rf.predict()` vs `(proba >= 0.5)` — what's the subtle difference?
<details><summary>Answer</summary>

- `rf.predict()` uses **argmax**, which for binary equals `p1 > 0.5` (**strictly greater**)
- `(y_proba_pos >= 0.5)` uses **`>=`**

They differ when `p1 == 0.5` exactly:
```
rf.predict()   → tie goes to class 0
manual >= 0.5  → tie goes to class 1
```

For Random Forests ties at 0.5 are common (50/100 trees each side). In Project 3 the gap was ~7 customers:

| Source | TP | Recall | Precision |
|---|---|---|---|
| `rf.predict()` | 456 | 0.7625 | 0.7261 |
| Manual `>= 0.5` | 463 | 0.7742 | 0.7201 |

**For lift comparisons** use the manual sweep baseline (same code path, apples-to-apples). **For the deployment story** mention `rf.predict()` if comparing to legacy behaviour.

</details>
