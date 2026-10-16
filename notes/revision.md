---
name: Master Revision File
description: Weekend revision file — full theory refresh of all completed topics, indexed for fast recall before interviews
type: project
originSessionId: 886116a9-17ef-4fbf-91e4-407a76e68cb1
---
# Master Revision File

## Purpose

This is your **weekend revision dashboard.** Every Saturday or Sunday, walk through the topics covered so far and refresh them. Goal: keep all concepts interview-ready, not just freshly-learned ones.

**Format:**
- Master index of all concepts covered to date (linked to `concepts.md` for depth)
- Active week's full theory inline for quick refresh after gaps
- Quick-recall cheat sheets for last-minute review

**How to use:**
1. Open this file Saturday morning
2. Read through the index — anything you can't summarize in 1 sentence, click into `concepts.md` and re-read
3. Read the **Active Refresh** section in full (current week's topics)
4. Do `revision_practice.md` (10 Q's mixed topics) right after for retrieval practice

---

## Weekend Revision Routine

```
Saturday (60-90 min):
  - Read the Master Index (this file)
  - Identify rusty topics → re-read in concepts.md
  - Read the Active Refresh section in full
  - Take 10 questions from revision_practice.md

Sunday (30 min):
  - Quick re-skim of any topic that tripped you up Saturday
  - Practice 1 interview answer out loud (pick any concept)
```

---

## Master Index — Concepts by Week

### Month 1 — Foundations (✅ Complete)

| Topic | One-line summary | Link |
|---|---|---|
| 5 EDA Questions | What/clean/look/pattern/fix | [concepts.md §1](concepts.md) |
| Median vs Mean Imputation | Median resists outliers; use for financial data | [concepts.md §2](concepts.md) |
| Label vs One-Hot Encoding | Label = ordered, OHE = unordered | [concepts.md §3](concepts.md) |
| StandardScaler | Mean=0, Std=1; needed for SVM, LR, NN, KNN; not for tree models | [concepts.md §4](concepts.md) |
| Train/Test Split | Hold-out test set + stratify for imbalance | [concepts.md §5](concepts.md) |
| Random Forest | Bagging of decision trees; reduces variance | [concepts.md §6](concepts.md) |
| `class_weight='balanced'` | Auto-weight minority class inversely to frequency | [concepts.md §7](concepts.md) |
| Recall, Precision, F1, Accuracy | Trade-offs; when to use which | [concepts.md §8](concepts.md) |
| Confusion Matrix | TP, FP, FN, TN → derived metrics | [concepts.md §9](concepts.md) |
| Saving the Scaler | Train and test must use *same* scaler — pickle it | [concepts.md §10](concepts.md) |
| Correlation | Linear relationship strength; -1 to 1 | [concepts.md §11](concepts.md) |
| Logging vs Print | Logger has levels, timestamps, persistence | [concepts.md §12](concepts.md) |
| Pickle vs JSON | Pickle = Python objects, JSON = portable data | [concepts.md §13](concepts.md) |
| Logistic Regression | Linear classifier; sigmoid; needs scaling | [concepts.md §LR](concepts.md) |
| XGBoost | Gradient boosting; sequential trees fix prior mistakes | [concepts.md §XGB](concepts.md) |
| Cross-Validation (KFold, StratifiedKFold) | More robust than single split; preserves class balance | [concepts.md §CV](concepts.md) |
| Hyperparameter Tuning (GridSearchCV) | Exhaustive search over param grid with CV | [concepts.md §GridCV](concepts.md) |
| Pipelines + Data Leakage | Single object: scaler+model; prevents test info leaking into train | [concepts.md §Pipeline](concepts.md) |

### Month 1 → Project 2 (Loan Amount Prediction — Regression)

| Topic | One-line summary | Link |
|---|---|---|
| Classification vs Regression | Classify discrete vs predict continuous | [concepts.md §C-vs-R](concepts.md) |
| Linear Regression | y = mx + b; minimizes MSE | [concepts.md §LinR](concepts.md) |
| MAE / MSE / RMSE / R² | Different penalty profiles for errors | [concepts.md §RegMetrics](concepts.md) |
| Ridge Regression (L2) | Adds α·Σβ² penalty → shrinks coefficients smoothly | [concepts.md §Ridge](concepts.md) |
| Lasso Regression (L1) | Adds α·Σ|β| penalty → can zero out coefficients (feature selection) | [concepts.md §Lasso](concepts.md) |
| Alpha (regularization strength) | Higher α = more shrinkage = simpler model | [concepts.md §Alpha](concepts.md) |

### Month 2 Week 1 (✅ Complete)

| Topic | One-line summary | Link |
|---|---|---|
| Overfitting | Memorizes training, fails on test; gap between train/test perf | [concepts.md §OF](concepts.md) |
| Underfitting | Both train and test bad; model too simple | [concepts.md §UF](concepts.md) |
| Bias-Variance Tradeoff | Bias = wrong assumptions; Variance = noise sensitivity | [concepts.md §BV](concepts.md) |
| Model Selection | Choose by business metric on CV, not single split | [concepts.md §MS](concepts.md) |
| SVM (Support Vector Machine) | Max-margin classifier; kernel trick for non-linear | [concepts.md §SVM](concepts.md) |
| SVM C parameter | Inverse regularization — high C = tight fit, low C = soft margin | [concepts.md §SVM-C](concepts.md) |
| SVM Kernels (RBF, linear, poly) | Linear for high-dim, RBF for non-linear, poly rare | [concepts.md §SVM-K](concepts.md) |
| SVM Gamma | RBF kernel "reach" — high gamma = local, low = global | [concepts.md §SVM-G](concepts.md) |
| Naive Bayes | Bayes theorem + independence assumption; fast but assumes uncorrelated features | [concepts.md §NB](concepts.md) |
| Why NB underperforms on financial data | Independence assumption fails — financial features correlate | [concepts.md §NB-fail](concepts.md) |

### Month 2 Week 2 (🟡 In Progress)

| Topic | One-line summary | Link |
|---|---|---|
| Outliers (IQR, Z-score) | IQR-based: outside Q1−1.5·IQR or Q3+1.5·IQR | [concepts.md §Outliers](concepts.md) |
| Feature Engineering | Domain-driven new features; e.g., income_per_year_emp | [concepts.md §FE](concepts.md) |
| The +1 Trick | Avoid div-by-zero and overflow with `(numerator)/(denominator+1)` | [concepts.md §+1](concepts.md) |
| Data Leakage in Feature Engineering | Don't use target variable in features (e.g., loan_to_income from a target var) | [concepts.md §FE-leak](concepts.md) |
| Prediction Pipeline (Regression vs Classification) | Different evaluation but same architectural pattern | [concepts.md §PredPipe](concepts.md) |
| Class Imbalance | When one class dominates; use class_weight or SMOTE | [concepts.md §Imbalance](concepts.md) |
| SMOTE (Synthetic Minority Oversampling) | Synthesize minority samples by interpolating between near neighbors | [concepts.md §SMOTE](concepts.md) |
| SMOTE vs class_weight | class_weight wins for mild imbalance; SMOTE for severe (90/10+) | [concepts.md §SMOTE-vs-CW](concepts.md) |
| imblearn.Pipeline vs sklearn.Pipeline | Use imblearn when SMOTE included (fit-only on train); sklearn otherwise | [concepts.md §imblearn](concepts.md) |
| **Day 4: F1 Harmonic Mean** | Harmonic punishes imbalance — protects against gaming a single metric | See Active Refresh below |
| **Day 4: Business Cost Asymmetry** | "Optimize the error you can't afford" — FN vs FP cost differs by domain | See Active Refresh below |
| **Day 4: Recall Translation for Stakeholders** | Concrete catch rate + miss rate + business consequence | See Active Refresh below |
| **Day 4: predict_proba & Threshold** | Default 0.5 is arbitrary; tune for business goal | See Active Refresh below |
| **Day 4: ROC-AUC** | TPR vs FPR; insensitive to imbalance | See Active Refresh below |
| **Day 4: PR-AUC** | Precision vs Recall; sensitive to imbalance, more honest for imbalanced data | See Active Refresh below |
| **Day 4: ROC vs PR — when to use which** | Balanced data → ROC; imbalanced → PR | See Active Refresh below |
| **Day 4: Threshold Tuning Workflow** | Get probas → sweep thresholds → pick by business target | See Active Refresh below |

---

## Active Refresh — Week 2 Day 4 (Metrics Deep Dive)

### 1. Confusion Matrix Layout

```
                      PREDICTED
                  Negative    Positive
                ┌──────────┬──────────┐
   Negative     │    TN    │    FP    │   ← Actual = 0
                ├──────────┼──────────┤
   ACTUAL       │    FN    │    TP    │   ← Actual = 1
   Positive     └──────────┴──────────┘
```

- Rows = actual class; Columns = predicted class
- Diagonal = correct (TN, TP); Off-diagonal = errors (FP, FN)

### 2. The Four Cells — Mnemonic

```
FN = MISS              (model predicted N, was wrong → reality was P)
FP = FALSE ALARM       (model predicted P, was wrong → reality was N)
```

The **N**/**P** in FN/FP tells you what the **model predicted**, not reality.

### 3. Precision, Recall, F1

Both have **TP on top → both measure what model got RIGHT.**

```
Precision = TP / (TP + FP)        → "of what I flagged, how many were right?"
Recall    = TP / (TP + FN)        → "of what's actually positive, how many did I catch?"
F1        = 2 · P · R / (P + R)   → harmonic mean (punishes imbalance)
```

### 4. Why F1 is Harmonic, not Arithmetic

Harmonic mean **pulls toward the smaller value** — protects from gaming one metric.

| P=0.99, R=0.01 | Result |
|---|---|
| Arithmetic mean | 0.50 ("looks fine") |
| Harmonic mean (F1) | 0.0198 (honest — model is useless) |

### 5. Business Cost Asymmetry

| Scenario | Costlier | Why | Optimize |
|---|---|---|---|
| Credit risk | FN (miss) | Lend to defaulter → real money lost | Recall ↑ |
| Spam filter | FP (false alarm) | Real email lost in junk | Precision ↑ |
| Cancer screening | FN (miss) | Patient dies | Recall ↑ |
| Criminal justice | FP (false alarm) | Innocent jailed | Precision ↑ |

**Pattern:** Miss costs lives/money → recall. False alarm costs trust/freedom → precision.

### 6. Recall Translation for Stakeholders

> "Out of every 100 [actual positives], our model catches about [recall%]. The remaining [100−recall%] slip through and [business consequence]."

Project 1 example:
> "Out of every 100 people who would have actually defaulted, our model correctly catches about 77 of them — so the bank can reject those applications before issuing a loan. The remaining 23 still slip through, get approved, and become losses on the books."

### 7. predict_proba & The Decision Threshold

```python
y_proba_pos = model.predict_proba(X)[:, 1]    # P(positive class)
y_pred = (y_proba_pos >= 0.5).astype(int)     # default threshold 0.5
```

**Threshold 0.5 is arbitrary.** Lower → more positives flagged → ↑recall, ↓precision. Higher → stricter → ↓recall, ↑precision.

### 8. ROC Curve & ROC-AUC

- **X-axis:** FPR = FP / (FP + TN)
- **Y-axis:** TPR = recall
- Sweep threshold 1.0 → 0.0, plot points
- **ROC-AUC** = area under curve = single number
- **Geometric meaning:** P(random positive scores higher than random negative)

| AUC | Quality |
|---|---|
| 1.0 | Perfect |
| 0.9+ | Excellent |
| 0.8-0.9 | Good |
| 0.7-0.8 | Fair |
| 0.5 | Random |
| <0.5 | Worse than random (likely flipped labels) |

### 9. PR Curve & PR-AUC

- **X-axis:** Recall
- **Y-axis:** Precision
- Same idea — sweep threshold
- **PR-AUC** = area under curve = single number, higher = better
- **No TN in any of its components** → focuses on positive class

### 10. ROC-AUC vs PR-AUC

| Aspect | ROC-AUC | PR-AUC |
|---|---|---|
| Uses TN? | Yes (in FPR) | No |
| Sensitive to class imbalance? | No | Yes |
| Best for | Balanced data | Imbalanced data |

**Rule:**
- ~50/50 (Project 3 = 43/57) → ROC-AUC fine
- 80/20+ (Project 1 = 78/22) → **prefer PR-AUC**

**Why ROC misleads on imbalance:** FP / (FP+TN) — huge TN denominator masks bad precision. PR-AUC catches it.

### 11. Threshold Tuning Workflow

```python
from sklearn.metrics import precision_recall_curve

# 1. Get probabilities
y_proba = model.predict_proba(X_test)[:, 1]

# 2. Compute P, R at every threshold
precision, recall, thresholds = precision_recall_curve(y_test, y_proba)

# 3. Plot
plt.plot(recall, precision)

# 4. Pick threshold by business goal
#    - "Need recall ≥ 0.85" → find that threshold
#    - "Maximize F1" → np.argmax(f1_scores)

# 5. Re-evaluate
y_pred_new = (y_proba >= chosen_threshold).astype(int)
print(classification_report(y_test, y_pred_new))

# 6. Save threshold as part of model artifact
```

---

## Quick Recall Cheat Sheet

```
Confusion Matrix:
  TN | FP
  FN | TP

Precision = TP / right column
Recall    = TP / bottom row
F1        = harmonic mean (2PR / P+R)

FN = MISS, FP = FALSE ALARM
Both metrics have TP on top → measure what's RIGHT

Cost asymmetry:
  Credit/Cancer → recall (miss is costly)
  Spam/Justice → precision (false alarm is costly)

Threshold:
  ↓ threshold → ↑recall, ↓precision
  ↑ threshold → ↓recall, ↑precision

ROC-AUC = balanced data
PR-AUC = imbalanced data
```

---

## Updates Log

- **2026-04-26**: File created. Day 4 Active Refresh added.
- *Future entries will append new active topics here as we progress.*
