# Deck 11 — Engineering Practices & Pipelines

> 14 cards · Source: `concepts.md` Week 1 §10–15, Week 2 Day 4, Engineering Milestone (2026-05-19)

---

### Q1. Logging vs print — why does it matter?
<details><summary>Answer</summary>

```
print()       → disappears, no record kept
logger.info() → saved to file + terminal, has timestamp + module name
```

Levels: `DEBUG → INFO → WARNING → ERROR → CRITICAL`

```python
logger = logging.getLogger(__name__)
# __name__ = module name → identifies WHICH FILE logged the message
```

</details>

---

### Q2. Pickle vs JSON — when do you use each?
<details><summary>Answer</summary>

```python
pickle.dump(object, f)   # binary objects (model, scaler)
json.dump(dict, f)       # human readable (metrics, feature lists, threshold)

pickle.load(f)           # restore binary object
json.load(f)             # restore dictionary
```

File modes:
```
wb = write binary    rb = read binary
w  = write text      r  = read text
```

</details>

---

### Q3. Notebook vs Pipeline — what belongs where?
<details><summary>Answer</summary>

> **Don't save production artifacts (model, scaler, threshold, metrics JSON) from notebook cells. Notebooks explore; pipelines persist.**

| Notebook (exploration) | Training Pipeline (production) |
|---|---|
| try things, plot, decide | re-train deterministically and save |
| document decisions in markdown | write all artifacts to `artifacts/` |
| reads → prints → screenshots | reads → trains → writes |
| `print()` is fine | `joblib.dump`, `json.dump` here |

**Why:** notebook artifacts are **orphans** — not tied to a reproducible run; they drift from what the pipeline actually produces; mixing exploration and production writes makes "source of truth" unclear.

**Signal to watch:** if you're typing `json.dump`, `joblib.dump`, `pickle.dump` or `to_csv` **inside a notebook cell** → **pause.** The pipeline should do this.

</details>

---

### Q4. What are the 8 steps of a prediction pipeline?
<details><summary>Answer</summary>

```
1. Load config          → src/config/config.yaml
2. Load input CSV       → pd.read_csv(args.predict)
3. Preprocess           → reuse preprocess() from training (same cleaning rules)
4. Feature engineer     → feature_engineer_predict()
5. Align features       → X = X[features.json column list]
6. Load model + predict → model.predict_proba(X)[:, 1]
7. Apply threshold      → y_pred = (y_proba >= chosen_threshold).astype(int)
8. Save CSV             → artifacts/predictions/predictions.csv
```

</details>

---

### Q5. Why are there TWO feature-engineering functions?
<details><summary>Answer</summary>

**`feature_engineer()` (training):**
- splits data on the churn window (last 90 days for label inference)
- builds **X AND y**

**`feature_engineer_predict()` (prediction):**
- **NO window split** — we don't know future behaviour at prediction time
- **NO churn label** — that's what the model produces
- returns `(X, customer_ids)` so predictions can be joined back to identity

**Interview anchor:** *"Training and prediction share **preprocessing** because cleaning is the same. **Feature engineering forks** because labels are training-only — at prediction time we have no future to inspect."*

</details>

---

### Q6. Why `predict_proba()` and not `predict()` in a prediction pipeline?
<details><summary>Answer</summary>

`.predict()` uses sklearn's **default 0.5 threshold internally** — it **ignores any threshold you tuned**.

```python
y_proba = model.predict_proba(X)[:, 1]   # column 1 = positive class
y_pred  = (y_proba >= chosen_threshold).astype(int)
```

Skip this and call `.predict()` → you silently revert to 0.5 and **all your threshold tuning is dead**.

</details>

---

### Q7. What does feature alignment do, and why does it matter?
<details><summary>Answer</summary>

A model trained on feature order `[Recency, Frequency, Monetary, avg_basket_size, is_uk]` will **misinterpret** a DataFrame whose columns are in a different order.

Save the training feature list as `features.json`, then at predict time:
```python
X = X[feature_columns]
```

Two things this does:
1. **reorders** columns to match training
2. **raises KeyError** if any expected feature is missing → **fail fast** instead of silent corruption

</details>

---

### Q8. What do you commit vs gitignore in an ML repo?
<details><summary>Answer</summary>

**Commit:**
- Code (`src/`)
- Configs (`config.yaml`)
- Small reference data
- **Metrics (`metrics.json`)** — keep visible for the README story

**Gitignore (regenerable from the pipeline):**
- Models (`*.pkl`)
- Logs (`artifacts/logs/`)
- Predictions (`artifacts/predictions/`)
- Plots, if large

**Interview anchor:** *"Anything the pipeline produces should be reproducible by running it. **The repo holds the recipe, not the leftovers.**"*

</details>

---

### Q9. You accidentally committed a generated file. How do you untrack it but keep it locally?
<details><summary>Answer</summary>

```bash
# 1. add the path to .gitignore
# 2. untrack it (keeps the local file)
git rm --cached artifacts/predictions/predictions.csv
# 3. commit + push
```

`git rm --cached` removes from the index only — the file stays on disk.

</details>

---

### Q10. What is the recurring "cross-step variable handoff" bug?
<details><summary>Answer</summary>

Hit **twice in one file in one session**:
- **Step 4 bug:** passed raw `df` to `feature_engineer_predict()` instead of `clean_df` → **skipped preprocessing entirely**
- **Step 6 bug:** passed raw `df` to `model.predict_proba()` instead of the aligned `X` → would **silently corrupt** predictions if the shapes happened to align

**Mitigation:** in a multi-step pipeline, the variable name **out of step N** is the variable name **into step N+1**. Don't reach back to the original raw variable mid-pipeline. Read each call's argument and trace it back to the most recent assignment.

</details>

---

### Q11. How do you verify a threshold is being applied correctly?
<details><summary>Answer</summary>

**Spot-check the boundary.** End-to-end run produced 5,281 predictions:

```
prob 0.38 → pred 1   (exactly at threshold, `>=` keeps it positive) ✓
prob 0.37 → pred 0   (one tick below) ✓
prob 0.41 → pred 1 ✓
prob 0.18 → pred 0 ✓
```

**The boundary check matters.** A silent off-by-one (`>` instead of `>=`, or loading the threshold as a dict instead of a float) would **only** show up when a prediction sits exactly on the threshold.

</details>

---

### Q12. Name the "returns a value, doesn't mutate" family of bugs.
<details><summary>Answer</summary>

These all **return** something and do nothing if you don't assign it:

```python
round(x, 3)              # → must reassign: x = round(x, 3)
km.fit(X)                # → returns the fitted ESTIMATOR, not inertia
df.sort_values('col')    # → returns a NEW frame
```

Related class-vs-instance trap:
```python
NearestNeighbors.fit(X)        # ❌ .fit is an INSTANCE method → X swallowed as self
nn = NearestNeighbors(...); nn.fit(X)   # ✅
```

</details>

---

### Q13. Python function fundamentals worth stating cleanly.
<details><summary>Answer</summary>

```python
def function_name(param: type) -> return_type:
    """Docstring explains what it does."""
    return result
```

- Parameters pass data **IN**; return sends data **OUT**
- `__name__` = current module name (use it for loggers)
- **Type hints** = professional code clarity
- Multiple returns: `return X, y, scaler` → unpack as `X, y, scaler = func()`

</details>

---

### Q14. Classification vs regression at prediction time — what changes in the code?
<details><summary>Answer</summary>

**Classification (Project 1 — credit risk):**
```python
predictions   = model.predict(df)          # 0 or 1
probabilities = model.predict_proba(df)    # probability 0–1
status = "WILL DEFAULT" if pred == 1 else "WILL NOT DEFAULT"
```

**Regression (Project 2 — loan amount):**
```python
predictions = model.predict(df)            # a dollar amount
# NO predict_proba — regression outputs a number, not a class
logger.info(f"Predicted loan amount: ${pred:,.2f}")
```

</details>
