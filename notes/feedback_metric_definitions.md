---
name: User inverts FN/FP and P/R when tired — use mnemonics
description: Recurring confusion pattern when user is tired or rushed; specific mnemonics that fixed it
type: feedback
originSessionId: 886116a9-17ef-4fbf-91e4-407a76e68cb1
---
# Recurring confusion: FN/FP and Precision/Recall inversions

When the user is tired or rushed (he flagged "I was sleepy"), he tends to:
1. **Swap FN and FP** in scenario reasoning (e.g., describing FN with the actual=negative side)
2. **Invert precision and recall definitions** — describing the *complement* (error rate) instead of the metric itself
3. **Swap which thing maps to which value in any two-item pairing** — e.g. on 2026-05-27 said "`predict_proba` gets `int` and `predict` gets `float`" (backwards: probability `0.73`→float, class `0/1`→int). Same inversion reflex, non-metric context. Here it was dangerous: `int(0.73)→0` silently destroys the probability.
4. **Invert the direction of a parameter's effect** — on 2026-05-28 said "shrinking eps creates more clusters" in DBSCAN (backwards: tiny eps means no point has enough neighbors in its ε-ball to be core → no cores → no clusters → everyone labeled noise). The empirical data already showed it (eps=0.02 → 3041 noise points) but he reached for the K-Means analogy ("more granularity → more clusters") instead. Fix: anchor on the *mechanism* before stating the direction — "what happens inside one ε-ball at this value?" not "what happens to clusters overall?"
5. **Invert an inequality when describing an edge case** — on 2026-05-28 wrote "`a < b`" while describing silhouette = -1 (misassigned point closer to rival than own cluster). Correct: misassigned → distance to own (a) > distance to rival (b) → a > b. Same reflex as FN/FP — the abstract sentence is right but the symbolic translation flips. Fix: write down what each variable is in concrete terms ("a = distance to own = should be larger here") *before* writing the inequality.

## Why
He's not weak on the underlying concepts — he gets them right when prompted to slow down. The errors are pattern-matching slips ("the negative-class one is FN," "precision is about being wrong") rather than misunderstandings.

## How to apply
When introducing or reviewing classification metrics with this user, lead with the mnemonics, not the formulas:

**For FN/FP:**
- The N/P letter tells you what the **model predicted**, not what reality is.
- **FN = MISS** (model missed a real positive)
- **FP = FALSE ALARM** (model raised a false flag)

**For Precision/Recall:**
- Both have **TP on top** → both measure what the model got **RIGHT**, not wrong.
- Numerator difference: precision = TP / "everything I flagged" (right column), recall = TP / "everything actually positive" (bottom row).

**When he describes a metric:** check whether his sentence matches the **numerator** of the formula. If he describes "did not default" or "didn't catch," he's describing the complement (the error), and the answer is inverted.

**When in doubt, do this micro-check:** ask him to read the formula, point at TP, and ask "is this measuring what the model got right or wrong?"

**For any two-item A-maps-to-X pairing (generalizes the reflex):** when he assigns two things to two values (which type, which code, which label), have him **anchor to the concrete instance before stating the mapping** — e.g. "`0.73` has a decimal → float; `0/1` are whole → int." Don't accept the abstract pairing ("proba is int") at face value when he's moving fast; make him point at a real value first. Catch it especially when the wrong mapping is *destructive but silent* (`int(0.73)→0`).