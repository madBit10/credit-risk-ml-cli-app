# Deck 09 — Clustering (K-Means, Elbow, DBSCAN, Silhouette)

> 31 cards · Source: `concepts.md` Week 3 Days 1–3 (2026-05-14 → 05-26)

---

### Q1. Explain K-Means with the playground analogy.
<details><summary>Answer</summary>

300 kids running around a playground, all mixed up. Split them into 3 friend-groups — nobody's wearing a label, so you go by **where they're standing**.

1. **Plant 3 flags** randomly
2. **Send every kid to their nearest flag** → 3 groups form
3. **Move each flag to the middle of its kids**
4. Because flags moved, some kids are now closer to a different flag → **reassign**
5. Repeat until nothing changes

Flags = **centroids**. "Nearest flag" = **Euclidean distance**. Nothing moving = **convergence**.

**The big shift: no labels.** K-Means discovers groupings from the data's geometry — that's **unsupervised learning**.

</details>

---

### Q2. Write the Euclidean distance formula and the memory recipe.
<details><summary>Answer</summary>

```
distance(p, c) = √[ Σ (pᵢ − cᵢ)² ]
```

For RFM (n=3):
```
distance = √[ (R_p − R_c)² + (F_p − F_c)² + (M_p − M_c)² ]
```

This is **Pythagoras in n dimensions**. Recipe = **Subtract → Square → Sum → Square-root (SSSS)**.

**Why square?** (1) kills the minus signs — distance is never negative, (2) enables Pythagorean composition across axes.

</details>

---

### Q3. Why is scaling mandatory for K-Means?
<details><summary>Answer</summary>

K-Means is **distance-based**, and Euclidean distance is dominated by the feature with the **largest numeric range**.

| Feature | Range | Squared range |
|---|---|---|
| Recency | 0–365 | up to 133,225 |
| Frequency | 1–50 | up to 2,500 |
| Monetary | $5–$50,000 | up to **2.5 billion** |

Without scaling, **Monetary alone decides the clusters** — Recency and Frequency become mathematical dust.

> ⚠️ **Trap:** scaling is **not** about outliers. A feature with no outliers but a large range still dominates. Outliers are a separate problem (IQR/Z-score removal, or `RobustScaler`).

</details>

---

### Q4. What is WCSS / inertia, and which direction does K-Means push it?
<details><summary>Answer</summary>

```
WCSS = Σ_clusters Σ_points ‖p − c‖²
```

In English: *for every point, square its distance to its assigned centroid, then add them all up.*

```
Tight clusters   → small WCSS ✅
Sprawling clusters → big WCSS ❌
```

**K-Means MINIMISES WCSS.** Every iteration reduces it or leaves it unchanged — never increases — which is why convergence is guaranteed. Exposed as `km.inertia_`.

> ⚠️ Say **"minimises"** in an interview. "Pushes toward convergence" describes the *event*, not the *direction*.

</details>

---

### Q5. K-Means converges — but to what? And what are sklearn's two defences?
<details><summary>Answer</summary>

To a **LOCAL minimum**, not necessarily the global best. The result depends on the initial centroid positions — bad luck on init → stuck in a suboptimal clustering.

**Defences (sklearn defaults):**
- `init='k-means++'` — smart starting positions (spreads flags far apart)
- `n_init=10` — runs the whole algorithm 10 times with different random starts, keeps the run with the **lowest inertia**

</details>

---

### Q6. What is K-Means++ and how does it place the initial centroids?
<details><summary>Answer</summary>

1. **Flag 1:** picked uniformly at random from the data points
2. **Flag 2:** for every remaining point, compute distance to Flag 1. Pick a point as Flag 2 with probability proportional to **D²** (squared distance to the nearest existing flag). Far-away points are much more likely.
3. **Flag 3:** same idea — probability ∝ D² from the *nearest* already-placed flag

Result: initial flags are **spread out**, not bunched in one corner. It's the **sklearn default**.

</details>

---

### Q7. What are K-Means' four failure modes?
<details><summary>Answer</summary>

| Failure | Symptom |
|---|---|
| Non-spherical clusters (crescents, rings) | K-Means assumes blobs — fails on weird shapes |
| Very different cluster densities | dense clusters get split, sparse ones absorbed |
| **Outliers** | a single extreme point pulls a centroid out of position |
| Wrong `k` | too few → forced merges; too many → meaningless splits |

For RFM-style data K-Means usually works because customer segments are roughly blob-shaped. When it fails → **DBSCAN**.

</details>

---

### Q8. What is the Elbow Method?
<details><summary>Answer</summary>

Run K-Means across a range of `k`, plot **WCSS vs k**, and pick the `k` at the **bend**.

WCSS always drops as `k` rises, but the *amount* of drop shrinks. The first few clusters reveal real structure; eventually you're just slicing already-tight clusters. The point where the curve **bends from steep to flat** is the elbow.

> **Mnemonic:** *"Elbow = kink. Past the kink = no more learning. Before the kink = real structure. Pick the kink."*

</details>

---

### Q9. Why does WCSS always decrease as k increases?
<details><summary>Answer</summary>

*"Because with k+1 clusters available, the algorithm could always **re-use the optimal k-cluster solution and ignore the extra centroid** — giving the same WCSS. Any other arrangement is only chosen if it's lower. So adding clusters can never hurt the metric, only help or tie."*

That's also why **WCSS alone can't tell you the right k** — you need the *shape* of the curve.

</details>

---

### Q10. Why can't you just pick the k with the lowest WCSS?
<details><summary>Answer</summary>

*"Because at k = number of data points, WCSS = 0 — every point is its own cluster. A perfect score on the metric with zero useful information. **The lowest WCSS is the most overfit clustering.** The elbow exists precisely to find where adding clusters stops giving real information and starts gaming the metric."*

</details>

---

### Q11. ⚠️ Is the elbow the flat region or the bend?
<details><summary>Answer</summary>

**The BEND — the transition point.** Not the flat tail.

```
shoulder    elbow      hand
   •─────────•─────────•
              ↑ sharp bend
```

If you say *"the elbow is where the curve is flat"*, the trap is: *"Then why not pick a very large k? It's even flatter there."* Saying **"the bend / transition point"** immediately answers that — the bend only happens once.

</details>

---

### Q12. The elbow is ambiguous. What are your three tie-breakers?
<details><summary>Answer</summary>

1. **Relative drop check** — compute the % drop in WCSS at each step; the elbow is just before the drop becomes marginal
2. **Silhouette Score** — the main tie-breaker; pick the `k` that maximises it
3. **Business sanity check** — *"marketing can only run 3 campaigns this quarter"* → k=3 even if k=4 is slightly better on inertia

In practice try all three. The chosen `k` should make sense across at least two.

</details>

---

### Q13. What did the Project 3 elbow show, and what was the catch?
<details><summary>Answer</summary>

| k | Inertia | Drop | % drop |
|---|---|---|---|
| 2 | 10,758.40 | — | — |
| **3** | **6,493.96** | **−4,264.44** | **−39.6%** |
| 4 | 4,655.80 | −1,838.16 | −28.3% |
| 5 | 3,538.74 | −1,117.06 | −24.0% |
| 8 | 1,961.20 | −315.22 | −13.8% |

The k=2→3 drop is **2.3× the next-biggest**. Clear elbow at **k=3**.

**Catch: the elbow is OUTLIER-DRIVEN.** K-Means dedicates its third centroid to the **21 B2B/wholesale customers**. Strip those as outliers first and the elbow shifts to k=2 (regulars vs lapsed).

</details>

---

### Q14. Recite the Project 3 K-Means k=3 cluster profile.
<details><summary>Answer</summary>

| Cluster | Recency | Frequency | Monetary | Size | Interpretation |
|---|---|---|---|---|---|
| 0 | 169.06 | 7.47 | $3,031 | 3,053 (57.5%) | **Regulars** — moderate engagement, cooling |
| 1 | 476.43 | 2.22 | $772 | 2,207 (41.5%) | **Lapsed/churned** — 15+ months gone |
| 2 | 111.19 | 126.52 | **$141,494** | **21 (0.4%)** | **B2B/wholesale outliers** — not a real segment |

**Key finding:** cluster 2 has 21 customers with Monetary **50× cluster 0**. K-Means did the maths correctly but produced a **misleading business result** — it allocated a centroid to soak up extreme outliers.

</details>

---

### Q15. Two K-Means code gotchas that bit you.
<details><summary>Answer</summary>

1. **`.fit()` returns the fitted estimator, not the inertia.** Use `km.fit(X); km.inertia_` or chain `KMeans(...).fit(X).inertia_`.
2. **`plt.savefig` must come BEFORE `plt.show`.** `show` clears the figure buffer; saving after gives a blank PNG.
   > *"Save before show. Show closes the curtain."*

</details>

---

### Q16. What is DBSCAN, and what two things make it fundamentally different from K-Means?
<details><summary>Answer</summary>

**D**ensity-**B**ased **S**patial **C**lustering of **A**pplications with **N**oise.

**Party analogy:** a dark hall where you can only see who's next to you. People clump into dense knots (bar, dance floor) — **those tight clumps ARE the clusters**. Three people standing alone by the exit get a shrug: **"noise, they belong to nobody."**

1. **No `k`** — it discovers the number of clusters from density
2. **It can REFUSE a point** — outliers get labelled **noise = `-1`**. K-Means can never say "no."

</details>

---

### Q17. Define core, border and noise points.
<details><summary>Answer</summary>

Everything is built from the **ε-neighborhood**: all points within distance `eps` of a point.

| Type | Definition |
|---|---|
| **Core** | this point's own ε-neighborhood has **≥ `min_samples`** points (incl. itself) — interior of a dense region |
| **Border** | own neighborhood has **< `min_samples`** (not core), **but** it falls within `eps` of *a* core point — cluster edge |
| **Noise** | neither core nor border → labelled **`-1`** |

> ⚠️ **Anchor:** core/border/noise describe a **point's own local density**, NOT a cluster. Clusters don't exist yet when you classify — the classification is what *builds* them. Saying *"if a cluster has ≥ min_samples..."* gets the causality backwards.

</details>

---

### Q18. How does a DBSCAN cluster grow?
<details><summary>Answer</summary>

- **Density-reachable:** `q` is reachable from core point `p` through a **chain of core points**, each within `eps` of the next. **Density spreads only through core points.**
- **Density-connected:** two points are connected if some core point reaches both
- **A cluster = a maximal set of density-connected points**

**Algorithm:** grab an unvisited point → if its neighborhood has ≥ `min_samples`, open a new cluster and absorb everything density-reachable (walk core-to-core) → else tag noise *for now* (a noise point can be **promoted to border** later if a core point's expansion reaches it). Repeat.

</details>

---

### Q19. How do you choose `eps` and `min_samples`?
<details><summary>Answer</summary>

- **`min_samples`** — rule of thumb **`2 × n_features`**. For 3 RFM features → **6**. Higher → more points pushed to noise / more robust.
- **`eps`** — the **k-distance graph**: for every point compute the distance to its **k-th nearest neighbour** (k = `min_samples`), sort ascending, plot, read the **knee**. The knee's y-value = `eps`.
  - Below the bend = distances *inside* clusters
  - The sharp climb = stepping into sparse noise
  - Same rule as the elbow: it's the **bend**, not the flat tail

</details>

---

### Q20. Why does DBSCAN also need scaling — and what's the precise reason?
<details><summary>Answer</summary>

`eps` is **one radius applied across all dimensions at once**, with Euclidean distance by default. If `income` spans 0–150k and `recency` spans 0–365, income dominates and `eps` is meaningless on the small-range feature.

Same reason as K-Means: it's about **feature RANGE**, not outliers.

</details>

---

### Q21. Write the k-distance plot + DBSCAN fit code, and name the gotchas.
<details><summary>Answer</summary>

```python
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
import numpy as np

min_samples = 6   # 2 × 3 RFM features

nn = NearestNeighbors(n_neighbors=min_samples)
nn.fit(X_rfm_scaled)
distances, _ = nn.kneighbors(X_rfm_scaled)   # col 0 = distance to self (=0)
kth = np.sort(distances[:, -1])              # last col = distance to 6th neighbour
plt.plot(kth)
plt.ylim(0, 2)                               # CAP the y-axis — see gotcha 2
plt.show()

db = DBSCAN(eps=0.3, min_samples=6)
db.fit(X_rfm_scaled)
rfm['dbscan'] = db.labels_                   # -1 = noise
```

**Gotchas:**
1. **`NearestNeighbors.fit(X)` on the CLASS → "missing argument X".** `.fit` is an *instance* method — X gets swallowed as `self`. Instantiate first, then `nn.fit(X)`.
2. **k-distance y-axis squashed flat.** The extreme noise tail (a few points miles out) stretches the axis 0→26, hiding the knee on the floor. **The dramatic tail is the noise, NOT `eps`.** Cap with `plt.ylim(0, 2)`.
3. **`sort_values` takes the column NAME** (`'Monetary'`), not the Series (`rfm['Monetary']`).

</details>

---

### Q22. What did DBSCAN find on the Project 3 RFM data?
<details><summary>Answer</summary>

| `eps` | clusters | noise |
|---|---|---|
| high | 1 | 64 |
| 0.02 | 1 | 3,041 |
| 0.3 | 1 | **125** |

**The cluster count never moved off 1** no matter how `eps` was tuned. The finding: RFM is **one dense mass (97.6%) + a thin outlier tail (2.4%)** — there is no *second* dense region, so DBSCAN can never find more than one cluster.

> ⚠️ **Watch the inversion:** "one dense cluster + small noise tail" is **NOT** "the data is mostly outliers." At eps=0.3 it's **5,156 in one cluster vs 125 noise = 97.6% signal**.

**Verification:** every top spender ($456k, $426k, $294k…) had `dbscan = -1`; the lowest spenders (£2.90–£6.30) sat in cluster 0. **Whales → noise confirmed.**

</details>

---

### Q23. Give the K-Means vs DBSCAN interview story.
<details><summary>Answer</summary>

> *"K-Means can't say 'no' — every point must join a cluster. So it manufactured a tiny cluster out of 21 anomalous whales, dressing up outliers as a real customer segment. DBSCAN **can** say 'no' — it labelled them noise (`-1`). DBSCAN is the more honest tool here: those 21 aren't a segment you'd build a campaign around, they're individual anomalies. This confirmed the elbow caveat — the k=3 signal was outlier-driven, not three genuine dense groups."*

**One-liner:** *K-Means' inability to reject points forces it to invent clusters out of outliers; DBSCAN's noise label tells the truth when the data is one dense mass + a few anomalies.*

</details>

---

### Q24. When would you reach for K-Means vs DBSCAN?
<details><summary>Answer</summary>

> *"K-Means when I know roughly how many segments I want, the clusters are blob-shaped, and every point should belong somewhere. DBSCAN when I don't know `k` upfront, clusters may be arbitrary shapes, and — crucially — when I want outliers labelled as noise instead of forced into a cluster."*

**DBSCAN's weaknesses:**
- **Varying density** — one global `eps` can't serve clusters of very different densities → **HDBSCAN** fixes this
- **High dimensions** — Euclidean distance loses meaning, `eps` is hard to set
- Sensitive to the `eps`/`min_samples` pair (bad values → "all one cluster" or "all noise")

**Strengths:** arbitrary-shaped clusters (crescents, rings), robust to outliers, no `k` needed.

</details>

---

### Q25. What is the Silhouette Score and why do you need it?
<details><summary>Answer</summary>

Unsupervised = **no answer key**, so you can't use accuracy/recall to grade a clustering. Silhouette is the report card.

For each point: *"am I snug with my own group, and is the nearest OTHER group far away?"* If the nearest rival group is as close as your own friends, you're **on the fence** — the clustering didn't really separate you. Average that comfort over all points.

</details>

---

### Q26. Write the Silhouette formula and interpret the three cases.
<details><summary>Answer</summary>

For one point `i`:
- **`a` = cohesion** — avg distance to every *other* point in its **own** cluster. **Want small.**
- **`b` = separation** — avg distance to the **nearest other** cluster. **Want big.**

```
s(i) = (b − a) / max(a, b)
```

`max(a,b)` is just a normaliser → squeezes into **[−1, +1]**. The story is in the numerator `b − a`.

| Case | s | Meaning |
|---|---|---|
| a ≪ b (snug, rivals far) | → **+1** | great fit |
| a ≈ b | → **0** | on the fence / overlap |
| a ≫ b (closer to a rival) | → **−1** | misassigned |

Overall score = **average of s(i) over all points**.

</details>

---

### Q27. ⚠️ What's the sanity-check trick for the Silhouette formula?
<details><summary>Answer</summary>

Plug in the **perfect case**: `a = 0`, `b` large →
```
(b − 0) / max(0, b) = b / b = +1   ✅ matches "perfect fit"
```

If you'd written `a − b` on top you'd get **−1** for a perfect point — nonsense.

**Two guardrails:**
1. A perfect point must give **+1**
2. **Always finish the division** — the score never exceeds 1. *(Live slip: computed numerator 12, forgot to divide by max(a,b)=12 → the answer is **1**, not 12.)*

Same style of check as F1.

</details>

---

### Q28. Two catches when using Silhouette with DBSCAN?
<details><summary>Answer</summary>

1. **Silhouette needs ≥ 2 clusters.** `b` is the distance to the *nearest other* cluster — with only one cluster there's no "other", so `b` is undefined. sklearn enforces `2 ≤ n_labels ≤ n_samples − 1`. → **the single-cluster DBSCAN result can't be scored at all.**
2. Even with ≥2 clusters, silhouette treats the **`-1` noise label as just another cluster**, skewing the score → **strip noise points before scoring**.

</details>

---

### Q29. What are the Silhouette score bands, and what did Project 3 score?
<details><summary>Answer</summary>

```python
from sklearn.metrics import silhouette_score
score = silhouette_score(X_rfm_scaled, km.labels_)   # data + cluster labels
```

```
0.71–1.00  strong
0.51–0.70  reasonable   ← Project 3 K-Means k=3 = 0.532
0.26–0.50  weak
< 0.25     no real structure
```

**Nuance:** the 0.532 is **inflated by the far-flung whale cluster** — 21 points miles out score s ≈ +1 and drag the average up. So part of it is *"my outliers are very far away"*, not *"Regulars and Lapsed are cleanly split."*

**Same verdict as DBSCAN, now as a number: the structure is dominated by outliers, not clean multi-group separation.** Two tools, one consistent story.

</details>

---

### Q30. What's the difference between a class and a cluster?
<details><summary>Answer</summary>

> *"A **class** is a label that exists in your data (`defaulter`, `non-defaulter`) — supervised learning predicts these. A **cluster** is a grouping the algorithm **discovers** in unlabelled data. Clusters have no semantic meaning by default — assigning them business meaning (`VIPs`, `lapsed`) is a **human interpretation step** that happens after clustering."*

</details>

---

### Q31. What's the business value of clustering? (the "so what?" question)
<details><summary>Answer</summary>

The value isn't prediction — it's **strategy**. Without segmentation every customer gets the same retention email.

| Cluster | Action |
|---|---|
| 2 (VIP / B2B) | account managers, custom pricing, white-glove service |
| 0 (Regulars) | loyalty programs, targeted upsell, referral incentives |
| 1 (Lapsed) | one low-cost win-back attempt, then deprioritise |

That's the difference between spraying $1 of retention budget evenly across 5,000 customers vs spending **$20 each on the 21 VIPs, $0.50 on the 3,053 regulars, $0.10 on the 2,207 lapsed**.

</details>
