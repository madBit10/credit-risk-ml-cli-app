# ML Interview Prep — The 24-Hour Guide

**Who this is for:** you, targeting **ML Engineer (GenAI tilt)**. Read-through time ~2 hrs. The rest of the 24 is active recall.

**Rule:** every answer here is short on purpose. Interviews reward a **crisp 30-second answer + one concrete example from your project**. Long answers lose the room.

**Sourced from** real reported questions at Google, Meta, Amazon, OpenAI, Anthropic, Nvidia, Apple, Pinterest, Spotify, Snap, Oracle, JPMC, HSBC, Freshworks, Paytm, PepsiCo, LTIM, Nagarro, Siemens, ServiceNow, Microsoft, Expedia, Novo, AngelOne (see Sources at the end).

---

## THE 24-HOUR PLAN

| Hours | Do this |
|---|---|
| **0–1** | Read §1 (Top 20). Say each answer out loud. |
| **1–3** | Read §2–§5 (core ML). Skim what you already know from `concepts.md`. |
| **3–5** | §6 Deep Learning + §7 GenAI. **This is your weak zone — spend the most time here.** |
| **5–6** | §8 MLOps. You have a real war story here (training-serving skew). |
| **6–7** | §9 SQL + Python quick hits. |
| **7–8** | §10 **Your project story.** Rehearse out loud until it's smooth. Highest ROI hour. |
| **8–9** | §11 Behavioral. Write 4 stories down. |
| **SLEEP** | Non-negotiable. A tired brain fails interviews that a rested brain passes. |
| **Morning** | §12 Last-hour cheat sheet only. Don't learn anything new. |

---

## §1 — THE TOP 20 (asked almost everywhere)

**1. Bias-variance tradeoff?**
Bias = model too simple, wrong on average (underfits). Variance = model too complex, changes wildly with different data (overfits). You want both low. *My project: max_depth 2 → 72/71% (high bias), depth None → 100/82% (high variance), depth 5 → 91/88% (sweet spot).*

**2. Overfitting — what, how to detect, how to fix?** *(asked: Pinterest, Expedia)*
Model memorised the training data including noise. Detect: big train-vs-test gap (99% vs 71%), or CV score far below train score. Fix: simpler model, more data, regularization, drop noisy features.

**3. Precision vs recall?** *(asked: ServiceNow)*
Precision = of what I flagged, how much was right. Recall = of what was actually there, how much did I catch. **Pick by which mistake costs more.** *Credit risk: missing a defaulter loses the loan; a false alarm loses only interest → recall.*

**4. Why is accuracy a bad metric?**
On 78/22 data, always predicting "no default" gives 78% accuracy and zero usefulness. Accuracy collapses 4 confusion-matrix cells into 1 number and hides the tradeoff.

**5. Explain the confusion matrix.**
```
             Predicted NO   Predicted YES
Actual NO  →   TN             FP  (false alarm)
Actual YES →   FN (MISS)      TP
```
Mnemonic: **the N/P tells you what the MODEL said.** FN = model said negative, was wrong = a **miss**.

**6. L1 vs L2 regularization (Lasso vs Ridge)?** *(asked: Freshworks, Siemens, Codvo, AngelOne)*
Both penalise big weights. **L2/Ridge** shrinks all weights but keeps every feature. **L1/Lasso** can push weights to exactly zero → automatic feature selection. Use Lasso when you think many features are noise.

**7. How do you handle class imbalance?** *(asked: ServiceNow, Freshworks)*
Three options: class weights, undersampling, oversampling (SMOTE). *I A/B tested it: on 78/22, `class_weight='balanced'` beat SMOTE (77.4% vs 75.4% recall). SMOTE shines at 95/5 or worse.*

**8. What is cross validation and why?** *(asked: EverestDx)*
Split into k folds, train k times, average. A single split can be lucky. Use **StratifiedKFold** on imbalanced data so every fold keeps the class ratio.

**9. What is data leakage?**
Information the model won't have in production sneaks into training. It **inflates** your metrics — that's what makes it dangerous. Test: *"would I have this feature at prediction time?"*

**10. Bagging vs boosting?** *(asked: LTIM, Freshworks)*
Bagging (Random Forest) = many trees **in parallel**, independent, they vote. Boosting (XGBoost) = trees **in sequence**, each fixes the previous one's mistakes.

**11. How does Random Forest work? Why doesn't it need scaling?** *(asked: CBA, Expedia, LTIM)*
Many decision trees on random subsets of rows and features; majority vote. No scaling needed because it splits on thresholds (`x > 5`) — only order matters, not magnitude.

**12. Explain gradient descent.** *(asked: OpenAI)*
Compute the loss, compute its slope w.r.t. each weight, step in the **opposite** direction of the slope. Learning rate = step size. Repeat. Too big → overshoot; too small → crawls.

**13. Linear vs logistic regression?** *(asked: Google)*
Linear predicts a **number** (fits a line, MSE loss). Logistic predicts a **probability** (wraps a weighted sum in a sigmoid, log-loss). Logistic is a classifier despite the name.

**14. What is ROC-AUC? When is it misleading?**
Plots TPR vs FPR across all thresholds; area = how well the model ranks positives above negatives. 0.5 = random. **Misleading on heavy imbalance** — FPR stays low even for bad models. Use **PR-AUC** there (its baseline is the positive base rate, not 0.5).

**15. Feature engineering — what and why?** *(asked: PepsiCo, EverestDx)*
Creating/combining features so the signal is obvious to the model. *"Better data beats better algorithms."* Example: `income / (years_employed + 1)` captures income stability that raw income can't.

**16. How do you handle missing values?** *(asked: ServiceNow, EverestDx)*
Drop if rare and random; **median** impute for skewed numeric (mean gets dragged by outliers); mode or a "Missing" category for categorical; sometimes model-based (KNN imputer). Fit the imputer on train only.

**17. How do you detect outliers?** *(asked: Codvo, ServiceNow, HSBC)*
**IQR** (outside Q1−1.5·IQR to Q3+1.5·IQR) for skewed data, **Z-score** (|z|>3) for normal data. IQR wins on financial data because the median/quartiles aren't dragged by the extremes themselves.

**18. Label vs one-hot encoding?** *(asked: PepsiCo)*
Label when **order exists** (loan grade A>B>C). One-hot when it doesn't (RENT/OWN/MORTGAGE) — label encoding there invents a fake ordering.

**19. Hyperparameter tuning — how?** *(asked: LTIM, AngelOne)*
GridSearchCV (tries everything, slow), RandomizedSearchCV (random sample, fast), Bayesian/Optuna (smart). Always inside CV. Risk: overfitting the validation set → keep a held-out test set you never tune on.

**20. Walk me through an end-to-end ML project.** *(asked: Freshworks, everywhere)*
Problem framing → data + EDA → cleaning → feature engineering → split → baseline model → better models → CV → metric chosen by business cost → threshold tuning → package as pipeline artifact → serve behind an API → monitor for drift. **See §10 for your version with numbers.**

---

## §2 — METRICS (fast recall)

| Metric | Plain English | Use when |
|---|---|---|
| Accuracy | % correct overall | balanced data only |
| Precision | of flagged, how many right | false alarms are expensive |
| Recall | of real ones, how many caught | misses are expensive |
| F1 | harmonic mean of P & R | need both, imbalanced |
| ROC-AUC | ranking quality | balanced data |
| PR-AUC | ranking quality, honest version | imbalanced data |
| MAE | avg error in real units | regression, all errors equal |
| RMSE | avg error, big misses punished | regression, big errors costly |
| R² | % of variance explained | regression; <0 = worse than guessing the mean |

**Why F1 is harmonic, not average:** harmonic is dominated by the smaller number. P=99%, R=1% → average says 50% ("fine"), F1 says 2% ("useless"). F1 refuses to let one good number hide one terrible one.

**Threshold tuning:** the model outputs probabilities; 0.5 is just sklearn's default, not a law. Lower the threshold → catch more (recall ↑), more false alarms (precision ↓). *I moved 0.50 → 0.38 on churn: recall 77%→86%, +50 churners caught for +50 false alarms — worth it because a retention email is free.*

---

## §3 — MODELS IN ONE LINE EACH

- **Linear Regression** — fits a straight line. No hyperparameters.
- **Logistic Regression** — linear model + sigmoid → probability. Interpretable (coefficients). Banks love it because you can explain every rejection to a regulator.
- **Decision Tree** — asks yes/no questions. Interpretable, overfits alone.
- **Random Forest** — many trees, parallel, vote. Robust, good default.
- **XGBoost** — many trees, sequential, each fixes the last's errors. Usually best on tabular data.
- **SVM** — draws the boundary with the biggest margin. Support vectors = closest points that define it. Kernel trick handles non-linear. **O(n²) → dies above ~10k rows.**
- **Naive Bayes** — multiplies independent feature probabilities. Fast, great for text, breaks when features are correlated.
- **KNN** — predicts by looking at the k nearest neighbours. No training, slow prediction.
- **K-Means** — unsupervised; k centroids, assign to nearest, move centroid, repeat. Needs scaling. Can't say "no" to outliers.
- **DBSCAN** — density-based clustering. No k needed, **can label points as noise (−1)**.

**Which need scaling?** LR, SVM, KNN, K-Means, Neural Nets = **yes**. Trees (RF, XGBoost) = **no**.

---

## §4 — CLUSTERING (asked: LTIM, and in any "segment our users" question)

- **How to pick k?** Elbow method — plot WCSS (inertia) vs k, pick the **bend**. Tie-break with Silhouette Score.
- **Why not just lowest WCSS?** WCSS always drops as k rises; at k=n it's zero. That's gaming the metric, not finding structure.
- **Silhouette Score** — `(b−a)/max(a,b)`, range −1 to +1. +1 = snug in own cluster, far from others. 0 = on the fence. Bands: >0.7 strong, 0.5–0.7 reasonable, <0.25 no real structure.
- **K-Means vs DBSCAN:** K-Means forces every point into a cluster — so it invents segments out of outliers. DBSCAN can refuse. *My RFM data: K-Means made a "segment" out of 21 B2B whales; DBSCAN correctly called them noise.*

---

## §5 — STATS YOU'LL BE ASKED

- **Central Limit Theorem** *(asked: Novo)* — take many samples, their **means** form a normal distribution, even if the underlying data isn't normal. Why we can use normal-based tests on non-normal data.
- **p-value** — probability of seeing this result (or more extreme) if the null hypothesis were true. <0.05 → reject the null. It is **not** "probability the hypothesis is true."
- **Type I / Type II error** — Type I = false positive (cried wolf). Type II = false negative (missed the wolf).
- **Curse of dimensionality** *(asked: CBA)* — as dimensions grow, everything becomes far from everything, distance loses meaning, and you need exponentially more data. Fix: PCA, feature selection.
- **Normal distribution** — bell curve, mean=median=mode, 68/95/99.7 within 1/2/3 std devs.
- **Correlation vs causation** — correlation is a co-movement; causation needs an experiment.

---

## §6 — DEEP LEARNING (⚠️ your weak zone — read twice)

**Neural network in one line:** layers of weighted sums + non-linear activations; learns weights by gradient descent via backpropagation.

**Backpropagation** — after a forward pass you have a loss; backprop uses the **chain rule** to push that error backwards, computing how much each weight contributed, so gradient descent can update them.

**Activation functions** *(asked: ServiceNow, Freshworks, Pinterest)*
| Function | Shape | Note |
|---|---|---|
| **Sigmoid** | squashes to 0–1 | saturates → **vanishing gradients**; use only at output for binary |
| **Tanh** | squashes to −1–1 | zero-centred, still saturates |
| **ReLU** | `max(0, x)` | cheap, no saturation for x>0, **default for hidden layers**; can "die" at 0 |
| **Leaky ReLU** | small slope for x<0 | fixes dying ReLU |
| **Softmax** | outputs sum to 1 | multi-class output layer |

**ReLU vs Sigmoid** *(Pinterest)* — sigmoid's gradient is near zero at both tails, so deep networks stop learning (vanishing gradient). ReLU's gradient is 1 for positive inputs, so signal survives depth. ReLU is also far cheaper to compute.

**Vanishing / exploding gradients** — gradients shrink to nothing or blow up as they pass back through many layers. Fixes: ReLU, batch norm, residual connections, gradient clipping, careful init.

**Batch normalization** *(asked: Apple — "implement it")* — normalise each layer's inputs to mean 0 / variance 1 **per mini-batch**, then apply a learnable scale and shift. Stabilises and speeds up training, mild regularization effect.

**Dropout** — randomly switch off a % of neurons each pass so the net can't over-rely on any one → less memorisation. **Training only; off at inference.**

**Early stopping** *(asked: ServiceNow)* — watch validation loss; stop when it starts rising while training loss still falls. That crossover is where overfitting begins.

**Epoch / batch / iteration** — epoch = one full pass over the data. Batch = rows per weight update. Iteration = one update.

**Optimizers** — SGD (plain), + momentum (carries velocity), **Adam** (adaptive per-parameter learning rate; the default choice).

**Loss functions** — MSE for regression, **cross-entropy** for classification. Cross-entropy = `−Σ y·log(ŷ)`; it punishes confident wrong answers brutally.

**CNN** *(asked: Nvidia, LTIM)* — convolution filters slide over the input detecting local patterns → feature maps → pooling shrinks them → fully-connected layer classifies. Wins because of **parameter sharing** (same filter everywhere) and **local receptive fields**. Used for images.

**RNN / LSTM** *(asked: LTIM, Siemens)* — RNN processes a sequence step by step carrying a hidden state; suffers vanishing gradients over long sequences. **LSTM** adds forget/input/output gates so it can hold information much longer. Largely replaced by transformers.

**Why did transformers replace RNNs?** RNNs are **sequential** — can't parallelise across the sequence. Transformers see all tokens at once via attention → massively parallel on GPUs, and no long-range memory loss.

---

## §7 — GENAI / LLM (⚠️ 60% of AI-engineer interviews in 2026)

**Transformer** *(asked: Siemens, Freshworks)* — architecture from *"Attention Is All You Need"*. Drops recurrence entirely; uses **self-attention** so every token can look at every other token, in parallel.

**Self-attention** — each token produces a **Query, Key, Value**. Compare my Query to everyone's Key → attention weights → take a weighted sum of their Values. In plain English: *"for each word, decide how much every other word matters, then blend them."* **Multi-head** = do this several times in parallel to catch different kinds of relationships.

**Encoder vs decoder** *(asked: Siemens, Freshworks)* — Encoder reads the whole input bidirectionally (BERT → classification, embeddings). Decoder generates left-to-right, masked so it can't peek ahead (GPT → generation). Encoder-decoder = translation/summarisation (T5).

**Tokenization / BPE** *(asked: Oracle)* — text is split into sub-word tokens. BPE starts from characters and repeatedly merges the most frequent pair. Sub-words mean no out-of-vocabulary problem. Rough rule: **1 token ≈ 4 characters ≈ 0.75 English words.**

**Embeddings** — text as a vector of numbers where similar meanings sit close together. Powers semantic search and RAG retrieval. Compare with **cosine similarity** *(asked: ServiceNow)*.

**Context window** — max tokens the model can see at once (prompt + output). Exceed it → truncation or an error. Managing it is the core RAG design constraint.

**Temperature** *(asked: Oracle)* — randomness dial on the output distribution. `0` = deterministic, pick the most likely token (use for extraction/classification). `0.7–1.0` = creative (use for writing). High temp = more diverse but more hallucination.

**Top-p (nucleus) sampling** — sample only from the smallest set of tokens whose probabilities sum to p (e.g. 0.9). Adapts the candidate pool to how confident the model is; usually preferred to top-k.

**RAG (Retrieval-Augmented Generation)** — the flagship question.
```
1. Chunk your documents
2. Embed each chunk → store in a vector DB
3. At query time: embed the question, retrieve top-k similar chunks
4. Stuff them into the prompt as context
5. LLM answers grounded in those chunks (+ cite sources)
```
**Why:** gives the model private/current knowledge, cuts hallucination, cites sources, no retraining.

**RAG vs fine-tuning** — *"RAG changes what the model KNOWS; fine-tuning changes how the model BEHAVES."* Use RAG for facts that change or are private. Use fine-tuning for tone, format, or a task the model can't do. RAG first — it's cheaper, faster, and updatable.

**Chunking strategy** — too small loses context, too big dilutes retrieval and burns tokens. Start ~200–500 tokens with ~10–20% overlap; prefer splitting on semantic boundaries (paragraphs, headings) over fixed character counts.

**Vector database** — stores embeddings and does fast approximate nearest-neighbour search (HNSW). Options: pgvector (you already know Postgres — say this), Pinecone, Weaviate, FAISS, Chroma.

**LoRA / PEFT / QLoRA** *(asked: Freshworks)* — instead of updating all billions of weights, freeze them and train small low-rank adapter matrices. ~0.1% of the parameters, tiny memory, swappable per task. **QLoRA** = LoRA on a 4-bit quantised base model → fine-tune on one consumer GPU. Rank `r` = adapter capacity (8–64 typical).

**RLHF** — Reinforcement Learning from Human Feedback. Humans rank model outputs → train a reward model → optimise the LLM against it. Turns a raw text predictor into a helpful, harmless assistant. (DPO is the simpler modern alternative.)

**Hallucination — why and how to reduce** — the model is optimised to produce *plausible* text, not *true* text; when it lacks knowledge it fills the gap confidently. Reduce with: RAG grounding, "say 'I don't know'" instructions, low temperature, citation requirements, and an output-validation layer.

**How do you evaluate an LLM?** *(asked: Snap, ServiceNow, Oracle)* — no single accuracy number. Use: task benchmarks; **LLM-as-judge** for open-ended output; **RAGAS**-style retrieval metrics (context precision/recall, faithfulness, answer relevance); **ROUGE/BLEU** for summarisation/translation *(asked: CBA)*; human eval on a golden set; plus production signals (thumbs-up rate, deflection rate).

**Guardrails / prompt injection** — validate input and output. Injection = user text that hijacks your instructions ("ignore previous instructions"). Defences: separate system and user roles, never concatenate untrusted text into instructions, output schema validation, a classifier in front, least-privilege tools.

**KV cache** — during generation the model re-computes attention keys/values for all previous tokens each step. Caching them makes generation roughly linear instead of quadratic. It's the main GPU memory cost at inference.

**Cutting LLM cost & latency in production** — smaller model for easy requests (routing), cache repeated queries, shorten prompts, stream tokens to the user, batch requests, quantise, set `max_tokens`.

**Agents** — an LLM in a loop with tools: it decides which tool to call, sees the result, decides again, until done. Needs a tool schema, a step limit, and error handling. Single-agent unless the task genuinely splits into specialist roles — multi-agent multiplies cost and failure modes.

---

## §8 — MLOPS (your differentiator — you've actually lived this)

**Data drift vs concept drift** *(asked: Freshworks)*
- **Data drift** — the input distribution changes (applicant incomes shift after inflation). X changes.
- **Concept drift** — the input→output *relationship* changes (what predicts default is different post-recession). The rules change.

**How do you detect drift?** Compare live feature distributions to the training baseline: **PSI** (Population Stability Index; >0.2 = investigate), KS test, or a tool like **Evidently AI**. Also watch prediction distribution and, when labels finally arrive, live recall.

**What do you do about it?** Alert → investigate → retrain on recent data → validate the new model against the old → shadow/canary deploy → promote.

**Training-serving skew** — preprocessing at serve time differs from training time, so the model gets inputs it never learned on. **Silently wrong, no error.**
> *"I hit this for real. My prediction code re-fit a LabelEncoder on request data instead of reusing training's mapping. With a single applicant, every credit grade collapsed to 0 — grade was completely ignored, and grades C and G returned an identical 0.188. Fix was a shared deterministic `LOAN_GRADE_MAP` used by both paths. After the fix, C → 0.217 and G → 0.625. General rule: fit transforms once at training, persist them, only transform at serve time."*

**MLflow** *(asked: Freshworks)* — experiment tracking (params, metrics, artifacts per run), a model registry with versions and stages (Staging/Production), and packaging for deployment. Answers *"which run produced the model that's live?"*

**Docker — why for ML?** *(asked: PepsiCo, Microsoft)* — the model needs an exact Python + library version set. A container ships code + deps + runtime as one immutable image, so it runs identically on your laptop, CI, and prod. Kills "works on my machine."

**Model versioning** — version the **code (git) + data (DVC) + model (MLflow registry) + config** together. A model is only reproducible if all four are pinned.

**CI/CD for ML** — on push: lint, unit tests, train on a sample, validate metrics against a threshold, build the image, deploy to staging, run a smoke test, promote. Extra vs normal CI: **data validation and a metric gate.**

**Batch vs real-time serving** — batch = score a table nightly (cheap, simple, fine when decisions aren't instant). Real-time = an API per request (needed for loan approval at click-time). Pick by how fresh the decision must be.

**Deployment strategies** — **shadow** (run new model alongside, don't act on it), **canary** (5% of traffic), **A/B** (split and measure business metric), **blue-green** (instant switch/rollback).

**What do you monitor?** Three layers: **infra** (latency, error rate, CPU/memory), **data** (drift, nulls, schema changes, range violations), **model** (prediction distribution, confidence, and accuracy once labels land).

**Load the model once at startup**, not per request — module-level in FastAPI, so Uvicorn deserialises the pickle once at boot instead of on every call.

---

## §9 — SQL & PYTHON QUICK HITS

**SQL execution order** *(asked: Novo)* — `FROM → WHERE → GROUP BY → HAVING → SELECT → ORDER BY → LIMIT`. That's why you can't use a SELECT alias in WHERE, but you can in ORDER BY.

**Joins** *(asked: HSBC, Novo)* — INNER (matches only), LEFT (all left + matches), RIGHT, FULL OUTER (everything), CROSS (cartesian). *"How many rows does a join return?"* → if a left row matches 3 right rows, you get 3 rows. Joins can **multiply** rows.

**WHERE vs HAVING** — WHERE filters rows before grouping; HAVING filters groups after aggregation.

**Window functions** — `ROW_NUMBER() / RANK() / DENSE_RANK() OVER (PARTITION BY dept ORDER BY salary DESC)`. The go-to for "top N per group" — the single most-asked SQL pattern.

**Python quick hits:**
- `list` mutable / `tuple` immutable (and hashable)
- list comprehension over `for` loop for speed and readability
- `apply()` is a loop in disguise — prefer **vectorised** pandas/numpy ops on big data *(asked: Freshworks)*
- `merge` = SQL join; `groupby().agg()` = GROUP BY
- generators (`yield`) stream data instead of loading it all into memory
- `*args` / `**kwargs` = variable positional / keyword arguments
- shallow vs deep copy — `copy()` copies the container, `deepcopy()` copies everything inside
- **GIL** — only one thread runs Python bytecode at a time → threads help with I/O, **multiprocessing** is what helps with CPU work

---

## §10 — YOUR PROJECT STORY (rehearse this out loud)

### The 60-second version
> *"I built an end-to-end credit-risk default predictor. 32k loan applications, 78/22 imbalanced. I compared Logistic Regression, Random Forest and XGBoost — XGBoost hit 92.4% accuracy with 86% precision, but all three landed at ~77% recall, which told me the ceiling was the data, not the model. I chose recall as the primary metric because missing a defaulter costs the bank the whole loan while a false alarm only costs interest revenue. Then I packaged it as an sklearn Pipeline, served it behind FastAPI, and hit a real training-serving skew bug in production — which is probably the thing I learned most from."*

### Numbers to have cold
| | |
|---|---|
| Dataset | 32,416 rows, 78% non-default / 22% default |
| LR | 79.5% acc, 78% recall, 52% precision |
| RF | 88.4% acc, 77% recall, 72% precision, 430 false alarms |
| XGBoost | 92.4% acc, 77% recall, 86% precision, 173 false alarms |
| CV recall std | LR ±0.66%, RF ±1.14%, XGB ±1.44% |
| SMOTE A/B | class_weight 77.4% recall **beat** SMOTE 75.4% |
| Project 2 (regression) | MAE $2,846, R² 0.598 → **0.80** after IQR outlier removal |
| Project 3 (churn) | threshold 0.50→0.38, recall 77%→86%, +50 caught / +50 false alarms |
| Clustering | K-Means k=3, silhouette 0.532; DBSCAN called the 21 whales noise |

### Five follow-ups they will ask
1. **"Why did you pick recall?"** → cost asymmetry. Miss = lose the loan; false alarm = lose interest. Optimise the error you can't afford.
2. **"Why RF over XGBoost if XGBoost scored higher?"** → identical recall, but XGBoost had higher CV variance (±1.44 vs ±1.14). For stable batch data XGBoost wins; for shifting data RF is safer. *Ending on "it depends" with numbers behind it is what makes this answer land.*
3. **"Why didn't SMOTE help?"** → mild imbalance. And SMOTE + class_weight was identical to SMOTE alone, because once SMOTE balances the data the weights compute to ~1.0 and go no-op. Tested it rather than assuming.
4. **"What would you do with more time?"** → SHAP for per-applicant explanations (regulators require it), a proper drift monitor, and retraining automation.
5. **"What went wrong?"** → the training-serving skew bug (§8). **Lead with this if they ask about failure — it's your strongest answer** because it's a real production-class bug you found, diagnosed, and fixed.

### ⚠️ Honesty guardrail
You have **no deep learning or GenAI project yet**. Know §6 and §7 as **concepts**, but if asked "have you built with LLMs?", say what's true: *"Not shipped yet — I'm strongest on classical ML and the engineering around it. I've studied transformers and RAG and I'm starting a PyTorch text-classification project next."* Getting caught inflating experience ends interviews; being clear about the edge you do have does not.

---

## §11 — BEHAVIORAL (write these 4 down tonight)

Format: **STAR** — Situation, Task, Action, Result. Keep it to ~90 seconds. Always end on the result and what you learned.

1. **A project you're proud of** → credit risk end-to-end, with the numbers.
2. **A hard bug / failure** *(asked: Amazon, Google, Meta)* → training-serving skew. Symptom → diagnosis → fix → verification.
3. **A tight deadline** *(asked: Amazon, Google, Meta)* → what you cut and why (scope, not quality).
4. **Disagreement or a difficult stakeholder** *(asked: Amazon, Apple)* → e.g. defending recall over accuracy against "88% isn't good enough."

**"Why should we hire you?"** → *"My edge is that I ship. I don't stop at a notebook — my models end up as pipelines behind APIs with tests, config, logging and artifact management. I've also built a production backend with Postgres, Redis queues, retries and a dead-letter queue, so I understand the system the model has to live inside."*

---

## §12 — LAST-HOUR CHEAT SHEET

Read only this in the morning.

```
Bias = too simple (underfit). Variance = too complex (overfit).
Precision = of flagged, how many right. Recall = of real, how many caught.
Pick the metric by which mistake costs more.
Accuracy lies on imbalanced data. PR-AUC > ROC-AUC when imbalanced.
F1 = harmonic mean; it refuses to let one bad number hide.
L1 (Lasso) zeroes features out. L2 (Ridge) just shrinks them.
Bagging = parallel, vote (RF). Boosting = sequential, fix errors (XGBoost).
Trees don't need scaling. Distance/equation models do.
Leakage inflates your metrics — that's why it's dangerous.
Threshold 0.5 is a default, not a law.
ReLU beats sigmoid in hidden layers: no vanishing gradient, cheaper.
Attention = every token weighs every other token, in parallel.
RAG changes what the model KNOWS; fine-tuning changes how it BEHAVES.
Temperature 0 = deterministic. Higher = creative + more hallucination.
LoRA = freeze the base, train tiny adapters.
Data drift = inputs changed. Concept drift = the rules changed.
Training-serving skew = fit at training, transform-only at serving. Never fit on prediction data.
Load the model once at startup, not per request.
```

**Three rules in the room:**
1. **Answer in 30 seconds, then stop.** Let them ask for depth. Rambling reads as uncertainty.
2. **Attach a number or a project example to every answer.** "77% recall" beats "pretty good recall."
3. **"It depends" is a strong answer** — if you immediately say what it depends on.

**If you don't know something:** *"I haven't worked with that directly. My understanding is [X] — is that the direction you mean?"* Honest + engaged beats bluffing every time.

---

## Sources

Real reported interview questions compiled from:

- [DS & ML Interview Questions: Company-Wise Compilation — Pranali Bose (Medium)](https://pranalibose.medium.com/ds-and-ml-interview-questions-company-wise-compilation-40b6f144749a)
- [Top Machine Learning Interview Questions — Exponent](https://www.tryexponent.com/blog/top-machine-learning-interview-questions)
- [LLM Interview Questions — 30 Questions Senior Engineers Ask — MyEngineeringPath](https://myengineeringpath.dev/genai-engineer/llm-interview-questions/)
- [Meta ML Engineer Interview Guide — Exponent](https://www.tryexponent.com/guides/meta-machine-learning-engineer-interview)
- [Google ML Engineer Interview — IGotAnOffer](https://igotanoffer.com/blogs/tech/google-machine-learning-engineer-interview)
- [Top 30 MLOps Interview Questions — DataCamp](https://www.datacamp.com/blog/mlops-interview-questions)
- [LLM Interview Questions and Answers — InterviewBit](https://www.interviewbit.com/llm-interview-questions-answers/)
- [Machine Learning Engineer Interview Questions — Glassdoor](https://www.glassdoor.com/Interview/machine-learning-engineer-interview-questions-SRCH_KO0,25.htm)

*Companion to `concepts.md` (depth) and `flashcards/` (retrieval practice). This file is the compression layer — use it when time is short.*
