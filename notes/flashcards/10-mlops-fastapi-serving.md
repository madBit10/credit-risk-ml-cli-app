# Deck 10 — MLOps: FastAPI & Model Serving

> 23 cards · Source: `concepts.md` Month 3 — MLOps Track, Days 1–2 (2026-05-20, 05-27)

---

### Q1. What is an API? (restaurant analogy)
<details><summary>Answer</summary>

- **You** = client (browser, mobile app, another service)
- **Kitchen** = server (model + preprocessing code)
- **Waiter** = the API
- **Menu** = documented endpoints (what you can ask for + how)

You never walk into the kitchen — you tell the waiter what you want. **You never need to know how the kitchen works.** That's the whole point: separation between the *interface* (menu) and the *implementation* (recipe).

**For ML:** kitchen = trained model + preprocessing. Menu = `POST /predict`. A mobile app team uses your model **without ever seeing the model code**.

</details>

---

### Q2. What's the difference between API and REST? Name the HTTP verbs.
<details><summary>Answer</summary>

**API** = the general idea. **REST** = a specific style of API that uses **HTTP** as its transport, interacting with **resources** via verbs.

| Verb | Meaning | Example |
|---|---|---|
| `GET` | "give me something" (read) | `GET /customers/123` |
| `POST` | "create / submit something" | `POST /predict` |
| `PUT` | "replace something" | `PUT /customers/123` |
| `DELETE` | "delete something" | `DELETE /customers/123` |

For ML APIs: mostly `GET` (read-only checks like `/health`) and `POST` (submit data → get prediction).

</details>

---

### Q3. Describe the separation-of-concerns layout, and why API code lives outside `src/`.
<details><summary>Answer</summary>

```
TRANSPORT LAYER (many — one per interface)
  ┌────────┐  ┌────────┐  ┌───────────┐
  │  CLI   │  │  API   │  │ Streamlit │
  │src/main│  │api/main│  │           │
  └────┬───┘  └────┬───┘  └─────┬─────┘
       └───────────┴────────────┘
                   ▼
BUSINESS LOGIC (single source of truth)
  src/ — model, preprocessing, pipelines
```

**Rules:** business logic lives in `src/` — one copy, untouched when adding interfaces. Each interface is a **thin wrapper** in its own directory at the **repo root**. **Sibling** structure (`src/` + `api/` + `tests/`) beats nested (`src/api/`) — the API is *not* part of the brain.

**Why (3 angles):**
1. **No regression** — adding the API doesn't touch model code, so CLI + tests stay valid
2. **Single source of truth for debugging** — a bug reproduces identically through any interface. CLI says 0.42, API says 0.42.
3. **Cheap to add interfaces** — each transport is just a wrapper

</details>

---

### Q4. FastAPI vs Uvicorn — what's the difference?
<details><summary>Answer</summary>

- **FastAPI = the chef.** A Python framework defining what to do for each request (routing, parsing, serialization, auto-docs). It's *just code* — it doesn't open a network port.
- **Uvicorn = the building + the doors.** An **ASGI server** that opens port 8000, accepts HTTP connections, and hands requests to FastAPI. ASGI = Python's async server protocol (modern replacement for WSGI).

```
uvicorn api.main:app --reload
            ↑       ↑    ↑
            |       |    restarts on code change (dev only)
            |       the FastAPI instance variable inside the file
            module path to your FastAPI file (api/main.py)
```

**Analogy:** FastAPI is to Uvicorn what `RandomForestClassifier` is to numpy — high-level convenience on a lower foundation.

</details>

---

### Q5. Write the minimum FastAPI app and explain the three pieces.
<details><summary>Answer</summary>

```python
# api/main.py
from fastapi import FastAPI

app = FastAPI()

@app.get("/health")
def health_check():
    return {"status": "ok"}
```

1. **`from fastapi import FastAPI`** — the class. Casing: `Fast` + `API` (acronym stays all-caps)
2. **`app = FastAPI()`** — instantiate. The name `app` is what uvicorn looks for by default
3. **`@app.get("/health")`** — decorator mapping `GET /health` → `health_check()`. The function returns a Python `dict`; FastAPI auto-serializes it to JSON

</details>

---

### Q6. Why does `/health` exist? (three reasons)
<details><summary>Answer</summary>

1. **Liveness check** — once deployed (Docker, AWS, k8s) an external monitor hits it every 30s to verify the service is alive
2. **Setup validation** — if `/health` works, routing + server + framework are wired correctly. Isolates the failure when `/predict` later breaks
3. **Load balancer integration** — k8s / AWS ALB use it to decide whether a container should receive traffic. Sick container → pulled out of rotation

</details>

---

### Q7. What does FastAPI generate for free, and what's the chain when you visit `/docs`?
<details><summary>Answer</summary>

- **`/docs`** — interactive Swagger UI with "Try it out" buttons
- **`/openapi.json`** — the machine-readable OpenAPI spec

```
Browser    → GET /docs           (loads Swagger UI HTML+JS)
Swagger UI → GET /openapi.json   (fetches the spec)
Swagger UI → renders the interactive playground
```

**Interview anchor:** *"FastAPI auto-generates an OpenAPI spec from your type hints and decorators — interactive docs and a machine-readable spec for free, no manual documentation. That's the killer feature vs Flask."*

</details>

---

### Q8. Why FastAPI over Flask?
<details><summary>Answer</summary>

> *"Three reasons: (1) native async support via ASGI — handles concurrent requests better for ML workloads; (2) auto-generated OpenAPI docs from type hints, no manual maintenance; (3) Pydantic-based request validation — catches bad inputs at the API boundary with clear 422 errors, before your model code ever sees them."*

</details>

---

### Q9. Name the must-know HTTP status codes and the memory aid.
<details><summary>Answer</summary>

| Code | Name | Plain English | Fault |
|---|---|---|---|
| **200** | OK | request succeeded | n/a |
| **400** | Bad Request | client sent invalid data | Client |
| **404** | Not Found | path doesn't exist on this server | Client |
| **422** | Unprocessable Entity | validation failed (FastAPI/Pydantic) | Client |
| **500** | Internal Server Error | server crashed (unhandled exception) | **You** |

> **2 = success · 4 = "you (client) messed up" · 5 = "I (server) messed up"**

**Nuance:** 200 is **per-request**, not per-server. You can have 200 on `/health` and 500 on `/predict` on the same running server.

</details>

---

### Q10. You see 404s in your production log. What do you do?
<details><summary>Answer</summary>

**Check the path before panicking.** Some 404s are real, some are noise.

```
GET /              404  ← root URL hit, no endpoint defined → real, but expected
GET /favicon.ico   404  ← browser auto-request, we don't serve one → harmless noise
GET /health        200  ← endpoint worked ✓
GET /docs          200  ← Swagger UI loaded ✓
GET /openapi.json  200  ← Swagger UI fetched the spec ✓
```

Filter the noise (favicon, robots.txt, random scanners) before tracking real issues.

</details>

---

### Q11. Walk through how a request flows through the FastAPI app.
<details><summary>Answer</summary>

> *"Client sends `POST /predict` with customer data. Uvicorn accepts the HTTP connection on port 8000 and hands the request to FastAPI, which matches the path + verb to the `predict` function via the `@app.post('/predict')` decorator. FastAPI parses the JSON body, validates it against my Pydantic model, and calls my function. My function imports the model from `src/`, runs `model.predict_proba`, and returns a Python dict. FastAPI serializes the dict to JSON, sets `200 OK`, and Uvicorn sends it back."*

</details>

---

### Q12. What is Pydantic doing for you, and how do you use it?
<details><summary>Answer</summary>

**Layman — the order form.** Instead of the waiter accepting a napkin with scribbles, every customer fills a *fixed form*: "Income: ___ (number)." Blank or wrong-typed fields are rejected at the counter — they never reach the kitchen.

**Technical.** Declare a class inheriting `pydantic.BaseModel` with one **type-annotated** field per input. FastAPI reads those annotations to (1) validate incoming JSON, (2) auto-build the `/docs` form, (3) hand your endpoint a clean typed object. A parameter type-hinted with a `BaseModel` tells FastAPI *"read this from the **request body**, validate it, throw 422 if bad."*

**Interview answer:** *"I write zero validation logic — FastAPI returns a 422 with the exact offending field before my code runs."*

</details>

---

### Q13. Two traps when writing a Pydantic request schema.
<details><summary>Answer</summary>

1. **Don't put the target in the input.** An early draft included `loan_status` — that's what the model *predicts*, the answer, not an input. A client filling a loan form doesn't know it.
   > **Rule: the output never belongs in the input schema.**
2. **Field names are a contract.** A typo (`cb_person_defualt_on_file`) becomes the DataFrame column name → `preprocess_input` reaches for the correct spelling → `KeyError` → 500. Field names must match the downstream pipeline's expected columns **letter-for-letter**.

</details>

---

### Q14. Your schema has 11 fields but the model trained on 17 features. Why the mismatch?
<details><summary>Answer</summary>

> *"The 17 are **post-preprocessing** — one-hot and label-encoded columns. A client only knows the raw fields: home ownership as one text value, grade as a letter. So my Pydantic schema mirrors the **~11 raw fields a human actually has**, and I reuse the same `preprocess_input` function from `src/` to expand raw → 17. The API never reimplements preprocessing — single source of truth, so CLI and API give identical answers."*

If the API reimplemented preprocessing, the **same applicant could get different scores through different doors** = drift.

</details>

---

### Q15. Why POST and not GET for `/predict`?
<details><summary>Answer</summary>

`POST` because we **send** a structured payload (11 fields) in the **request body** as JSON. `GET` is for retrieving existing data and crams params into the **URL** (`?income=50000&...`) — clumsy and exposed for a 12-field application.

> **The real distinction isn't "GET reads" — it's WHERE THE DATA LIVES: GET → URL, POST → body.**

</details>

---

### Q16. Where do you load the model, and why?
<details><summary>Answer</summary>

> *"At **module level**, so it loads once when Uvicorn imports the app at startup and stays in memory. Loading it inside the endpoint would re-read disk and deserialize a multi-MB pickle **on every request** — slow, memory-heavy, and a crash risk under load."*

```python
app = FastAPI()

# load once at startup (module-level code runs once at import)
with open("src/config/config.yaml") as f: config = yaml.safe_load(f)
with open(config["artifacts"]["model_path"], "rb") as f: model = pickle.load(f)
with open(config["artifacts"]["features_path"]) as f: features_cols = json.load(f)
```

</details>

---

### Q17. Write the `/predict` endpoint and name its three gotchas.
<details><summary>Answer</summary>

```python
@app.post("/predict")
def predict(application: LoanApplication):
    df = pd.DataFrame([application.model_dump()])                     # (1)
    processed = preprocess_input(df, features_cols)
    prob_of_default = float(model.predict_proba(processed)[:, 1][0])  # (2)
    prediction      = int(model.predict(processed)[0])                # (2)
    prob_of_default = round(prob_of_default, 3)                       # (3)
    status = "WILL DEFAULT" if prediction == 1 else "WILL NOT DEFAULT"
    return {"prediction": status, "probability": prob_of_default}
```

1. **Pydantic → 1-row DataFrame:** `model_dump()` → dict; wrap in a **list** so pandas reads it as *one row*, not columns
2. **NumPy → native Python for JSON:** sklearn returns `np.int64`/`np.float64`, which FastAPI's JSON serializer **can't serialize** (→ 500). **Match the wrapper to the number:** probability 0.73 → **float**; class 0/1 → **int**. *(Slip: writing these swapped — `int()` on a probability truncates 0.73 → 0, destroying it.)*
3. **`round()` returns a value** — `round(x, 3)` alone does nothing; you must **reassign**. Same family as `.fit()` returning the estimator and `df.sort_values()` returning a new frame.

</details>

---

### Q18. What is training-serving skew? Give your real example.
<details><summary>Answer</summary>

> *"It's when preprocessing at **serving** time differs from **training** time, so the model gets inputs encoded differently than it learned on — **silently wrong predictions, no error**."*

**The bug:** both `preprocess.py` (training) and `preprocess_input` (prediction) did
```python
le = LabelEncoder()
df["loan_grade"] = le.fit_transform(df["loan_grade"])   # ← fit at PREDICT time
```

`fit_transform` = `fit` (learn categories *from this data*) + `transform`. **At predict time you must never `fit`.**

- **Single applicant (API):** one grade present → encoded `0` → the model always saw grade **A**. Grade completely ignored.
- **CSV batch (CLI):** correct only *by luck* — if all 7 grades are present, alphabetical sort coincidentally matches training. If only {C,D,F} present → renumbered 0,1,2 → scrambled.

**Symptom found empirically:** same applicant with `loan_grade` C then G → **identical 0.188**.

</details>

---

### Q19. Why was the *model* fine even though the encoding was broken?
<details><summary>Answer</summary>

Training ran on the **full dataset** (all A–G present), so `LabelEncoder` sorted A→0 … G→6 correctly and the model genuinely **learned** grade.

**The bug was only at serving time.** That's what makes training-serving skew dangerous: no crash, just quietly-wrong predictions.

</details>

---

### Q20. What was the fix, and why that option?
<details><summary>Answer</summary>

A **shared, deterministic mapping** used identically on both sides:

```python
# src/config/constants.py  (single source of truth)
LOAN_GRADE_MAP = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 6}
```

Applied via `df["loan_grade"] = df["loan_grade"].map(LOAN_GRADE_MAP)` in **both** `preprocess.py` and `preprocess_input`. **No retrain needed** — the map reproduces the exact numbers training's LabelEncoder already produced.

**Why the explicit map over "save the encoder":** grade is **ordinal** (A<…<G), so a hardcoded map is deterministic, needs no artifact, is self-documenting, and **can't collapse on a single row**.
*Save-the-encoder (fit at training + pickle + `transform`-only at predict) is the right pattern when categories are **unordered** or unbounded.*

**General cure:** *fit transforms once at training, persist them, only `transform` at serve time — never `fit` on prediction data.* (Applies to encoders, scalers, imputers, vocabularies.)

</details>

---

### Q21. Verification — how did you prove the skew bug was dead?
<details><summary>Answer</summary>

```
Before fix: grade C → 0.188,  grade G → 0.188   (frozen, grade ignored)
After fix:  grade C → 0.217 (WILL NOT DEFAULT)
            grade G → 0.625 (WILL DEFAULT)      ← verdict flipped
```

Fixing one line moved G's default probability from a frozen 0.188 to 0.625 — proving grade is now **live**, *and* that credit grade is a strong default predictor (matches domain knowledge).

</details>

---

### Q22. Why did one-hot encoding survive the same single-row path but label encoding didn't?
<details><summary>Answer</summary>

> *"My prediction preprocessing has a **realignment net** after `get_dummies` — re-adding any missing one-hot columns as 0 and reordering:*
> ```python
> for col in feature_columns:
>     if col not in df: df[col] = 0
> df = df[feature_columns]
> ```
> *That net repairs one-hot output. But `loan_grade` is a **single, always-present column**, so it sails straight through carrying its wrongly-fit value. **The realignment only protects column PRESENCE, not the VALUES inside a column that's always there.**"*

</details>

---

### Q23. What edge case is still open in the `/predict` schema?
<details><summary>Answer</summary>

`.map()` returns **NaN** for any grade not in the dict (`"Z"`, lowercase `"c"`), and Pydantic currently allows any `str`.

**Future hardening:** constrain with `Literal["A", ..., "G"]` or an `Enum` so FastAPI bounces it with a clean **422** before `preprocess_input` ever runs.

</details>
