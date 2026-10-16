---
name: Accelerated Roadmap (5 months)
description: Compressed roadmap — front-loads MLOps, defers DL/NLP, targets applications in Month 5 with 4 deployed projects
type: project
originSessionId: 4c514386-fa61-43a7-a782-728326e849cf
---
## Why This Roadmap Exists

The original 8-month roadmap front-loads ML algorithms and defers MLOps to Month 4. For Canadian junior ML/MLOps market (2026), this is suboptimal:
- **Deployed projects > More algorithms** for hiring signals
- **MLOps + SQL are table stakes** for juniors — need them early
- **DL/NLP are bonus** for junior ML roles, not baseline
- **Waiting until Month 7-8 = 3 months of lost earning potential**

This compressed plan: **5 months to applications** with 4 deployed projects.

---

## Goals
- Start applying for junior ML Engineer + MLOps roles in **Month 5**
- Target: Canadian market (startups first, then mid-size, then big tech)
- Deliverables at apply time:
  - 4 fully deployed projects (live demo URLs)
  - FastAPI + Docker + MLflow + CI/CD on all
  - At least 1 project deployed on AWS (ECR + Lambda/ECS)
  - SQL + PostgreSQL + Airflow experience
  - Clean READMEs + architecture diagrams + model cards

## Trade-offs Accepted
- **Excluded:** Project 7 (NLP/LLM/RAG/AI Agents) → covered in original roadmap.md only
- **Excluded:** Project 8 (CNN image classification) → only if targeting CV roles later
- **Compressed:** SQL + Airflow from 4 weeks → 2 weeks (direct project application)
- **In-progress during applications:** Neural Networks (Project 6)

---

## Month 2 (CURRENT) — Finish Core ML Concepts

### Week 2 (current)
```
Day 1 ✅ Outliers (IQR, Z-score) — applied to Project 2
Day 2 ✅ Feature Engineering — Project 2
Day 3 ✅ SMOTE — Project 1 A/B experiment (class_weight won)
Day 4    Evaluation metrics deep-dive — ROC-AUC, precision-recall curves, threshold tuning
Day 5    Prep for clustering + polish Project 1 (push SMOTE branch findings)
```

### Week 3 — Clustering + Start Project 3
```
Day 1    K-Means layman + concepts → setup Project 3 (Customer Churn) structure
Day 2    K-Means deep dive — centroids, Elbow Method → run K-Means on Project 3
Day 3    DBSCAN + Silhouette Score → compare K-Means vs DBSCAN
Day 4    Train RF, XGBoost, NB on Project 3 — compare models
Day 5    Push Project 3 progress + revision
```

### Week 4 — SHAP + Finish Project 3
```
Day 1    SHAP concepts → add SHAP to Project 1 (credit risk) — generate plots
Day 2    SHAP deep dive (force/summary plots) → add SHAP to Project 3
Day 3    Project 3 — add prediction pipeline + --predict CLI
Day 4    Project 3 — polish, README, test everything
Day 5    Project 3 ✅ COMPLETE — push to GitHub
```

**Month 2 Output:** 3 completed ML projects + full ML concepts covered

---

## Month 3 — MLOps Sprint (FRONT-LOADED)

**Goal:** Every project becomes a deployable, containerized, tracked API with CI/CD and cloud exposure.

### Week 1 — FastAPI
```
Day 1    API concepts + REST + FastAPI basics → setup FastAPI structure for Project 1
Day 2    FastAPI deep dive (endpoints, Pydantic, validation) → build /train, /predict, /health for Project 1
Day 3    Add FastAPI to Project 2 (regression endpoints)
Day 4    Add FastAPI to Project 3 (classification + explainability endpoints)
Day 5    pytest + test client — test all 3 APIs — push
```

### Week 2 — MLflow + Docker
```
Day 1    MLflow concepts (experiment tracking, runs, artifacts) → add to Project 1
Day 2    MLflow model registry (versioning, staging, production) → add to Projects 2, 3
Day 3    Docker concepts + write Dockerfile for Project 1
Day 4    Dockerize Projects 2, 3 + docker-compose for Project 3 (app + DB)
Day 5    Test all containers — runs locally via docker — push
```

### Week 3 — CI/CD + Cloud Introduction
```
Day 1    GitHub Actions concepts → CI workflow for Project 1 (lint + test on push)
Day 2    CI/CD deep dive → add CI/CD to Projects 2, 3
Day 3    AWS basics — IAM, S3, ECR, Lambda
Day 4    Deploy Project 1 container to AWS (ECR + Lambda or ECS Fargate) — live URL
Day 5    Test cloud deployment + push everything
```

### Week 4 — Monitoring + Polish + Public Demos
```
Day 1    Monitoring basics — Prometheus concepts + logging improvements
Day 2    Drift detection concept → add lightweight drift detection to Project 1
Day 3    Deploy Project 2 publicly (Hugging Face Spaces or Render)
Day 4    Deploy Project 3 publicly → 3 live demo URLs total
Day 5    Update all READMEs with live demo links + architecture diagrams
```

**Month 3 Output:** 3 deployed projects + FastAPI + Docker + MLflow + CI/CD + cloud exposure + 3 live demo URLs

---

## Month 4 — SQL + Project 4 (Compressed Data Engineering)

**Goal:** SQL proficiency + Project 4 built on PostgreSQL with Airflow retraining.

### Week 1 — SQL Fundamentals (Applied Directly)
```
Day 1    PostgreSQL setup + SELECT, WHERE, ORDER BY → query Project 1 data
Day 2    JOINs (INNER, LEFT, RIGHT, FULL) → Project 4 dataset exploration
Day 3    GROUP BY, HAVING, aggregates → build Project 4 feature queries
Day 4    Subqueries + CTEs → rewrite complex Project 4 queries
Day 5    Practice SQL interview questions (LeetCode easy+medium) + push
```

### Week 2 — Advanced SQL + SQLAlchemy
```
Day 1    Window functions (ROW_NUMBER, RANK, LAG, LEAD) → rank patients by risk
Day 2    Indexes + query optimization → add indexes to Project 4 DB
Day 3    SQLAlchemy → connect Python to PostgreSQL
Day 4    Replace CSV loading in Project 4 with SQLAlchemy
Day 5    Full pipeline test — DB → train → predict → push
```

### Week 3 — Build Project 4 (Disease Risk Prediction)
```
Day 1    Project 4 schema design + data load into PostgreSQL
Day 2    Train pipeline — reads from DB (RF, XGBoost, NB, SVM)
Day 3    Predict pipeline — stores predictions in DB
Day 4    Add FastAPI + Docker to Project 4 (reuse Month 3 patterns)
Day 5    Push Project 4 with deployed API
```

### Week 4 — Airflow + Polish Project 4
```
Day 1    Airflow concepts (DAGs, operators, scheduling)
Day 2    Setup Airflow for Project 4 — build retraining DAG
Day 3    Schedule Project 4 retraining (weekly via cron) + add CI/CD
Day 4    Deploy Project 4 to cloud + write strong README
Day 5    Project 4 ✅ COMPLETE — 4 deployed projects total
```

**Month 4 Output:** 4 deployed projects + SQL + PostgreSQL + SQLAlchemy + Airflow

---

## Month 5 — Apply + Polish + Job Hunt

**Goal:** Polish portfolio, resume, LinkedIn, and actively apply.

### Week 1 — Portfolio & Polish
```
Day 1    Streamlit UIs for Projects 1, 2 (hosted on HF Spaces or Streamlit Cloud)
Day 2    Streamlit UIs for Projects 3, 4
Day 3    Build portfolio website (Next.js or static HTML — keep simple)
Day 4    Model cards + architecture diagrams for all 4 projects
Day 5    Polish GitHub profile — pinned repos, profile README, consistent naming
```

### Week 2 — Resume + Interview Prep
```
Day 1    Resume — one-page, quantified impact (recall numbers, project scope)
Day 2    LinkedIn — optimize headline, About section, Featured projects
Day 3    Mock interview — ML concepts (bias-variance, overfitting, metrics)
Day 4    Mock interview — SQL (joins, CTEs, window functions)
Day 5    Mock interview — system design (design an ML system)
```

### Week 3 — Start Applying (15+ per week)
```
Day 1    Target list — 50 Canadian companies (startups, mid-size, remote-friendly)
Day 2    Apply to 10 startups (warmer feedback loops)
Day 3    Apply to 10 mid-size companies + reach out for 2-3 referrals on LinkedIn
Day 4    Apply to 5 more + start Project 6 (Neural Network — PyTorch basics)
Day 5    Review applications — track in spreadsheet (company, role, date, status)
```

### Week 4 — Continue Applications + Project 6 Progress
```
Day 1    Apply to 10 more + Project 6 — setup + forward pass
Day 2    Apply to 10 more + Project 6 — training loop
Day 3    Apply to 10 more + Project 6 — regularization + evaluation
Day 4    Interview prep for any callbacks received
Day 5    Continue hunt + weekend polish on weakest project
```

**Month 5 Output:** Active job search + 4 polished deployed projects + Project 6 (NN) in progress

---

## Month 6+ — Interviewing + Continuous Learning

**While applying and interviewing:**

### Project 6 — Neural Networks (complete)
- Add to resume as "in progress" → "complete" mid-hunt
- Shows ongoing learning — interviewers love this

### Optional: Advanced MLOps
- Kubernetes basics (if rejected from infra-heavy roles)
- Terraform (if applying to infra/platform teams)

### Note on Project 7 and Project 8
- **Project 7 (NLP/LLM/RAG/AI Agents)** — NOT part of this accelerated plan. See original `roadmap.md` for full coverage. Build only after landing first role or if pivoting to AI Engineer track.
- **Project 8 (CNN Image Classification)** — skip unless targeting Computer Vision roles.

---

## Application Strategy (Canadian Market)

### Target Mix (Month 5 start)
```
50% Startups (10-100 employees)          — fast feedback, hire on potential
30% Mid-size tech (100-1000 employees)   — balance of rigor and speed
15% Scale-ups (Shopify-style)            — big signals but slow
 5% Big tech (FAANG-Canada)              — low probability, high reward
```

### Role Types to Target
```
Primary:     Junior ML Engineer, Junior Data Scientist (ML-leaning), MLOps Engineer (Junior)
Secondary:   Associate ML Engineer, ML Engineer I, Applied Scientist (Junior)
Note:        AI Engineer roles require NLP/LLM/RAG — not covered in this accelerated plan
```

### Application Cadence
```
Month 5 Week 3+: 15-20/week
Month 6:         20+/week (if no offers)
Month 7:         Adjust based on feedback
```

### Networking (Start NOW — Month 2, don't wait)
```
- Weekly LinkedIn post about learning (1-2/week)
- Connect with 10 ML engineers at target companies per week
- Attend 1 local ML meetup per month (Toronto/Vancouver/Montreal/remote)
- Join Canadian ML Discord/Slack communities
- By Month 4: warm connections at 30+ target companies
```

---

## Success Metrics

### End of Month 3
- [ ] 3 projects deployed (live URLs)
- [ ] Docker + FastAPI + MLflow + CI/CD on all 3
- [ ] 1 project on AWS

### End of Month 4
- [ ] 4 deployed projects
- [ ] SQL + PostgreSQL + SQLAlchemy proficient
- [ ] Airflow experience

### End of Month 5
- [ ] Portfolio website live
- [ ] 50+ applications submitted
- [ ] 3-5 first-round interviews
- [ ] Project 6 (NN) completed

### Month 6-7
- [ ] First offer received OR
- [ ] Project 6 (NN) complete + continued interviewing

---

## Risks & Mitigations

**Risk 1:** Market is brutal for juniors in 2026
**Mitigation:** Network from Month 2 (NOW), not Month 5. Referrals unlock 70%+ of junior roles.

**Risk 2:** Rushed MLOps = sloppy deployments that break in interviews
**Mitigation:** Do Month 3 thoroughly — don't move on until each project is genuinely deployable.

**Risk 3:** No DL on resume may filter out some roles
**Mitigation:** Project 6 (NN) in progress during Month 5+ interviews. Most junior ML roles don't require DL.

**Risk 4:** Competitors have more projects (8 vs your 4)
**Mitigation:** Your 4 are DEPLOYED + TESTED + DOCUMENTED. Beats 8 notebook-only projects every time.

**Risk 5:** Learning exhaustion during job hunt
**Mitigation:** Month 5 splits time: ~60% applying, 40% Project 6. Sustainable pace.

---

## Key Decision Points Already Made

- ✅ **Skip CNN (Project 8)** unless targeting CV roles
- ✅ **Exclude Project 7 (NLP/LLM/RAG)** from this accelerated plan — lives only in original roadmap.md
- ✅ **Pick AWS** for Canadian market (more common than GCP)
- ✅ **Start networking Month 2** (NOW)
- ✅ **Apply with 4 projects**, not 8

---

## Quick Reference — Compressed vs Original

| Milestone | Original (8 months) | Compressed (5 months) |
|-----------|--------------------|-----------------------|
| Start applying | Month 7-8 | **Month 5** |
| Projects at apply | 8 (mixed quality) | 4 (all deployed) |
| MLOps coverage | Month 4 | **Month 3** |
| Cloud exposure | Not explicit | ✅ Month 3 |
| SQL coverage | Month 3 (4 weeks) | Month 4 (2 weeks) |
| DL at apply | Full | In progress |
| NLP/LLM at apply | Full | Deferred |
| Total time to job hunt | 32 weeks | **20 weeks** |

**Time saved: ~12 weeks (3 months) of potential lost earnings**

---

## Remember

> "Done deployed projects beat perfect unbuilt ones."
> "Junior roles hire on potential + deployable skills, not breadth."
> "Networking unlocks more doors than resumes — start today."

This roadmap is a direction, not a contract. Adjust as you go.
