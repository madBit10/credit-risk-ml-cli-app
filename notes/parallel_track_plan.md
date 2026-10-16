---
name: Parallel-track plan (Month 2 finish + Month 3 MLOps start)
description: Two-track cadence — Project 3 ML completion alternating with Project 1 MLOps. Decided 2026-05-18.
type: project
originSessionId: 547c35df-19fb-458b-b46d-c6485333d7de
---
## Decision
Start Month 3 (MLOps) in parallel with finishing Month 2 Week 3-4 ML work, instead of sequential.

**Why:** Moves deployment skills forward without abandoning ML depth. MLOps uses different mental muscles (HTTP, containers) than ML theory — alternating reduces same-domain fatigue. Doesn't save calendar time, but diversifies what each week feels like.

**How to apply:** Two tracks, alternating days. NEVER parallelize on the same project — each track gets its own project to avoid moving-target bugs.

## Track structure
- **ML track → Project 3 (ecommerce_churn_ml)**: DBSCAN → XGBoost → SHAP → prediction pipeline + `--predict` CLI
- **MLOps track → Project 1 (credit-risk-ml-cli-app)**: FastAPI → MLflow → Docker → CI/CD → AWS (ECR + Lambda/ECS)

Project 1 is the MLOps scaffold because it's complete — no moving target. Project 3 stays the ML learning vehicle.

## Cadence
Alternating days, NOT half-sessions. One mental context per day. Half-sessions tried mentally and rejected — context-switch tax + fatigue-driven slips (FN/FP, P/R inversions per feedback_metric_definitions.md) get worse with two domains per session.

## Sequence (locked)
1. **2026-05-19 (next session)** — Project 3 prediction pipeline + `--predict` CLI. Hard blocker: Month 3 Week 1 Day 4 expects FastAPI `/predict` on Project 3, which needs this first.
2. **2026-05-20** — FastAPI Day 1 on Project 1 (concepts + scaffold + `/health`)
3. **2026-05-21** — DBSCAN + Silhouette on Project 3
4. **2026-05-22** — FastAPI Day 2 on Project 1 (`/train`, `/predict` endpoints, Pydantic validation)
5. **2026-05-23** — XGBoost on Project 3 (multi-model bake-off)
6. **2026-05-24** — MLflow setup on Project 1
7. Continue alternating: SHAP ↔ Docker ↔ CI/CD ↔ AWS

## Risks
- Two open threads = two places for bugs to hide. Discipline: close one within a track before opening the next.
- DBSCAN/SHAP can backslide if MLOps takes over momentum. Mitigation: ML-day cadence is non-negotiable.
- Project 3 FastAPI work (Month 3 Week 1 Day 4 originally) shifts later — only touch it AFTER Project 3 prediction pipeline exists AND its ML pieces (XGB, SHAP) are done.

## Pending retrofits
- **Project 1 prediction pipeline upgrade:** currently log-only (no CSV artifact). Retrofit to save predictions to `artifacts/predictions/predictions.csv` after Project 3 ships this pattern first. Interview narrative: "in Project 1 I just logged predictions; realized for a real CLI tool you need a CSV artifact for downstream consumption — shipped the improvement in Project 3 and back-ported to Project 1."
