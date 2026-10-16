---
name: backend-devops-webhook-project
description: New standalone project (started 2026-06-12) — reliable webhook delivery service to learn core Python backend + DevOps; front-loads ~80% of MLOps. Webhook concept + 4-6 week plan.
metadata: 
  node_type: memory
  type: project
  originSessionId: 7eaa5249-007c-4e6b-a79d-954b59a91517
---

# Reliable Webhook Delivery Service — backend + DevOps learning project

**Decided 2026-06-12.** User pivoted from the ML track to learning **pure Python backend** (for software-engineer / backend interviews) + **DevOps**, via a new from-scratch project. Rationale: backend is the foundation under MLOps, and DevOps ≈ 80% of MLOps — so this front-loads both. Learn the patterns cleanly in this standalone project, then **back-port** them into the existing ML projects (P1 credit-risk, P2 loan-amount, P3 churn).

**The project = a reliable webhook delivery service** (like Stripe/GitHub webhook infra). Producers register endpoints + emit events; the platform durably stores each event, delivers via async workers, retries failures with exponential backoff + jitter, dead-letters poison messages, signs payloads (HMAC), and logs every attempt. Chosen because it IS a distributed-systems interview question in disguise.

**Core backend taught:** layered architecture (routers→services→repositories→schemas), REST design, Pydantic, SQLAlchemy ORM + Postgres, Alembic migrations, async job queue (Redis + workers), retries/backoff/DLQ/idempotency, at-least-once vs exactly-once semantics, HMAC signatures, API-key auth, rate limiting, pytest + TestClient, config via pydantic-settings + structured logging.

**DevOps taught (woven in from Day 1, not bolted on):** Docker + docker-compose, GitHub Actions CI/CD, Terraform (IaC), AWS ECS/Fargate (or managed host like Fly/Render), Prometheus + Grafana monitoring, health/`/metrics` endpoints, secrets management.

**Data model (3 tables):** endpoints (url, secret, event_types, is_active), events (type, payload, status), delivery_attempts (event_id, endpoint_id, attempt_number, status_code, error, next_retry_at).

**API surface:** POST/GET/DELETE /endpoints, POST /events, GET /events/{id}, GET /events/{id}/attempts, POST /events/{id}/replay. API-key auth per producer. Plus a tiny receiver test harness that can fake failures.

**Plan (~4-6 weeks, layer by layer, runs at every stage):**
- Week 1: skeleton + layered arch + Postgres + endpoint CRUD + **synchronous** delivery + tests. DevOps: Dockerize from Day 1, .env config, structured logging.
  - **Day 1 ✅ COMPLETE (2026-06-13):** repo at `~/Desktop/backend/webhook-delivery-service`. Venv + fastapi/uvicorn + requirements.txt + .gitignore. Layered skeleton `app/{main.py, api/routes/health.py}`. `/health` works via APIRouter + include_router. **Dockerized Day 1** (Dockerfile python:3.12-slim + .dockerignore) — builds + runs, /health verified through container. Git: README baseline commit on `main`, scaffold on `feat/health-endpoint`. Concepts in [[backend-concepts]].
  - **Day 2 🔶 IN PROGRESS (2026-06-17) — paused after step 2 of 5.** Data layer split into 5 steps: (1) why DB + why ORM ✅, (2) docker-compose → Postgres running ✅, (3) SQLAlchemy engine+session ⏭️ NEXT, (4) config via pydantic-settings+.env, (5) first model = `endpoints` table. **Done today:** ORM concept (class↔table, instance↔row, attr↔column; SQL-injection protection, DB-agnostic, N+1 trade-off; Repository is the ONLY layer touching SQLAlchemy). Wrote `docker-compose.yml` (postgres:16 service `db`, env POSTGRES_USER/PASSWORD/DB = example/password/exampledb, ports "5432:5432", named volume `db-data`). **Booted Postgres successfully** (`docker compose up` → "ready to accept connections"). Notes saved to repo `notes/day-02-data-layer-postgres-compose.md`. **NOT committed yet** (user drives git); suggested branch `feat/data-layer` — verify whether user created it. Warm-up quiz on Day 1 concepts = 4/4 (layers, APIRouter, Docker layer-caching, 0.0.0.0). RESUME AT: SQLAlchemy engine + session (step 3). Reminder for step 4: move `POSTGRES_*` secrets out of compose into `.env`.
- Week 2: Redis + worker → **async** delivery + attempt logging. DevOps: GitHub Actions CI (lint+test).
- Week 3: retries + backoff + jitter + DLQ + replay + idempotency. DevOps: CD (build+push image), health + /metrics (Prometheus), Alembic in pipeline.
- Week 4: HMAC + API-key auth + rate limiting. DevOps: Terraform + deploy (AWS ECS Fargate or Fly/Render), Grafana, secrets, README + architecture diagram.

**Relationship to roadmap:** This is a deliberate detour/deepening of the MLOps half of [[parallel-track-plan]]. ML track (XGBoost bake-off + SHAP on Project 3) is **paused mid-flight** — see [[ml-bakeoff-paused]]. After this project, MLOps becomes mostly review (just add model registry / MLflow / DVC / drift on top of the DevOps base).
