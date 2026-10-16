---
name: backend-concepts
description: Revision notes (layman + technical + code + interview Q&A) for the backend+DevOps webhook project. Parallel to ML concepts.md. Started 2026-06-12.
metadata: 
  node_type: memory
  type: reference
  originSessionId: 7eaa5249-007c-4e6b-a79d-954b59a91517
---

# Backend + DevOps Concepts — Webhook Delivery Service

Revision notes for [[backend-devops-webhook-project]]. Same format as ML concepts.md: layman → technical → code → why/interview.

## Day 1 (2026-06-12/13) — Layered Architecture + FastAPI routers + Docker basics

### Layered architecture (separation of concerns)
- **Layman:** bad backend = one giant tangled file (waiter also cooks, cleans, does accounting). Good backend = layers, each one job, each talks only to the layer below: Router (waiter) → Service (chef) → Repository (pantry) → DB.
- **Technical:** single-responsibility + separation of concerns. Payoffs: testability (fake the repo to unit-test the service), swappability (change DB = rewrite only repo), schemas as the API contract decoupled from DB models.
- **Interview Q:** "why separate API schema (Pydantic) from DB model?" → so DB structure isn't leaked to clients and the two evolve independently.
- **YAGNI:** only create a layer the day it has a real job (Day 1 had no DB/logic, so no models/services/repos yet — just routers).

### FastAPI `APIRouter` + `include_router`
- Problem: `@app.get(...)` directly on `app` puts every route in one file → doesn't scale.
- Fix: define routes on an `APIRouter()` in their own module, then `app.include_router(...)` mounts them.
- `health.py`: `from fastapi import APIRouter; router = APIRouter(); @router.get("/health") def health_check(): return {"status":"ok"}`
- `main.py`: `from app.api.routes import health; app = FastAPI(); app.include_router(health.router)`
- **Import gotcha learned:** `from app.api.routes import health` imports the MODULE (use `health.router`). `from app.api.routes.health import health` fails — there's no `health` object inside the module (only `router` + `health_check`). Module import scales better (no name clash when many files all name their router `router`).
- `__init__.py` (can be empty) marks a folder as a Python package so `from app.api.routes import ...` resolves.

### Docker basics
- **Layman:** container = sealed box with app + exact deps + pinned Python; runs identically on laptop/CI/cloud. Kills "works on my machine."
- **Image** = blueprint (built from Dockerfile). **Container** = running instance of an image.
- Dockerfile instructions: FROM (base), WORKDIR (sets the "current dir" inside container; COPY relative paths resolve against it), COPY+RUN (deps), COPY (code), EXPOSE (documents port), CMD (what runs on start).
- **`WORKDIR` sets the room; `COPY` moves the furniture in; relative paths measured from that room.**
- **GOTCHA 1 — layer caching (most-asked Docker interview point):** copy requirements.txt + `pip install` BEFORE copying app code. Docker caches each instruction as a layer; deps change rarely, code changes constantly — installing deps first means code edits don't bust the dependency cache → fast builds.
- **GOTCHA 2 — bind `0.0.0.0` not `127.0.0.1` in CMD:** inside a container 127.0.0.1 is only reachable from within the container; 0.0.0.0 listens on all interfaces so the mapped port works.
- **`EXPOSE` only documents the port; `-p host:container` on `docker run` actually publishes it.**
- CMD exec form `["uvicorn","app.main:app","--host","0.0.0.0","--port","8000"]` (JSON array) preferred over string — runs without a shell wrapper → cleaner signal handling / graceful shutdown.
- Build: `docker build -t webhook-delivery-service .` (`-t`=tag/name, `.`=build context). Run: `docker run -p 8000:8000 webhook-delivery-service`.
- `.dockerignore` (like .gitignore for the build context): exclude venv/, __pycache__/, .git/, .env, tests/, docs → smaller/cleaner image.

## Day 2 (2026-06-17) — Data Layer: why DB + ORM, docker-compose + Postgres

### Why a database + why an ORM
- **Layman:** Day 1 app had no memory (data in RAM, gone on restart). DB = durable filing cabinet; survives restarts/crashes. Non-negotiable for a webhook service (a promised event can't vanish on restart). **Postgres** = the relational DB. **ORM** = translator between Python objects and SQL. **SQLAlchemy** = ours.
- **One-liner def:** ORM maps class↔table, instance↔row, attribute↔column; you manipulate objects, it emits SQL.
- **Why an ORM (interview):** (1) Python not raw SQL strings, (2) SQL-injection protection (parameterized), (3) DB-agnostic/swappable, (4) manages connections/sessions/transactions.
- **Trade-off (senior point):** abstraction can cause inefficient queries (**N+1 problem**); drop to raw SQL for hot/complex paths. Know the ORM AND its escape hatches.
- **Ties to layers:** Repository is the ONLY layer that imports/uses SQLAlchemy → service + router stay DB-agnostic, testable, swappable. (Why we built layers first.)

### docker-compose
- **Layman:** Day 1 ran one container by hand. Now 2 programs must run together (app + Postgres). `docker-compose.yml` declares all pieces, one command `docker compose up`. Compose makes a shared network → services reach each other **by service name** (app → host `db`, not an IP).
- **Service fields:** `image:` (prebuilt, pin version not `:latest`) or `build:` (from local Dockerfile); `environment:` (Postgres reads POSTGRES_USER/PASSWORD/DB on first boot); `ports: - "HOST:CONTAINER"`; `volumes:`.
- **⚠️ THE TWO-`volumes:` GOTCHA (fought through it today):** a complete file has TWO `volumes:` keys. (①) **inside the service** = a LIST (`- db-data:/var/lib/postgresql/data`, dash, colon, NO space) → mounts the volume. (②) **top-level**, sibling of `services:` = a MAPPING (`db-data:`, no dash, no path) → declares the named volume. Both required; ① uses, ② declares, same name links them. `name: /path` (space) = mapping = wrong inside service; `- name:/path` (dash, no space) = list = right.
- **YAML root cause of all the mistakes:** list = `- item` (dash); mapping = `key: value` (colon+space). `ports` + service `volumes` are lists; `environment` + top-level `volumes` are mappings.
- **Why the volume matters:** without it `docker compose down` wipes tables. Named volume persists data outside the container = durability.
- **Postgres two-phase first boot (don't panic):** phase 1 `initdb` (creates cluster + DB + user → `CREATE DATABASE` then `server stopped`), phase 2 boots real server. Mid-log "shutting down" is NORMAL. Success = `database system is ready to accept connections` (listening on `0.0.0.0:5432` — same 0.0.0.0 lesson as Day 1 CMD). Future boots skip init (data persists in volume).
- **Commands:** `docker compose up [-d]` (-d = detached, frees terminal), `docker compose logs -f db`, `docker compose ps`, `docker compose down` (volume survives).

### Status
Steps 1–2 of Day 2 done (DB+ORM concept, Postgres running). NEXT: (3) SQLAlchemy engine+session, (4) pydantic-settings + `.env` (also move POSTGRES_* secrets out of compose into .env), (5) first model = `endpoints` table. Repo notes: `notes/day-02-data-layer-postgres-compose.md`. Branch suggested: `feat/data-layer`.

## 🫏 Donkey ↔ Technical mapping (recall aid for the whole webhook project)

Story: two farms. Farm A grows carrots (Producer). Farm B wants to know the instant one is ready (Subscriber). We are the **donkey delivery company** in the middle (the webhook delivery service) — our job is to carry "carrot ready!" messages from A to B *reliably*, even when B's door is locked. Interview trick: lead with the technical term, then drop the donkey line as the "explain simply" follow-up.

| Donkey language | Technical term |
|---|---|
| Carrot farm (sends news) | Producer / Publisher |
| Farm that wants the news | Subscriber / Consumer |
| The donkey delivery company (us) | Webhook delivery service |
| Farm B's door/address | Endpoint (subscriber URL) |
| "Carrot is ready!" message | Event |
| Note: "I'll bug you when there's news" | Webhook |
| Donkey asking "ready yet?" every 5 min | Polling (wasteful) |
| Donkey walks over and hands the note | HTTP POST |
| "We're open and healthy!" bell | `/health` endpoint |
| Door locked? Come back and try again | Retries |
| Wait 1 min, then 2, then 4… | Exponential backoff |
| …and add a random few seconds | Jitter (avoid retry stampede) |
| The "couldn't deliver" basket | Dead-letter queue (DLQ) |
| Don't deliver the same carrot twice | Idempotency |
| "The message WILL get there" | At-least-once delivery |
| Secret stamp on the note | HMAC signature |
| The trip logbook | Delivery attempt logging |
| Donkeys working in the back so you don't wait | Async / background workers + queue |
| Note's journey: waiting → out for delivery → delivered | Status / state machine |
| Front desk vs chef vs storeroom | Layered architecture (router → service → repository) |
| A tray of related services | `APIRouter` |
| The magic shipping box | Docker container |
| Box blueprint vs an opened box | Image vs container |
| The company's filing cabinet | Database (Postgres) |
| Membership card to use the company | API-key auth |
| "Only X donkeys per hour" | Rate limiting |

## 🎤 Interview pitch — how to introduce the project

**⚠️ Honesty rule:** only claim what's actually BUILT at interview time. Today (Day 1: scaffold + /health + Docker) the truthful framing is "I'm building…" + describe the design. Upgrade "designing" → "built" as each week completes.

**30-second elevator pitch:**
> "I built a reliable webhook delivery service — the infrastructure layer that guarantees an event eventually reaches its subscriber, even when the receiver is down or failing. Same kind of system that powers Stripe's and GitHub's webhooks. The interesting part isn't sending an HTTP request — it's making delivery reliable: retries with exponential backoff, a dead-letter queue for messages that keep failing, idempotency so retries don't double-process, and HMAC signatures so receivers can verify authenticity. Built with FastAPI, Postgres, and Redis-backed async workers, fully containerized with Docker and a CI/CD pipeline."

**Deeper version (when they dig in):** lead with the problem (polling is wasteful → webhooks → naive fire-and-forget loses events → my service is the reliable middle layer). Then: layered FastAPI (routers/services/repositories) + Postgres durable storage + Redis background workers (accept decoupled from deliver, returns 202 immediately) → workers retry w/ backoff+jitter → N failures → replayable DLQ → every attempt tracked in a state machine → HMAC-signed → at-least-once delivery (hence idempotency matters receiver-side). DevOps: Docker + docker-compose (Postgres+Redis) + GitHub Actions CI/CD + cloud deploy + monitoring.

**Why it works:** leads with the problem not the tech; names the hard parts (backoff/DLQ/idempotency/at-least-once = senior-flavored terms); relatable anchor (Stripe/GitHub).

## Git / hygiene
- `.gitignore` principle: never commit (a) generated files (`__pycache__/`, `*.pyc`, `venv/`) or (b) secrets (`.env`). Leaked `.env` on public GitHub = real incident (bots scrape within minutes).
- `pip freeze > requirements.txt` dumps the FULL pinned dependency tree (transitive deps included) → reproducible env. `pip freeze` takes no package name.
- A branch ref doesn't exist until its first commit (`git branch` lists nothing on an unborn branch; switching away from an unborn branch deletes it).
- Rename branch: `git branch -m new` (current) / `git branch -m old new` (other).
