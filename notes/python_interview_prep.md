---
name: python-interview-prep
description: "Python interview prep track — curriculum, format, file locations"
metadata: 
  node_type: memory
  type: project
  originSessionId: c3225af0-d2a0-415a-b37b-6390b99621ef
---

Started 2026-06-17. User is learning Python concepts to be **interview-fluent** ("speak
like an expert") for ML/AI Engineer roles in Canada. Same teaching style as the ML track
(layman → technical → code-he-writes-himself-with-hints-only → why → interview Q&A).

**Chosen path:** front-load the differentiators (the topics that separate candidates),
NOT the full Tier-1 sweep. Order:
1. First-class functions & closures ✅ DONE (2026-06-17) — nailed all 3 tasks incl. `__closure__` cell
2. Decorators ✅ DONE (2026-06-17) — built/broke/fixed it himself, proved `@` == `func=dec(func)`, covered `*args/**kwargs` + `functools.wraps`. Connected to his FastAPI `@app.get` usage.
3. Iterators vs generators (yield, lazy eval) ← NEXT
4. Context managers
5. GIL + threading vs multiprocessing vs async
6. Memory management & GC
7. Dunder methods / data model
8. Classic gotchas (mutable default args, late-binding closures) — woven in

**Files live in `~/Desktop/machineLearning/python_tut/` (NOT the credit-risk repo):**
- `python_concepts.md` — deep learning notes
- `python_revision.md` — cram sheet (one tight block/concept: one-liner, snippet,
  say-it-out-loud, burn-in phrases, likely follow-up). For night-before revision.
  User reads it via `open python_revision.md`.

Estimated ~6–8 weeks to interview-fluent given his parallel ML/MLOps tracks. Plan to
interleave mock-interview drills after ~10 concepts. Same hints-not-answers rule applies
(see [[feedback_hints_not_answers]]).
