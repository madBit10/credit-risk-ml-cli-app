---
name: Don't save production artifacts from notebooks — let the pipeline do it
description: Engineering principle — separation between exploration (notebook) and production (pipeline) artifacts
type: feedback
originSessionId: 886116a9-17ef-4fbf-91e4-407a76e68cb1
---
# Notebooks explore, pipelines persist

When developing a project, do NOT write production artifacts (models, scalers, thresholds, metrics JSON) from notebook cells. Let the training pipeline (e.g., `training_pipeline.py`) handle all artifact saves.

## Why
- Notebook-saved artifacts are **orphans** — not tied to a reproducible training run, can drift from what the pipeline actually produces
- Pipelines re-train and re-save together; notebooks don't, so notebook artifacts become stale the moment the pipeline runs
- Mixing exploration writes with production writes makes it unclear which file is the "source of truth"
- This is the pattern user used successfully in Project 1 (credit_risks_ml_cli_app) — pipeline writes artifacts, notebook doesn't

## How to apply
- **In notebooks during exploration/decision-making:** print results, document decisions in markdown cells, and record what should be wired into the pipeline. Do NOT call `json.dump`, `joblib.dump`, etc.
- **In pipelines during production code:** save all artifacts there, with consistent paths under `artifacts/` (models/, metrics/, scalers/, etc.)
- **For threshold tuning specifically:** notebook decides the threshold + documents the criterion; `training_pipeline.py` saves `chosen_threshold.json` after training
- User flagged this proactively while building Project 3 — they want this pattern applied across all projects going forward

## Signal to watch for
If you find yourself writing `json.dump`, `joblib.dump`, `pickle.dump`, or `to_csv` inside a notebook cell during development — pause and ask: "Should the pipeline be doing this instead?" The answer is almost always yes.
