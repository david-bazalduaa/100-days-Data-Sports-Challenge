---
title: Unified Sports Analytics API
emoji: "\u26BD"
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
pinned: false
short_description: Production FastAPI serving Football xG, NFL WP, DraftEdge, Match Simulation & Scouting
---

# Unified Sports Analytics Inference API

Production FastAPI inference service built as part of the **100 Days of Data & Sports Challenge** (Phase 4).

## Live Endpoints

- `GET /` : Service metadata and discovery links
- `GET /health` : Real model-registry liveness probe
- `GET /docs` : Interactive OpenAPI Swagger documentation
- `GET /api/v1/models` : Preloaded model suite inventory and metadata
- `POST /predict/xg` : Calibrated Football Expected Goals (single or batch)
- `POST /predict/nfl-wp` : Two-Stage NFL Win Probability and Drive Outcomes
- `POST /predict/draft` : NFL DraftEdge AV valuation, draft tiers, and opt-in SHAP drivers
- `POST /simulate/match` : Bivariate Poisson Match Simulator (Top 5 Europe + Liga MX)
- `POST /scout/similar` : Robust-scaled cosine similarity FootballScout engine

## Architecture

- Multi-stage hardened `python:3.11-slim` Docker image running as non-root `appuser`
- FastAPI `lifespan` preloading of all 5 serialized `.joblib` models and the scouting Parquet store
- Strict Pydantic v2 input validation with sports-physics guards
