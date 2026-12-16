"""Modular FastAPI APIRouter package for DraftEdge, Match Simulation, and Scouting."""

from __future__ import annotations

from api.app.routers.draft import router as draft_router
from api.app.routers.scouting import router as scouting_router
from api.app.routers.simulation import router as simulation_router

__all__ = ["draft_router", "scouting_router", "simulation_router"]
