"""Football Bivariate Poisson Monte Carlo simulation router (POST /simulate/match)."""

from __future__ import annotations

import time

import numpy as np
from fastapi import APIRouter, HTTPException, status

from api.app.dependencies import RegistryDep
from api.app.schemas import (
    InferenceMetadata,
    MatchSimulationRequest,
    MatchSimulationResponse,
    ScorelineProbability,
)
from src.models import MatchSimulator

router = APIRouter(tags=["Football"])

DEFAULT_HOME_ELO_ADVANTAGE: float = 55.0


def _extract_top_scorelines(score_matrix: np.ndarray, top_k: int = 5) -> list[ScorelineProbability]:
    """Return the top_k most probable 90-minute exact scorelines sorted descending."""
    flat_indices = np.argsort(score_matrix.ravel())[::-1][:top_k]
    n_cols = score_matrix.shape[1]
    scorelines: list[ScorelineProbability] = []
    for flat_idx in flat_indices:
        home_g, away_g = divmod(int(flat_idx), n_cols)
        prob = float(score_matrix[home_g, away_g])
        if prob > 0.0:
            scorelines.append(
                ScorelineProbability(
                    home_goals=home_g,
                    away_goals=away_g,
                    probability=round(prob, 5),
                )
            )
    return scorelines


@router.post(
    "/simulate/match",
    response_model=MatchSimulationResponse,
    summary="Simulate football 1/X/2 probabilities, fair odds, and scorelines",
)
@router.post(
    "/api/v1/simulate/match",
    response_model=MatchSimulationResponse,
    summary="Simulate football match via Bivariate Poisson Monte Carlo (v1 canonical route)",
)
def simulate_match_endpoint(
    payload: MatchSimulationRequest,
    registry: RegistryDep,
) -> MatchSimulationResponse:
    """Run a thread-safe per-request Bivariate Poisson Monte Carlo match simulation."""
    if not registry.simulator_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="MatchSimulator engine is currently unavailable.",
        )

    t0 = time.perf_counter()
    # Instantiate per request so concurrent calls never mutate a shared RNG state.
    simulator = MatchSimulator(n_simulations=payload.n_simulations, seed=payload.seed)

    if payload.mu_home is not None and payload.mu_away is not None:
        result = simulator.simulate_bivariate_poisson(
            mu_home=float(payload.mu_home),
            mu_away=float(payload.mu_away),
            lambda_shared=float(payload.lambda_shared),
        )
    else:
        assert payload.home_elo is not None and payload.away_elo is not None
        result = simulator.simulate_from_elo(
            home_elo=float(payload.home_elo),
            away_elo=float(payload.away_elo),
            lambda_shared=float(payload.lambda_shared),
            is_neutral=bool(payload.is_neutral),
            home_advantage=0.0 if payload.is_neutral else DEFAULT_HOME_ELO_ADVANTAGE,
        )

    latency_ms = (time.perf_counter() - t0) * 1000.0
    p_home = max(float(result.prob_home), 1e-4)
    p_draw = max(float(result.prob_draw), 1e-4)
    p_away = max(float(result.prob_away), 1e-4)

    return MatchSimulationResponse(
        home_team=payload.home_team,
        away_team=payload.away_team,
        league=payload.league,
        prob_home=round(float(result.prob_home), 6),
        prob_draw=round(float(result.prob_draw), 6),
        prob_away=round(float(result.prob_away), 6),
        fair_odds_home=round(1.0 / p_home, 3),
        fair_odds_draw=round(1.0 / p_draw, 3),
        fair_odds_away=round(1.0 / p_away, 3),
        expected_home_goals=round(float(result.expected_home_goals), 4),
        expected_away_goals=round(float(result.expected_away_goals), 4),
        prob_over_25=round(float(result.prob_over_25), 6),
        prob_btts=round(float(result.prob_btts), 6),
        top_scorelines=_extract_top_scorelines(result.score_matrix, top_k=5),
        metadata=InferenceMetadata(
            model_name="match_simulator",
            model_version="1.0.0",
            latency_ms=round(latency_ms, 3),
        ),
    )
