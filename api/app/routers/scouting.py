"""FootballScout v2 tactical player similarity router (POST /scout/similar)."""

from __future__ import annotations

import time

import pandas as pd
from fastapi import APIRouter, HTTPException, status

from api.app.dependencies import RegistryDep
from api.app.schemas import (
    InferenceMetadata,
    ScoutingSimilarRequest,
    ScoutingSimilarResponse,
    SimilarPlayerMatch,
)
from src.models.player_similarity import ALL_SCOUTING_FEATURES

router = APIRouter(tags=["Football"])


@router.post(
    "/scout/similar",
    response_model=ScoutingSimilarResponse,
    summary="Find stylistically similar football replacement candidates",
)
@router.post(
    "/api/v1/scouting/similar",
    response_model=ScoutingSimilarResponse,
    summary="Search FootballScout v2 similarity engine (v1 canonical route)",
)
def scout_similar_endpoint(
    payload: ScoutingSimilarRequest,
    registry: RegistryDep,
) -> ScoutingSimilarResponse:
    """Query preloaded in-memory PlayerSimilarityEngine v2 backed by enriched Parquet."""
    engine = registry.scouting_engines.get(payload.scaler_type)
    if engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="FootballScout similarity engine is currently unavailable.",
        )

    t0 = time.perf_counter()
    try:
        results_df = engine.find_similar(
            player_name=payload.player_name,
            top_n=payload.top_n,
            same_position=payload.same_position,
            min_minutes=payload.min_minutes,
            max_age=payload.max_age,
            distance_metric=payload.distance_metric,
            metric_profile=payload.metric_profile,
            metric_weights=payload.metric_weights,
            include_value_metrics=payload.include_value_metrics,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    target_player = str(results_df.attrs.get("target_player", payload.player_name))
    target_team = str(results_df.attrs.get("target_team", "Unknown"))

    matches: list[SimilarPlayerMatch] = []
    for rank_idx, (_, row) in enumerate(results_df.iterrows(), start=1):
        style_metrics = {
            col: round(float(row[col]), 3)
            for col in ALL_SCOUTING_FEATURES
            if col in results_df.columns and pd.notna(row[col])
        }
        raw_traits = row.get("top_matching_traits")
        top_traits = [str(t) for t in raw_traits] if isinstance(raw_traits, list) else []

        raw_age = row.get("age")
        age_val = int(raw_age) if raw_age is not None and pd.notna(raw_age) else None

        vaep_val = (
            round(float(row["vaep_p90"]), 4)
            if "vaep_p90" in results_df.columns and pd.notna(row["vaep_p90"])
            else None
        )
        buildup_val = (
            round(float(row["xg_buildup_p90"]), 4)
            if "xg_buildup_p90" in results_df.columns and pd.notna(row["xg_buildup_p90"])
            else None
        )

        matches.append(
            SimilarPlayerMatch(
                rank=rank_idx,
                player_name=str(row["player_name"]),
                team_name=str(row["team_name"]),
                primary_position=str(row["primary_position"]),
                position_group=str(row["position_group"]),
                age=age_val,
                total_minutes_played=round(float(row["total_minutes_played"]), 1),
                similarity_score=round(float(row["similarity_score"]), 2),
                vaep_p90=vaep_val,
                xg_buildup_p90=buildup_val,
                top_matching_traits=top_traits,
                metrics=style_metrics,
            )
        )

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return ScoutingSimilarResponse(
        target_player=target_player,
        target_team=target_team,
        metric_profile=payload.metric_profile,
        distance_metric=payload.distance_metric,
        matches=matches,
        metadata=InferenceMetadata(
            model_name="football_scout",
            model_version="2.0.0",
            latency_ms=round(latency_ms, 3),
        ),
    )
