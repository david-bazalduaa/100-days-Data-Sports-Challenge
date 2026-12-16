"""NFL DraftEdge talent valuation router (POST /predict/draft)."""

from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException, status

from api.app.dependencies import RegistryDep
from api.app.schemas import (
    DraftPredictionRequest,
    DraftPredictionResponse,
    DraftProspectPrediction,
    DraftRiskTiers,
    InferenceMetadata,
)
from src.models import draft_model

router = APIRouter(tags=["NFL"])


@router.post(
    "/predict/draft",
    response_model=DraftPredictionResponse,
    summary="Predict NFL DraftEdge career wAV/yr, surplus, P10/P90, and risk tiers",
)
@router.post(
    "/api/v1/predict/draft",
    response_model=DraftPredictionResponse,
    summary="Predict NFL DraftEdge valuation (v1 canonical route)",
)
def predict_draft_endpoint(
    payload: DraftPredictionRequest,
    registry: RegistryDep,
) -> DraftPredictionResponse:
    """Evaluate one or more NFL Draft prospects with optional opt-in SHAP drivers."""
    if registry.draft_artifact is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="NFL DraftEdge model artifact is currently unavailable.",
        )

    t0 = time.perf_counter()
    feature_rows = [prospect.to_model_feature_dict() for prospect in payload.prospects]
    preds_df = draft_model.predict_draft_value(feature_rows)

    predictions: list[DraftProspectPrediction] = []
    for idx, row in enumerate(preds_df.itertuples(index=False)):
        top_drivers: dict[str, float] | None = None
        if payload.include_shap:
            exp = draft_model.explain_prospect(feature_rows[idx], top_k=3)
            combined = list(exp.get("top_positive_drivers", [])) + list(
                exp.get("top_negative_drivers", [])
            )
            combined.sort(key=lambda item: abs(float(item["shap_value"])), reverse=True)
            top_drivers = {
                str(item["feature"]): round(float(item["shap_value"]), 4) for item in combined[:6]
            }

        predictions.append(
            DraftProspectPrediction(
                prospect_index=idx,
                pred_wav_per_yr=round(float(row.pred_wav_per_yr), 4),
                capital_baseline_wav_yr=round(float(row.capital_baseline_wav_yr), 4),
                draft_edge_delta=round(float(row.draft_edge_delta), 4),
                pred_p10=round(float(row.pred_p10), 4),
                pred_p90=round(float(row.pred_p90), 4),
                prob_quality_starter=round(float(row.prob_quality_starter), 6),
                most_likely_tier=str(row.most_likely_tier),  # type: ignore[arg-type]
                risk_tiers=DraftRiskTiers(
                    bust=round(float(row.prob_bust), 6),
                    backup=round(float(row.prob_backup), 6),
                    solid_starter=round(float(row.prob_solid_starter), 6),
                    star=round(float(row.prob_star), 6),
                ),
                top_drivers=top_drivers,
            )
        )

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return DraftPredictionResponse(
        predictions=predictions,
        metadata=InferenceMetadata(
            model_name="nfl_draft",
            model_version=registry.extract_version(registry.draft_artifact, fallback="1.1.0"),
            latency_ms=round(latency_ms, 3),
        ),
    )
