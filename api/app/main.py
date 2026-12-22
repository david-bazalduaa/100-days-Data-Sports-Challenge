"""Unified Sports Analytics Inference API (FastAPI).

Mounts operational health/registry endpoints, core xG and NFL Win Probability
handlers, and modular domain routers (DraftEdge, Match Simulation, Scouting)
backed by ``api/app/dependencies.py`` lifespan preloading.
"""

from __future__ import annotations

import os
import time

import numpy as np
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.app.dependencies import RegistryDep, lifespan, score_nfl_wp
from api.app.routers import draft_router, scouting_router, simulation_router
from api.app.schemas import (
    API_VERSION,
    APIErrorDetail,
    APIErrorResponse,
    HealthResponse,
    InferenceMetadata,
    ModelsRegistryResponse,
    WPPlayPrediction,
    WPPredictionRequest,
    WPPredictionResponse,
    XGPredictionRequest,
    XGPredictionResponse,
    XGShotPrediction,
)
from src.models import xg_inference


def create_app() -> FastAPI:
    """Instantiate and configure the FastAPI application with handlers and routes."""
    application = FastAPI(
        title="Unified Sports Analytics Inference API",
        description=(
            "Production inference service for calibrated Football Expected Goals (xG), "
            "NFL Two-Stage Win Probability, NFL DraftEdge valuation, Bivariate Poisson "
            "Match Simulation (Top 5 Europe + Liga MX), and FootballScout player similarity."
        ),
        version=API_VERSION,
        lifespan=lifespan,
    )

    raw_origins = os.getenv("CORS_ORIGINS", "*").strip()
    allowed_origins = (
        ["*"]
        if raw_origins == "*"
        else [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @application.get("/", tags=["Operations"], summary="API service discovery card")
    def root_index(registry: RegistryDep) -> dict[str, object]:
        """Return service metadata and navigation links for browser and API clients."""
        return {
            "service": "Unified Sports Analytics Inference API",
            "api_version": API_VERSION,
            "status": "ok" if registry.is_healthy() else "degraded",
            "models_loaded": registry.models_loaded_count(),
            "docs_url": "/docs",
            "openapi_url": "/openapi.json",
            "health_url": "/health",
            "models_url": "/api/v1/models",
        }

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Convert Pydantic/FastAPI 422 errors into the uniform APIErrorResponse contract."""
        details = [
            APIErrorDetail(
                field=".".join(str(part) for part in err.get("loc", ())),
                reason=str(err.get("msg", "Invalid input.")),
            )
            for err in exc.errors()
        ]
        payload = APIErrorResponse(
            error_code="VALIDATION_ERROR",
            message="Request payload failed schema or sports physics validation.",
            details=details,
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=payload.model_dump(mode="json"),
        )

    @application.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        """Wrap explicit HTTPExceptions in the uniform APIErrorResponse envelope."""
        payload = APIErrorResponse(
            error_code=f"HTTP_{exc.status_code}",
            message=str(exc.detail),
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump(mode="json"))

    @application.get("/health", response_model=HealthResponse, tags=["Operations"])
    def health_check(registry: RegistryDep) -> HealthResponse:
        """Report real service liveness based on preloaded model availability."""
        return HealthResponse(
            status="ok" if registry.is_healthy() else "degraded",
            api_version=API_VERSION,
            models_loaded=registry.models_loaded_count(),
        )

    @application.get("/api/v1/models", response_model=ModelsRegistryResponse, tags=["Operations"])
    def list_models(registry: RegistryDep) -> ModelsRegistryResponse:
        """Return runtime status, version, and disk size of loaded model suites."""
        items = registry.status_items()
        return ModelsRegistryResponse(
            api_version=API_VERSION,
            total_suites=len(items),
            models=items,
        )

    @application.post(
        "/predict/xg",
        response_model=XGPredictionResponse,
        tags=["Football"],
        summary="Predict calibrated Football xG (single or batch)",
    )
    @application.post(
        "/api/v1/predict/xg",
        response_model=XGPredictionResponse,
        tags=["Football"],
        summary="Predict calibrated Football xG (v1 canonical route)",
    )
    def predict_xg_endpoint(
        payload: XGPredictionRequest,
        registry: RegistryDep,
    ) -> XGPredictionResponse:
        """Score one or more pre-shot payloads using the preloaded Football xG model."""
        if payload.model_version == "v2":
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail="Player-Adjusted xG v2 is scheduled for Day 80 and is not yet enabled.",
            )
        if registry.xg_artifact is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Football xG model artifact is currently unavailable.",
            )

        t0 = time.perf_counter()
        shot_rows = [shot.model_dump() for shot in payload.shots]
        features = xg_inference.prepare_xg_features(shot_rows, registry.xg_artifact)
        probs = np.clip(
            np.asarray(
                registry.xg_artifact["model"].predict_proba(features)[:, 1], dtype=np.float64
            ),
            0.0,
            1.0,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        predictions = [
            XGShotPrediction(
                shot_index=idx,
                xg=round(float(prob), 6),
                is_big_chance=bool(prob >= 0.30),
            )
            for idx, prob in enumerate(probs)
        ]
        return XGPredictionResponse(
            predictions=predictions,
            total_xg=round(float(np.sum(probs)), 6),
            metadata=InferenceMetadata(
                model_name="football_xg",
                model_version=registry.extract_version(registry.xg_artifact, fallback="1.0.0"),
                latency_ms=round(latency_ms, 3),
            ),
        )

    @application.post(
        "/predict/nfl-wp",
        response_model=WPPredictionResponse,
        tags=["NFL"],
        summary="Predict calibrated NFL Win Probability and Drive Outcomes",
    )
    @application.post(
        "/api/v1/predict/nfl-wp",
        response_model=WPPredictionResponse,
        tags=["NFL"],
        summary="Predict calibrated NFL Win Probability (v1 canonical route)",
    )
    @application.post(
        "/api/v1/predict/wp",
        response_model=WPPredictionResponse,
        tags=["NFL"],
        include_in_schema=False,
    )
    def predict_wp_endpoint(
        payload: WPPredictionRequest,
        registry: RegistryDep,
    ) -> WPPredictionResponse:
        """Score one or more raw NFL pre-snap states using the preloaded two-stage WP model."""
        if registry.wp_artifact is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="NFL Win Probability model artifact is currently unavailable.",
            )

        t0 = time.perf_counter()
        feature_rows = [play.to_model_feature_dict() for play in payload.plays]
        wp_probs, drive_outputs = score_nfl_wp(
            feature_rows,
            registry.wp_artifact,
            include_drives=payload.include_drive_outcomes,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        predictions = [
            WPPlayPrediction(
                play_index=idx,
                win_probability=round(float(wp_probs[idx]), 6),
                drive_outcomes=drive_outputs[idx],
            )
            for idx in range(len(wp_probs))
        ]
        return WPPredictionResponse(
            predictions=predictions,
            metadata=InferenceMetadata(
                model_name="nfl_wp",
                model_version=registry.extract_version(registry.wp_artifact, fallback="1.1.0"),
                latency_ms=round(latency_ms, 3),
            ),
        )

    application.include_router(draft_router)
    application.include_router(simulation_router)
    application.include_router(scouting_router)

    return application


app = create_app()
