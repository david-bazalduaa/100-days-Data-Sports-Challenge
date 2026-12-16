"""Unified Sports Analytics Inference API (FastAPI).

Serves calibrated Football xG and NFL Two-Stage Win Probability models preloaded
and warmed once during FastAPI's ``lifespan`` startup hook with strict Pydantic v2
boundary validation, uniform error envelopes, and server-side latency telemetry.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Annotated, Any

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from scipy.special import logit

from api.app.schemas import (
    API_VERSION,
    APIErrorDetail,
    APIErrorResponse,
    DriveOutcomeProbabilities,
    HealthResponse,
    InferenceMetadata,
    ModelsRegistryResponse,
    ModelStatusItem,
    NFLPlayState,
    ShotFeatures,
    WPPlayPrediction,
    WPPredictionRequest,
    WPPredictionResponse,
    XGPredictionRequest,
    XGPredictionResponse,
    XGShotPrediction,
)
from src.models import wp_inference, xg_inference


@dataclass
class ModelRegistry:
    """In-memory registry holding preloaded model artifacts and runtime metadata."""

    xg_artifact: dict[str, Any] | None = None
    wp_artifact: dict[str, Any] | None = None
    load_errors: dict[str, str] = field(default_factory=dict)

    def load_all(self, warmup: bool = True) -> ModelRegistry:
        """Preload serialized Football xG and NFL WP bundles into memory."""
        self.load_errors.clear()

        try:
            self.xg_artifact = xg_inference.load_xg_artifact()
        except Exception as exc:  # pragma: no cover - defensive startup guard
            self.xg_artifact = None
            self.load_errors["football_xg"] = str(exc)

        try:
            self.wp_artifact = wp_inference.load_wp_artifact()
        except Exception as exc:  # pragma: no cover - defensive startup guard
            self.wp_artifact = None
            self.load_errors["nfl_wp"] = str(exc)

        if warmup:
            self._warmup_models()

        return self

    def _warmup_models(self) -> None:
        """Run one silent dummy pass per model so first real request hits warm latency."""
        if self.xg_artifact is not None:
            dummy_shot = ShotFeatures(
                distance_to_goal=12.0,
                shot_angle_deg=32.0,
                visible_angle_to_goal_deg=26.0,
            )
            feats = xg_inference.prepare_xg_features([dummy_shot.model_dump()], self.xg_artifact)
            _ = self.xg_artifact["model"].predict_proba(feats)

        if self.wp_artifact is not None:
            dummy_play = NFLPlayState(
                score_differential=0.0,
                game_seconds_remaining=1800.0,
                half_seconds_remaining=1800.0,
                yardline_100=75.0,
                down=1,
                ydstogo=10.0,
            )
            _score_nfl_wp(
                [dummy_play.to_model_feature_dict()], self.wp_artifact, include_drives=True
            )

    def clear(self) -> None:
        """Release references to loaded artifacts on shutdown."""
        self.xg_artifact = None
        self.wp_artifact = None
        self.load_errors.clear()

    @staticmethod
    def _extract_version(artifact: dict[str, Any] | None, fallback: str = "1.0.0") -> str:
        """Resolve semantic version string from artifact metadata."""
        if not isinstance(artifact, dict):
            return fallback
        meta = artifact.get("metadata")
        if isinstance(meta, dict):
            for key in ("model_version", "version", "artifact_version"):
                if meta.get(key):
                    return str(meta[key])
        for key in ("model_version", "version"):
            if artifact.get(key):
                return str(artifact[key])
        return fallback

    def models_loaded_count(self) -> int:
        """Return total number of model suites currently ready in memory."""
        return int(self.xg_artifact is not None) + int(self.wp_artifact is not None)

    def is_healthy(self) -> bool:
        """Return True when all required inference bundles are loaded."""
        return self.xg_artifact is not None and self.wp_artifact is not None

    def status_items(self) -> list[ModelStatusItem]:
        """Build structured status entries for GET /api/v1/models."""
        xg_kb = (
            round(xg_inference.DEFAULT_MODEL_PATH.stat().st_size / 1024.0, 1)
            if xg_inference.DEFAULT_MODEL_PATH.exists()
            else None
        )
        wp_kb = (
            round(wp_inference.DEFAULT_MODEL_PATH.stat().st_size / 1024.0, 1)
            if wp_inference.DEFAULT_MODEL_PATH.exists()
            else None
        )
        return [
            ModelStatusItem(
                suite="football_xg",
                status="ready" if self.xg_artifact is not None else "unavailable",
                version=self._extract_version(self.xg_artifact, fallback="1.0.0"),
                artifact_kb=xg_kb,
            ),
            ModelStatusItem(
                suite="nfl_wp",
                status="ready" if self.wp_artifact is not None else "unavailable",
                version=self._extract_version(self.wp_artifact, fallback="1.1.0"),
                artifact_kb=wp_kb,
            ),
        ]


def _score_nfl_wp(
    feature_rows: list[dict[str, float | None]],
    artifact: dict[str, Any],
    include_drives: bool,
) -> tuple[np.ndarray, list[DriveOutcomeProbabilities | None]]:
    """Run two-stage NFL WP and optional calibrated Drive Outcomes using a preloaded artifact."""
    prepared = wp_inference.prepare_wp_features(feature_rows, artifact)
    raw_drive_probs, live_mask = wp_inference._predict_raw_drive_probs(prepared, artifact)

    wp_internal = prepared.copy()
    for idx, col in enumerate(wp_inference.DRIVE_PROB_COLS):
        wp_internal[col] = raw_drive_probs[:, idx].astype(np.float32)
    wp_internal["expected_drive_pts"] = (
        6.95 * wp_internal["prob_drive_td"]
        + 3.00 * wp_internal["prob_drive_fg"]
        - 2.00 * wp_internal["prob_drive_fail"]
    ).astype(np.float32)

    x_wp = wp_internal[list(artifact["wp_internal_feature_names"])]
    wp_models = artifact["wp_models"]
    raw_wp = np.zeros(len(x_wp), dtype=np.float64)
    for model in wp_models:
        raw_wp += model.predict_proba(x_wp)[:, 1].astype(np.float64) / len(wp_models)

    raw_wp_logits = logit(np.clip(raw_wp, 1e-6, 1.0 - 1e-6))[:, None]
    wp_probs = np.clip(
        np.asarray(artifact["wp_calibrator"].predict_proba(raw_wp_logits)[:, 1], dtype=np.float64),
        0.0,
        1.0,
    )

    drive_outputs: list[DriveOutcomeProbabilities | None] = [None] * len(prepared)
    if include_drives and live_mask.any():
        cal_cols = []
        for idx, calibrator in enumerate(artifact["drive_calibrators"]):
            logits_k = logit(np.clip(raw_drive_probs[live_mask, idx], 1e-6, 1.0 - 1e-6))[:, None]
            cal_cols.append(calibrator.predict_proba(logits_k)[:, 1])
        cal_mat = np.clip(np.column_stack(cal_cols), 1e-7, 1.0)
        cal_mat /= cal_mat.sum(axis=1, keepdims=True)

        live_indices = np.flatnonzero(live_mask)
        for mat_idx, row_idx in enumerate(live_indices):
            probs_row = cal_mat[mat_idx]
            drive_outputs[int(row_idx)] = DriveOutcomeProbabilities(
                touchdown=round(float(probs_row[0]), 6),
                field_goal=round(float(probs_row[1]), 6),
                punt=round(float(probs_row[2]), 6),
                turnover_or_fail=round(float(probs_row[3]), 6),
                end_of_half=round(float(probs_row[4]), 6),
            )

    return wp_probs, drive_outputs


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Preload and warm serialized joblib bundles once at startup, then release on shutdown."""
    registry = ModelRegistry().load_all(warmup=True)
    application.state.registry = registry
    try:
        yield
    finally:
        registry.clear()


def get_registry(request: Request) -> ModelRegistry:
    """FastAPI dependency returning the preloaded ModelRegistry from app state."""
    registry: ModelRegistry | None = getattr(request.app.state, "registry", None)
    if registry is None:
        registry = ModelRegistry().load_all(warmup=True)
        request.app.state.registry = registry
    return registry


RegistryDep = Annotated[ModelRegistry, Depends(get_registry)]


def create_app() -> FastAPI:
    """Instantiate and configure the FastAPI application with handlers and routes."""
    application = FastAPI(
        title="Unified Sports Analytics Inference API",
        description=(
            "Production inference service for calibrated Football Expected Goals (xG) "
            "and NFL Two-Stage Win Probability."
        ),
        version=API_VERSION,
        lifespan=lifespan,
    )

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
                model_version=registry._extract_version(registry.xg_artifact, fallback="1.0.0"),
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
        wp_probs, drive_outputs = _score_nfl_wp(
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
                model_version=registry._extract_version(registry.wp_artifact, fallback="1.1.0"),
                latency_ms=round(latency_ms, 3),
            ),
        )

    return application


app = create_app()
