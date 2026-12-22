"""Shared FastAPI lifespan, in-memory model/feature-store registry, and dependencies.

Centralizes startup preloading of serialized `.joblib` models and Parquet feature
stores inside ``ModelRegistry`` so domain routers can inject ``RegistryDep``
without circular imports with ``api/app/main.py``.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Annotated, Any

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Request
from scipy.special import logit

from api.app.schemas import (
    DraftProspectInput,
    DriveOutcomeProbabilities,
    ModelStatusItem,
    NFLPlayState,
    ShotFeatures,
)
from src.models import (
    PlayerSimilarityEngine,
    draft_model,
    player_similarity,
    wp_inference,
    xg_inference,
)

logger = logging.getLogger(__name__)


@dataclass
class ModelRegistry:
    """In-memory registry holding preloaded model artifacts and Parquet feature stores."""

    xg_artifact: dict[str, Any] | None = None
    wp_artifact: dict[str, Any] | None = None
    draft_artifact: dict[str, Any] | None = None
    scouting_engines: dict[str, PlayerSimilarityEngine] = field(default_factory=dict)
    simulator_ready: bool = False
    load_errors: dict[str, str] = field(default_factory=dict)

    def load_all(self, warmup: bool = True) -> ModelRegistry:
        """Preload serialized joblib bundles and Parquet-backed scouting engines once at startup."""
        self.load_errors.clear()

        try:
            self.xg_artifact = xg_inference.load_xg_artifact()
        except Exception as exc:  # pragma: no cover - defensive startup guard
            self.xg_artifact = None
            self.load_errors["football_xg"] = str(exc)
            logger.exception("Failed to load football_xg artifact")

        try:
            self.wp_artifact = wp_inference.load_wp_artifact()
        except Exception as exc:  # pragma: no cover - defensive startup guard
            self.wp_artifact = None
            self.load_errors["nfl_wp"] = str(exc)
            logger.exception("Failed to load nfl_wp artifact")

        try:
            self.draft_artifact = draft_model.load_draft_artifact()
        except Exception as exc:  # pragma: no cover - defensive startup guard
            self.draft_artifact = None
            self.load_errors["nfl_draft"] = str(exc)
            logger.exception("Failed to load nfl_draft artifact")

        self.simulator_ready = True

        try:
            scouting_df = pd.read_parquet(player_similarity.DEFAULT_DATA_PATH)
            self.scouting_engines = {
                "standard": PlayerSimilarityEngine(scaler_type="standard").fit(scouting_df),
                "robust": PlayerSimilarityEngine(scaler_type="robust").fit(scouting_df),
            }
        except Exception as exc:  # pragma: no cover - defensive startup guard
            self.scouting_engines = {}
            self.load_errors["football_scout"] = str(exc)
            logger.exception("Failed to load football_scout parquet")

        if warmup:
            self._warmup_models()

        return self

    def _warmup_models(self) -> None:
        """Run one silent dummy pass per ML artifact so request #1 hits warm latency."""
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
            score_nfl_wp(
                [dummy_play.to_model_feature_dict()], self.wp_artifact, include_drives=True
            )

        if self.draft_artifact is not None:
            dummy_prospect = DraftProspectInput(pick=32, pos_group="WR", age_at_draft=22.0)
            _ = draft_model.predict_draft_value([dummy_prospect.to_model_feature_dict()])

    def clear(self) -> None:
        """Release references to loaded artifacts and feature stores on shutdown."""
        self.xg_artifact = None
        self.wp_artifact = None
        self.draft_artifact = None
        self.scouting_engines.clear()
        self.simulator_ready = False
        self.load_errors.clear()

    @staticmethod
    def extract_version(artifact: dict[str, Any] | None, fallback: str = "1.0.0") -> str:
        """Resolve semantic version string from persisted artifact metadata."""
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
        """Return total number of inference suites currently ready in memory."""
        return (
            int(self.xg_artifact is not None)
            + int(self.wp_artifact is not None)
            + int(self.draft_artifact is not None)
            + int(self.simulator_ready)
            + int(bool(self.scouting_engines))
        )

    def is_healthy(self) -> bool:
        """Return True when all five unified inference suites are ready."""
        return self.models_loaded_count() == 5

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
        draft_kb = (
            round(draft_model.DEFAULT_MODEL_PATH.stat().st_size / 1024.0, 1)
            if draft_model.DEFAULT_MODEL_PATH.exists()
            else None
        )
        scout_kb = (
            round(player_similarity.DEFAULT_DATA_PATH.stat().st_size / 1024.0, 1)
            if player_similarity.DEFAULT_DATA_PATH.exists()
            else None
        )
        return [
            ModelStatusItem(
                suite="football_xg",
                status="ready" if self.xg_artifact is not None else "unavailable",
                version=self.extract_version(self.xg_artifact, fallback="1.0.0"),
                artifact_kb=xg_kb,
            ),
            ModelStatusItem(
                suite="nfl_wp",
                status="ready" if self.wp_artifact is not None else "unavailable",
                version=self.extract_version(self.wp_artifact, fallback="1.1.0"),
                artifact_kb=wp_kb,
            ),
            ModelStatusItem(
                suite="nfl_draft",
                status="ready" if self.draft_artifact is not None else "unavailable",
                version=self.extract_version(self.draft_artifact, fallback="1.1.0"),
                artifact_kb=draft_kb,
            ),
            ModelStatusItem(
                suite="match_simulator",
                status="ready" if self.simulator_ready else "unavailable",
                version="1.0.0",
                artifact_kb=0.0,
            ),
            ModelStatusItem(
                suite="football_scout",
                status="ready" if bool(self.scouting_engines) else "unavailable",
                version="2.0.0",
                artifact_kb=scout_kb,
            ),
        ]


def score_nfl_wp(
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
    """Preload and warm all model bundles and feature stores once at startup."""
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
