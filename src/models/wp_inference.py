"""Production inference module for the calibrated multi-task NFL Win Probability model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit

DEFAULT_MODEL_PATH: Path = (
    Path(__file__).resolve().parents[2] / "models" / "nfl" / "wp_model.joblib"
)
REQUIRED_ARTIFACT_KEYS: tuple[str, ...] = (
    "drive_models",
    "drive_calibrators",
    "wp_models",
    "wp_calibrator",
    "feature_names",
    "drive_feature_names",
    "wp_internal_feature_names",
    "drive_class_names",
    "feature_ranges",
)
DRIVE_PROB_COLS: tuple[str, ...] = (
    "prob_drive_td",
    "prob_drive_fg",
    "prob_drive_punt",
    "prob_drive_fail",
    "prob_drive_eoh",
)


@lru_cache(maxsize=4)
def _load_cached_artifact(resolved_path: str) -> dict[str, Any]:
    """Load and cache a serialized NFL WP artifact bundle from disk."""
    path = Path(resolved_path)
    if not path.exists():
        raise FileNotFoundError(f"NFL WP model artifact not found at: {path}")
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or not all(
        key in artifact for key in REQUIRED_ARTIFACT_KEYS
    ):
        raise ValueError(f"Invalid NFL WP artifact structure at: {path}")
    return artifact


def load_wp_artifact(model_path: str | Path | None = None) -> dict[str, Any]:
    """Return the cached NFL WP model bundle for the specified or default artifact path."""
    target = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    return _load_cached_artifact(str(target.resolve()))


def _coerce_plays_to_dataframe(
    plays: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    """Normalize supported play inputs (DataFrame, single dict, or dict sequence) into a DataFrame."""
    if isinstance(plays, pd.DataFrame):
        return plays.copy()
    if isinstance(plays, Mapping):
        return pd.DataFrame([dict(plays)])
    if isinstance(plays, Sequence) and not isinstance(plays, (str, bytes)):
        return pd.DataFrame([dict(row) for row in plays])
    raise TypeError(
        "plays must be a pandas DataFrame, a single feature mapping, or a sequence of mappings."
    )


def prepare_wp_features(
    plays: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    artifact: dict[str, Any],
) -> pd.DataFrame:
    """Validate required schema, finite numeric constraints, and NFL physical domain ranges."""
    df = _coerce_plays_to_dataframe(plays)
    if df.empty:
        raise ValueError("Input plays container is empty; at least one play is required.")

    feature_names: list[str] = list(artifact["feature_names"])
    missing_cols = [col for col in feature_names if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required WP feature columns: {missing_cols}")

    prepared = df[feature_names].copy()
    required_non_null = set(artifact.get("required_non_null_features", feature_names))
    optional_nullable = set(artifact.get("optional_nullable_features", ()))
    feature_ranges: dict[str, tuple[float, float]] = artifact.get("feature_ranges", {})

    for col in feature_names:
        raw_series = prepared[col]
        numeric_series = pd.to_numeric(raw_series, errors="coerce")
        arr = numeric_series.to_numpy(dtype=np.float64)

        if col in optional_nullable:
            # Allow missing outdoor weather readings (NaN), but reject explicit +/-inf or text.
            non_null_raw = raw_series.notna().to_numpy()
            if np.isnan(arr[non_null_raw]).any() or np.isinf(arr).any():
                raise ValueError(
                    f"Optional feature '{col}' contains non-numeric or infinite values."
                )
        elif col in required_non_null and not np.isfinite(arr).all():
            raise ValueError(
                f"Required WP feature '{col}' contains null or non-finite values."
            )

        if col in feature_ranges:
            lo, hi = feature_ranges[col]
            valid_vals = arr[~np.isnan(arr)]
            if valid_vals.size > 0 and ((valid_vals < lo).any() or (valid_vals > hi).any()):
                raise ValueError(
                    f"Feature '{col}' contains values outside valid NFL bounds [{lo}, {hi}]."
                )

        prepared[col] = numeric_series.astype(np.float32)

    return prepared


def _predict_raw_drive_probs(
    prepared: pd.DataFrame,
    artifact: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute uncalibrated 50/50 Drive Outcome probabilities strictly on live-drive plays."""
    n_rows = len(prepared)
    n_classes = len(artifact["drive_class_names"])
    raw_drive_probs = np.full((n_rows, n_classes), np.nan, dtype=np.float64)
    live_mask = (prepared["is_pat_or_2pt"].to_numpy() == 0)

    if live_mask.any():
        x_drive = prepared.loc[live_mask, list(artifact["drive_feature_names"])]
        probs_accum = np.zeros((int(live_mask.sum()), n_classes), dtype=np.float64)
        drive_models = artifact["drive_models"]
        for model in drive_models:
            probs_m = np.clip(model.predict_proba(x_drive).astype(np.float64), 1e-6, 1.0)
            probs_m /= probs_m.sum(axis=1, keepdims=True)
            probs_accum += probs_m / len(drive_models)
        probs_accum /= probs_accum.sum(axis=1, keepdims=True)
        raw_drive_probs[live_mask] = probs_accum

    return raw_drive_probs, live_mask


def predict_drive_outcomes(
    plays: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    model_path: str | Path | None = None,
) -> pd.DataFrame:
    """Predict calibrated 5-class Drive Outcome probabilities (NaN on PAT/2-pt plays)."""
    artifact = load_wp_artifact(model_path=model_path)
    prepared = prepare_wp_features(plays, artifact)
    raw_drive_probs, live_mask = _predict_raw_drive_probs(prepared, artifact)
    class_names: list[str] = list(artifact["drive_class_names"])
    cal_probs = np.full_like(raw_drive_probs, np.nan, dtype=np.float64)

    if live_mask.any():
        cal_cols = []
        for idx, calibrator in enumerate(artifact["drive_calibrators"]):
            logits_k = logit(np.clip(raw_drive_probs[live_mask, idx], 1e-6, 1.0 - 1e-6))[:, None]
            cal_cols.append(calibrator.predict_proba(logits_k)[:, 1])
        cal_mat = np.clip(np.column_stack(cal_cols), 1e-7, 1.0)
        cal_mat /= cal_mat.sum(axis=1, keepdims=True)
        cal_probs[live_mask] = cal_mat

    return pd.DataFrame(cal_probs, columns=class_names, index=prepared.index)


def predict_wp(
    plays: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    model_path: str | Path | None = None,
) -> np.ndarray:
    """Predict calibrated NFL Win Probability (posteam_win) in [0.0, 1.0]."""
    artifact = load_wp_artifact(model_path=model_path)
    prepared = prepare_wp_features(plays, artifact)
    raw_drive_probs, _ = _predict_raw_drive_probs(prepared, artifact)

    wp_internal = prepared.copy()
    for idx, col in enumerate(DRIVE_PROB_COLS):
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
    probs = artifact["wp_calibrator"].predict_proba(raw_wp_logits)[:, 1]
    probs = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    if not np.isfinite(probs).all():
        raise ValueError("Model inference produced non-finite Win Probability values.")
    return probs
