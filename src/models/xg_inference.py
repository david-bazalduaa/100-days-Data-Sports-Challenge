"""Production inference module for the calibrated non-penalty xG model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

DEFAULT_MODEL_PATH: Path = (
    Path(__file__).resolve().parents[2] / "models" / "football" / "xg_model.joblib"
)
REQUIRED_NON_NULL_FEATURES: tuple[str, ...] = (
    "distance_to_goal",
    "shot_angle_deg",
    "visible_angle_to_goal_deg",
)


@lru_cache(maxsize=4)
def _load_cached_artifact(resolved_path: str) -> dict[str, Any]:
    """Load and cache a serialized xG artifact bundle from disk."""
    path = Path(resolved_path)
    if not path.exists():
        raise FileNotFoundError(f"xG model artifact not found at: {path}")
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "model" not in artifact or "feature_names" not in artifact:
        raise ValueError(f"Invalid xG artifact structure at: {path}")
    return artifact


def load_xg_artifact(model_path: str | Path | None = None) -> dict[str, Any]:
    """Return the cached xG model bundle for the specified or default artifact path."""
    target = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    return _load_cached_artifact(str(target.resolve()))


def _coerce_shots_to_dataframe(
    shots: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    """Normalize supported shot inputs (DataFrame, single dict, or dict sequence) into a DataFrame."""
    if isinstance(shots, pd.DataFrame):
        return shots.copy()
    if isinstance(shots, Mapping):
        return pd.DataFrame([dict(shots)])
    if isinstance(shots, Sequence) and not isinstance(shots, (str, bytes)):
        return pd.DataFrame([dict(row) for row in shots])
    raise TypeError(
        "shots must be a pandas DataFrame, a single feature mapping, or a sequence of mappings."
    )


def prepare_xg_features(
    shots: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    artifact: dict[str, Any],
) -> pd.DataFrame:
    """Validate required schema and enforce exact training column order and category encodings."""
    df = _coerce_shots_to_dataframe(shots)
    if df.empty:
        raise ValueError("Input shots container is empty; at least one shot is required.")

    feature_names: list[str] = list(artifact["feature_names"])
    missing_cols = [col for col in feature_names if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required xG feature columns: {missing_cols}")

    prepared = df[feature_names].copy()

    for col in REQUIRED_NON_NULL_FEATURES:
        if col in prepared.columns:
            values = pd.to_numeric(prepared[col], errors="coerce")
            if not np.isfinite(values.to_numpy(dtype=float)).all():
                raise ValueError(
                    f"Required geometric feature '{col}' contains null or non-finite values."
                )
            prepared[col] = values

    cat_categories: dict[str, list[Any]] = artifact.get("cat_categories", {})
    for col, categories in cat_categories.items():
        if col in prepared.columns:
            prepared[col] = pd.Categorical(prepared[col], categories=categories)

    return prepared


def predict_xg(
    shots: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    model_path: str | Path | None = None,
) -> np.ndarray:
    """Predict calibrated non-penalty expected goals (xG) probabilities in [0.0, 1.0]."""
    artifact = load_xg_artifact(model_path=model_path)
    features = prepare_xg_features(shots, artifact)
    probs = artifact["model"].predict_proba(features)[:, 1]
    probs = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    if not np.isfinite(probs).all():
        raise ValueError("Model inference produced non-finite xG probabilities.")
    return probs
