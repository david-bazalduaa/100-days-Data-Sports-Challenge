"""Unit tests for the production non-penalty xG inference module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.xg_inference import load_xg_artifact, predict_xg


def _make_base_shot(**overrides: object) -> dict[str, object]:
    """Create a valid baseline shot dictionary matching the 24-feature xG contract."""
    shot: dict[str, object] = {
        "distance_to_goal": 12.0,
        "shot_angle_deg": 32.0,
        "visible_angle_to_goal_deg": 28.0,
        "shot_eccentricity": 0.25,
        "defenders_in_cone_outfield": 1,
        "distance_to_nearest_defender": 2.5,
        "distance_to_goalkeeper": 10.5,
        "gk_depth_from_line": 1.8,
        "assist_pass_length": 14.0,
        "is_header": 0,
        "is_first_time": 0,
        "is_one_on_one": 0,
        "is_open_goal": 0,
        "under_pressure": 0,
        "follows_dribble": 0,
        "is_volley": 0,
        "is_assisted": 1,
        "assist_is_cross": 0,
        "assist_is_through_ball": 0,
        "assist_is_cutback": 0,
        "is_counter": 0,
        "is_set_piece": 0,
        "body_part": "right_foot",
        "play_situation": "open_play",
    }
    shot.update(overrides)
    return shot


def test_predict_xg_valid_range_and_no_nans() -> None:
    """Predictions must lie strictly in [0, 1] with finite float values."""
    shots = pd.DataFrame(
        [
            _make_base_shot(
                distance_to_goal=6.0, shot_angle_deg=55.0, visible_angle_to_goal_deg=50.0
            ),
            _make_base_shot(
                distance_to_goal=24.0, shot_angle_deg=12.0, visible_angle_to_goal_deg=9.0
            ),
        ]
    )
    preds = predict_xg(shots)
    assert isinstance(preds, np.ndarray)
    assert preds.shape == (2,)
    assert np.isfinite(preds).all()
    assert np.all((preds >= 0.0) & (preds <= 1.0))


def test_predict_xg_deterministic_and_column_order_invariant() -> None:
    """Repeated calls and shuffled column orders must yield identical xG outputs."""
    df = pd.DataFrame([_make_base_shot(), _make_base_shot(distance_to_goal=18.0, is_header=1)])
    shuffled_cols = list(reversed(df.columns.tolist()))
    preds_a = predict_xg(df)
    preds_b = predict_xg(df[shuffled_cols])
    np.testing.assert_allclose(preds_a, preds_b, rtol=0.0, atol=1e-12)


def test_predict_xg_single_dict_matches_dataframe() -> None:
    """Single-shot dictionary input must match single-row DataFrame output."""
    shot = _make_base_shot()
    pred_dict = predict_xg(shot)
    pred_df = predict_xg(pd.DataFrame([shot]))
    assert pred_dict.shape == (1,)
    np.testing.assert_allclose(pred_dict, pred_df, rtol=0.0, atol=1e-12)


def test_predict_xg_physical_monotonicity() -> None:
    """A close central shot must receive strictly higher xG than a 30m wide crowded shot."""
    close_central = _make_base_shot(
        distance_to_goal=5.0,
        shot_angle_deg=68.0,
        visible_angle_to_goal_deg=60.0,
        shot_eccentricity=0.05,
        defenders_in_cone_outfield=0,
        distance_to_goalkeeper=3.5,
        is_one_on_one=1,
    )
    far_wide = _make_base_shot(
        distance_to_goal=30.0,
        shot_angle_deg=8.0,
        visible_angle_to_goal_deg=5.0,
        shot_eccentricity=0.85,
        defenders_in_cone_outfield=3,
        distance_to_goalkeeper=28.0,
        under_pressure=1,
    )
    preds = predict_xg([close_central, far_wide])
    assert preds[0] > preds[1], (
        f"Expected close shot xG ({preds[0]:.4f}) > far shot ({preds[1]:.4f})"
    )


def test_predict_xg_allows_optional_assist_nan() -> None:
    """Unassisted shots with NaN assist_pass_length must be handled cleanly."""
    unassisted = _make_base_shot(is_assisted=0, assist_pass_length=np.nan)
    preds = predict_xg(unassisted)
    assert np.isfinite(preds).all()
    assert 0.0 <= preds[0] <= 1.0


def test_predict_xg_rejects_missing_column() -> None:
    """Missing any required model feature must raise ValueError."""
    df = pd.DataFrame([_make_base_shot()]).drop(columns=["visible_angle_to_goal_deg"])
    with pytest.raises(ValueError, match="Missing required xG feature columns"):
        predict_xg(df)


def test_predict_xg_rejects_null_critical_geometry() -> None:
    """Null values in core geometric features must raise ValueError instead of silent imputation."""
    bad_shot = _make_base_shot(distance_to_goal=np.nan)
    with pytest.raises(ValueError, match="null or non-finite"):
        predict_xg(bad_shot)


def test_predict_xg_rejects_empty_dataframe() -> None:
    """An empty DataFrame must raise ValueError."""
    artifact = load_xg_artifact()
    empty_df = pd.DataFrame(columns=artifact["feature_names"])
    with pytest.raises(ValueError, match="empty"):
        predict_xg(empty_df)
