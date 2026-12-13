"""Unit tests for the production calibrated NFL Win Probability inference suite."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.wp_inference import load_wp_artifact, predict_drive_outcomes, predict_wp


def _make_base_play(**overrides: object) -> dict[str, object]:
    """Create a physically consistent 29-feature pre-snap NFL play dictionary."""
    play: dict[str, object] = {
        "score_differential": 0.0,
        "game_seconds_remaining": 1800.0,
        "half_seconds_remaining": 900.0,
        "yardline_100": 50.0,
        "down": 1,
        "ydstogo": 10.0,
        "posteam_timeouts_remaining": 3,
        "defteam_timeouts_remaining": 3,
        "receive_2h_ko": 0,
        "is_home_posteam": 1,
        "is_pat_or_2pt": 0,
        "posteam_spread": 0.0,
        "total_line": 45.0,
        "div_game": 0,
        "is_defending_sb_champ": 0,
        "is_dome": 1,
        "is_precipitation": 0,
        "temp_f": 70.0,
        "wind_mph": 0.0,
    }
    play.update(overrides)

    score_diff = float(play["score_differential"])
    game_sec = float(play["game_seconds_remaining"])
    half_sec = float(play["half_seconds_remaining"])
    yd100 = float(play["yardline_100"])
    ytg = float(play["ydstogo"])
    spread = float(play["posteam_spread"])
    total = float(play["total_line"])
    pos_to = int(play["posteam_timeouts_remaining"])
    def_to = int(play["defteam_timeouts_remaining"])

    play["is_red_zone"] = int(yd100 <= 20.0)
    play["is_goal_to_go"] = int(yd100 <= ytg)
    play["time_remaining_frac"] = game_sec / 3600.0
    play["spread_time_decay"] = spread * float(play["time_remaining_frac"])
    play["score_diff_time_ratio"] = score_diff / np.sqrt(max(game_sec + 1.0, 1.0))
    play["is_two_minute_warning"] = int(half_sec <= 120.0)
    play["score_diff_over_total"] = score_diff / max(total, 1.0)
    play["in_fg_range"] = int(yd100 <= 38.0)
    play["is_one_score_game"] = int(abs(score_diff) <= 8.0)
    play["timeout_diff"] = pos_to - def_to
    return play


def test_predict_wp_valid_range_and_no_nans() -> None:
    """Predictions must lie strictly in [0, 1] with finite float64 values."""
    plays = pd.DataFrame(
        [
            _make_base_play(
                score_differential=14.0, game_seconds_remaining=120.0, half_seconds_remaining=120.0
            ),
            _make_base_play(
                score_differential=-14.0, game_seconds_remaining=120.0, half_seconds_remaining=120.0
            ),
        ]
    )
    preds = predict_wp(plays)
    assert isinstance(preds, np.ndarray)
    assert preds.shape == (2,)
    assert np.isfinite(preds).all()
    assert np.all((preds >= 0.0) & (preds <= 1.0))


def test_predict_wp_deterministic_and_column_order_invariant() -> None:
    """Repeated calls and shuffled feature column orders must yield identical WP values."""
    df = pd.DataFrame(
        [
            _make_base_play(),
            _make_base_play(score_differential=-3.0, yardline_100=28.0, down=4, ydstogo=2.0),
        ]
    )
    shuffled_cols = list(reversed(df.columns.tolist()))
    preds_a = predict_wp(df)
    preds_b = predict_wp(df[shuffled_cols])
    np.testing.assert_allclose(preds_a, preds_b, rtol=0.0, atol=1e-12)


def test_predict_wp_single_dict_matches_dataframe() -> None:
    """Single-play dictionary input must match single-row DataFrame inference."""
    play = _make_base_play(
        score_differential=7.0, game_seconds_remaining=300.0, half_seconds_remaining=300.0
    )
    pred_dict = predict_wp(play)
    pred_df = predict_wp(pd.DataFrame([play]))
    assert pred_dict.shape == (1,)
    np.testing.assert_allclose(pred_dict, pred_df, rtol=0.0, atol=1e-12)


def test_predict_wp_score_differential_monotonicity() -> None:
    """With 2:00 left, +14 lead must yield strictly higher WP than tied, which beats -14."""
    plays = [
        _make_base_play(
            score_differential=14.0, game_seconds_remaining=120.0, half_seconds_remaining=120.0
        ),
        _make_base_play(
            score_differential=0.0, game_seconds_remaining=120.0, half_seconds_remaining=120.0
        ),
        _make_base_play(
            score_differential=-14.0, game_seconds_remaining=120.0, half_seconds_remaining=120.0
        ),
    ]
    preds = predict_wp(plays)
    assert preds[0] > preds[1] > preds[2], f"Expected +14 > 0 > -14 WP, got {preds}"


def test_predict_wp_q4_clock_decay_with_lead() -> None:
    """When leading by +7 in Q4, less remaining clock must produce strictly higher WP."""
    late_lead = _make_base_play(
        score_differential=7.0, game_seconds_remaining=60.0, half_seconds_remaining=60.0
    )
    early_q4_lead = _make_base_play(
        score_differential=7.0, game_seconds_remaining=600.0, half_seconds_remaining=600.0
    )
    preds = predict_wp([late_lead, early_q4_lead])
    assert preds[0] > preds[1], (
        f"Expected 1:00 Q4 lead ({preds[0]:.4f}) > 10:00 Q4 lead ({preds[1]:.4f})"
    )


def test_predict_wp_field_position_monotonicity() -> None:
    """1st & 10 at opponent's 10-yard line must beat 1st & 10 from own 10-yard line."""
    opp_10 = _make_base_play(
        yardline_100=10.0,
        down=1,
        ydstogo=10.0,
        game_seconds_remaining=300.0,
        half_seconds_remaining=300.0,
    )
    own_10 = _make_base_play(
        yardline_100=90.0,
        down=1,
        ydstogo=10.0,
        game_seconds_remaining=300.0,
        half_seconds_remaining=300.0,
    )
    preds = predict_wp([opp_10, own_10])
    assert preds[0] > preds[1], f"Expected opp 10 WP ({preds[0]:.4f}) > own 10 WP ({preds[1]:.4f})"


def test_predict_wp_handles_optional_weather_nan_and_pat_plays() -> None:
    """Missing outdoor weather (NaN) and PAT/2-pt plays (down=0) must score cleanly."""
    outdoor_nan = _make_base_play(is_dome=0, temp_f=np.nan, wind_mph=np.nan)
    pat_play = _make_base_play(is_pat_or_2pt=1, down=0, ydstogo=0.0, yardline_100=15.0)
    preds = predict_wp([outdoor_nan, pat_play])
    assert preds.shape == (2,)
    assert np.isfinite(preds).all()
    assert np.all((preds >= 0.0) & (preds <= 1.0))

    drive_df = predict_drive_outcomes([outdoor_nan, pat_play])
    assert drive_df.shape == (2, 5)
    assert np.isclose(drive_df.iloc[0].sum(), 1.0, atol=1e-6)
    assert drive_df.iloc[1].isna().all()


def test_predict_wp_rejects_missing_column() -> None:
    """Missing any required WP feature column must raise ValueError."""
    df = pd.DataFrame([_make_base_play()]).drop(columns=["yardline_100"])
    with pytest.raises(ValueError, match="Missing required WP feature columns"):
        predict_wp(df)


def test_predict_wp_rejects_null_critical_state() -> None:
    """Null values in critical game-state features must raise ValueError."""
    bad_play = _make_base_play(score_differential=np.nan)
    with pytest.raises(ValueError, match="null or non-finite"):
        predict_wp(bad_play)


def test_predict_wp_rejects_out_of_range_values() -> None:
    """Physically impossible NFL state values must raise ValueError."""
    with pytest.raises(ValueError, match="outside valid NFL bounds"):
        predict_wp(_make_base_play(yardline_100=120.0))
    with pytest.raises(ValueError, match="outside valid NFL bounds"):
        predict_wp(_make_base_play(down=5))
    with pytest.raises(ValueError, match="outside valid NFL bounds"):
        predict_wp(_make_base_play(game_seconds_remaining=-10.0))


def test_predict_wp_rejects_empty_dataframe() -> None:
    """An empty DataFrame must raise ValueError."""
    artifact = load_wp_artifact()
    empty_df = pd.DataFrame(columns=artifact["feature_names"])
    with pytest.raises(ValueError, match="empty"):
        predict_wp(empty_df)
