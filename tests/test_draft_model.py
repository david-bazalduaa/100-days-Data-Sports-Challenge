"""Unit tests for the production DraftEdge inference, SHAP explanation, and risk-tier suite."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.models.draft_model import (
    RISK_TIER_NAMES,
    RISK_TIER_PROB_COLS,
    explain_prospect,
    get_draft_model_metadata,
    load_draft_artifact,
    predict_draft_profile,
    predict_draft_value,
)


def _make_base_prospect(**overrides: object) -> dict[str, object]:
    """Create a valid DraftEdge prospect dictionary matching all required features."""
    prospect: dict[str, object] = {
        "pick": 15,
        "round": 1,
        "age_at_draft": 21.5,
        "is_young_prospect": 1,
        "ht_inches_z": 0.45,
        "wt_z": 0.65,
        "forty_z": 0.70,
        "vertical_z": 0.55,
        "broad_jump_z": 0.50,
        "bench_z": 0.40,
        "cone_z": 0.60,
        "shuttle_z": 0.55,
        "speed_score_z": 0.85,
        "explosiveness_z": 0.65,
        "agility_z": 0.60,
        "athletic_composite_z": 0.75,
        "has_combine_data": 1,
        "combine_drills_completed": 6,
        "is_power5": 1,
        "conference_strength": 3.0,
        "school_prior_picks_rate": 4.2,
        "pos_group": "EDGE",
        "conference_group": "SEC",
        "school_tier": "Elite Pipeline",
        "draft_day": "Day 1 (R1)",
        "team": "KAN",
    }
    prospect.update(overrides)
    pick_val = float(prospect["pick"])
    prospect["log_pick"] = float(np.log(max(pick_val, 1.0)))
    prospect["draft_value_curve"] = float(max(pick_val, 1.0) ** (-0.40))
    return prospect


def test_predict_draft_value_valid_ranges_and_tier_conservation() -> None:
    """Predictions must be finite, non-negative, simplex-normalized, and starter-consistent."""
    prospects = pd.DataFrame(
        [
            _make_base_prospect(pick=5, round=1, draft_day="Day 1 (R1)"),
            _make_base_prospect(pick=235, round=7, draft_day="Day 3 (R4-R7)"),
        ]
    )
    preds = predict_draft_value(prospects)
    assert len(preds) == 2
    assert np.isfinite(preds["pred_wav_per_yr"]).all()
    assert (preds["pred_wav_per_yr"] >= 0.0).all()
    assert (preds["pred_p10"] <= preds["pred_wav_per_yr"]).all()
    assert (preds["pred_wav_per_yr"] <= preds["pred_p90"]).all()
    assert ((preds["prob_quality_starter"] >= 0.0) & (preds["prob_quality_starter"] <= 1.0)).all()

    tier_sum = preds[list(RISK_TIER_PROB_COLS)].sum(axis=1).to_numpy()
    np.testing.assert_allclose(tier_sum, np.ones(2), rtol=0.0, atol=1e-9)

    starter_sum = (preds["prob_solid_starter"] + preds["prob_star"]).to_numpy()
    np.testing.assert_allclose(
        starter_sum, preds["prob_quality_starter"].to_numpy(), rtol=0.0, atol=1e-9
    )
    assert set(preds["most_likely_tier"]).issubset(set(RISK_TIER_NAMES))


def test_predict_draft_value_deterministic_and_column_order_invariant() -> None:
    """Shuffled input column orders and dict vs. DataFrame calls must match identically."""
    df = pd.DataFrame(
        [
            _make_base_prospect(pick=12, round=1),
            _make_base_prospect(pick=145, round=5, draft_day="Day 3 (R4-R7)"),
        ]
    )
    reversed_cols = list(reversed(df.columns.tolist()))
    preds_a = predict_draft_value(df)
    preds_b = predict_draft_value(df[reversed_cols])
    for col in preds_a.columns:
        if col == "most_likely_tier":
            assert list(preds_a[col]) == list(preds_b[col])
        else:
            np.testing.assert_allclose(
                preds_a[col].to_numpy(), preds_b[col].to_numpy(), rtol=0.0, atol=1e-12
            )

    single = _make_base_prospect()
    pred_dict = predict_draft_value(single)
    pred_df = predict_draft_value(pd.DataFrame([single]))
    np.testing.assert_allclose(
        pred_dict["pred_wav_per_yr"].to_numpy(),
        pred_df["pred_wav_per_yr"].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )


def test_draft_capital_and_relocation_team_normalization() -> None:
    """Round 1 pick must dominate Round 7 pick, and relocated team codes must match canonical team codes."""
    r1 = _make_base_prospect(pick=3, round=1, draft_day="Day 1 (R1)")
    r7 = _make_base_prospect(pick=245, round=7, draft_day="Day 3 (R4-R7)")
    preds = predict_draft_value([r1, r7])
    assert preds.loc[0, "pred_wav_per_yr"] > preds.loc[1, "pred_wav_per_yr"]
    assert preds.loc[0, "prob_star"] > preds.loc[1, "prob_star"]
    assert preds.loc[1, "prob_bust"] > preds.loc[0, "prob_bust"]

    oak_df = _make_base_prospect(team="OAK")
    lvr_df = _make_base_prospect(team="LVR")
    reloc = predict_draft_value([oak_df, lvr_df])
    np.testing.assert_allclose(
        reloc.loc[0, "pred_wav_per_yr"], reloc.loc[1, "pred_wav_per_yr"], rtol=0.0, atol=1e-12
    )


def test_explain_prospect_and_profile_json_contract() -> None:
    """explain_prospect and predict_draft_profile must reconstruct delta and serialize cleanly to JSON."""
    prospect = _make_base_prospect(
        pick=63, round=2, draft_day="Day 2 (R2-R3)", pos_group="OL", team="KAN"
    )
    exp = explain_prospect(prospect, top_k=5)
    assert exp["residual_reconstruction_error"] < 1e-4
    assert len(exp["top_positive_drivers"]) <= 5
    assert len(exp["top_negative_drivers"]) <= 5

    profile = predict_draft_profile(prospect, top_k=4)
    serialized = json.dumps(profile)
    reloaded = json.loads(serialized)
    assert set(reloaded.keys()) == {"projection", "risk_assessment", "explanation", "metadata"}
    assert abs(sum(reloaded["risk_assessment"]["tier_probabilities"].values()) - 1.0) < 1e-9

    meta = get_draft_model_metadata()
    assert meta["has_tier_models"] is True
    assert meta["has_feature_ranges"] is True


def test_defensive_schema_and_domain_rejections() -> None:
    """Malformed inputs, missing columns, NaNs, and out-of-bounds units must raise ValueError."""
    artifact = load_draft_artifact()
    empty_df = pd.DataFrame(columns=artifact["feature_names"])
    with pytest.raises(ValueError, match="empty"):
        predict_draft_value(empty_df)

    missing_col_df = pd.DataFrame([_make_base_prospect()]).drop(columns=["age_at_draft"])
    with pytest.raises(ValueError, match="Missing required draft model feature columns"):
        predict_draft_value(missing_col_df)

    with pytest.raises(ValueError, match="outside valid NFL bounds"):
        predict_draft_value(_make_base_prospect(wt_z=295.0))
    with pytest.raises(ValueError, match="outside valid NFL bounds"):
        predict_draft_value(_make_base_prospect(age_at_draft=2024))
    with pytest.raises(ValueError, match="within"):
        predict_draft_value(_make_base_prospect(pick=0))
    with pytest.raises(ValueError, match="NaN or non-finite"):
        predict_draft_value(_make_base_prospect(speed_score_z=np.nan))

    two_rows = pd.DataFrame([_make_base_prospect(), _make_base_prospect(pick=40, round=2)])
    with pytest.raises(ValueError, match="exactly 1 prospect row"):
        explain_prospect(two_rows)
    with pytest.raises(ValueError, match="exactly 1 prospect row"):
        predict_draft_profile(two_rows)
