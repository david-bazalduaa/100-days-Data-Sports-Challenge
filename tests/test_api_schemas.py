"""Contract verification suite for Pydantic v2 schemas in ``api/app/schemas.py``."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi import FastAPI
from pydantic import ValidationError

from api.app.schemas import (
    API_VERSION,
    DraftPredictionRequest,
    DraftPredictionResponse,
    DraftProspectInput,
    DraftProspectPrediction,
    DraftRiskTiers,
    DriveOutcomeProbabilities,
    HealthResponse,
    InferenceMetadata,
    MatchSimulationRequest,
    MatchSimulationResponse,
    ModelsRegistryResponse,
    NFLPlayState,
    ScorelineProbability,
    ScoutingSimilarRequest,
    ScoutingSimilarResponse,
    ShotFeatures,
    WPPredictionRequest,
    WPPredictionResponse,
    XGPredictionRequest,
    XGPredictionResponse,
)
from src.models import MatchSimulator, draft_model, wp_inference, xg_inference


def test_strict_base_forbids_extra_fields_and_strips_whitespace() -> None:
    """StrictBaseModel must reject unknown typos and strip accidental whitespace."""
    req = ScoutingSimilarRequest(player_name="  Luka Modric  ", top_n=5)
    assert req.player_name == "Luka Modric"

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        HealthResponse(status="ok", models_loaded=5, typo_field=123)  # type: ignore[call-arg]


def test_xg_schema_physics_and_live_model_alignment() -> None:
    """ShotFeatures must enforce shot geometry physics and score cleanly with xg_model.joblib."""
    shot = ShotFeatures(
        distance_to_goal=11.0,
        shot_angle_deg=36.0,
        visible_angle_to_goal_deg=29.0,
        is_one_on_one=1,
        body_part="right_foot",
        play_situation="open_play",
    )
    req = XGPredictionRequest(shots=[shot])
    probs = xg_inference.predict_xg([s.model_dump() for s in req.shots])
    assert probs.shape == (1,)
    assert 0.0 <= float(probs[0]) <= 1.0

    with pytest.raises(ValidationError, match="visible_angle_to_goal_deg"):
        ShotFeatures(distance_to_goal=12.0, shot_angle_deg=20.0, visible_angle_to_goal_deg=35.0)
    with pytest.raises(ValidationError, match="body_part must be 'head'"):
        ShotFeatures(
            distance_to_goal=8.0,
            shot_angle_deg=40.0,
            visible_angle_to_goal_deg=30.0,
            is_header=1,
            body_part="right_foot",
        )
    with pytest.raises(ValidationError, match="is_header must be 1"):
        ShotFeatures(
            distance_to_goal=8.0,
            shot_angle_deg=40.0,
            visible_angle_to_goal_deg=30.0,
            is_header=0,
            body_part="head",
        )


def test_nfl_wp_schema_physics_and_live_model_alignment() -> None:
    """NFLPlayState must enforce clock/down physics and expand cleanly into wp_model.joblib."""
    play = NFLPlayState(
        score_differential=-3.0,
        game_seconds_remaining=140.0,
        half_seconds_remaining=140.0,
        yardline_100=32.0,
        down=3,
        ydstogo=6.0,
        posteam_spread=-1.5,
        total_line=48.5,
        is_dome=1,
        temp_f=None,
        wind_mph=None,
    )
    probs = wp_inference.predict_wp([play.to_model_feature_dict()])
    assert probs.shape == (1,)
    assert 0.0 <= float(probs[0]) <= 1.0

    with pytest.raises(ValidationError, match="half_seconds_remaining"):
        NFLPlayState(
            score_differential=0.0,
            game_seconds_remaining=200.0,
            half_seconds_remaining=600.0,
            yardline_100=50.0,
            down=1,
            ydstogo=10.0,
        )
    with pytest.raises(ValidationError, match="down must be between 1 and 4"):
        NFLPlayState(
            score_differential=0.0,
            game_seconds_remaining=900.0,
            half_seconds_remaining=900.0,
            yardline_100=50.0,
            down=0,
            ydstogo=10.0,
            is_pat_or_2pt=0,
        )
    with pytest.raises(ValidationError, match="ydstogo cannot exceed yardline_100"):
        NFLPlayState(
            score_differential=0.0,
            game_seconds_remaining=900.0,
            half_seconds_remaining=900.0,
            yardline_100=8.0,
            down=1,
            ydstogo=10.0,
        )
    with pytest.raises(ValidationError, match="Drive outcome probabilities must sum to 1.0"):
        DriveOutcomeProbabilities(
            touchdown=0.5, field_goal=0.5, punt=0.2, turnover_or_fail=0.0, end_of_half=0.0
        )


def test_draft_edge_schema_simplex_quantiles_and_live_alignment() -> None:
    """DraftProspectInput must align with draft_model.joblib and enforce output invariants."""
    prospect = DraftProspectInput(
        pick=15,
        pos_group="WR",
        age_at_draft=21.2,
        forty_z=1.1,
        conference_group="SEC",
        school_tier="NFL Factory",
        is_power5=1,
    )
    out = draft_model.predict_draft_value([prospect.to_model_feature_dict()]).iloc[0]
    pred = DraftProspectPrediction(
        prospect_index=0,
        pred_wav_per_yr=float(out["pred_wav_per_yr"]),
        capital_baseline_wav_yr=float(out["capital_baseline_wav_yr"]),
        draft_edge_delta=float(out["draft_edge_delta"]),
        pred_p10=float(out["pred_p10"]),
        pred_p90=float(out["pred_p90"]),
        prob_quality_starter=float(out["prob_quality_starter"]),
        most_likely_tier=str(out["most_likely_tier"]),
        risk_tiers=DraftRiskTiers(
            bust=float(out["prob_bust"]),
            backup=float(out["prob_backup"]),
            solid_starter=float(out["prob_solid_starter"]),
            star=float(out["prob_star"]),
        ),
    )
    assert pred.pred_p10 <= pred.pred_p90

    with pytest.raises(ValidationError, match="Risk tier probabilities must sum to 1.0"):
        DraftRiskTiers(bust=0.4, backup=0.4, solid_starter=0.3, star=0.2)
    with pytest.raises(ValidationError, match="Quantile crossing"):
        DraftProspectPrediction(
            prospect_index=0,
            pred_wav_per_yr=4.0,
            capital_baseline_wav_yr=4.0,
            draft_edge_delta=0.0,
            pred_p10=6.0,
            pred_p90=3.0,
            prob_quality_starter=0.6,
            most_likely_tier="Solid Starter",
            risk_tiers=DraftRiskTiers(bust=0.1, backup=0.2, solid_starter=0.5, star=0.2),
        )


def test_match_simulation_schema_modes_and_liga_mx_alignment() -> None:
    """MatchSimulationRequest must enforce exclusive modes and valid 1/X/2 output simplex."""
    req = MatchSimulationRequest(
        home_team="Club America",
        away_team="Monterrey",
        league="liga_mx",
        home_elo=1680.0,
        away_elo=1635.0,
        n_simulations=5_000,
        seed=42,
    )
    sim = MatchSimulator(n_simulations=req.n_simulations, seed=req.seed)
    row = sim.simulate_elo_batch(
        np.array([float(req.home_elo) - float(req.away_elo)]),
        lambda_shared=req.lambda_shared,
    ).iloc[0]
    resp = MatchSimulationResponse(
        home_team=req.home_team,
        away_team=req.away_team,
        league=req.league,
        prob_home=float(row["prob_home"]),
        prob_draw=float(row["prob_draw"]),
        prob_away=float(row["prob_away"]),
        fair_odds_home=1.0 / max(float(row["prob_home"]), 1e-4),
        fair_odds_draw=1.0 / max(float(row["prob_draw"]), 1e-4),
        fair_odds_away=1.0 / max(float(row["prob_away"]), 1e-4),
        expected_home_goals=float(row["expected_home_goals"]),
        expected_away_goals=float(row["expected_away_goals"]),
        prob_over_25=float(row["prob_over_25"]),
        prob_btts=float(row["prob_btts"]),
        top_scorelines=[ScorelineProbability(home_goals=1, away_goals=1, probability=0.13)],
        metadata=InferenceMetadata(
            model_name="match_simulator", model_version="1.0.0", latency_ms=1.2
        ),
    )
    assert resp.league == "liga_mx"

    with pytest.raises(ValidationError, match="distinct teams"):
        MatchSimulationRequest(
            home_team="America", away_team="america", home_elo=1600, away_elo=1600
        )
    with pytest.raises(ValidationError, match="not both"):
        MatchSimulationRequest(
            home_team="Team A",
            away_team="Team B",
            mu_home=1.5,
            mu_away=1.2,
            home_elo=1600.0,
            away_elo=1550.0,
        )
    with pytest.raises(ValidationError, match="less than or equal to 50000"):
        MatchSimulationRequest(
            home_team="Team A",
            away_team="Team B",
            mu_home=1.5,
            mu_away=1.2,
            n_simulations=1_000_000,
        )


def test_scouting_schema_weights_and_openapi_generation() -> None:
    """Scouting weights validation and FastAPI OpenAPI 3.1 generation must succeed cleanly."""
    with pytest.raises(ValidationError, match="non-negative"):
        ScoutingSimilarRequest(player_name="Luka Modric", metric_weights={"xg_p90": -0.5})
    with pytest.raises(ValidationError, match="strictly positive"):
        ScoutingSimilarRequest(player_name="Luka Modric", metric_weights={"xg_p90": 0.0})

    app = FastAPI(title="Unified Sports Inference API", version=API_VERSION)

    @app.get("/health", response_model=HealthResponse)
    def _health() -> HealthResponse:
        return HealthResponse(status="ok", models_loaded=5)

    @app.get("/api/v1/models", response_model=ModelsRegistryResponse)
    def _models() -> ModelsRegistryResponse:
        return ModelsRegistryResponse(total_suites=0, models=[])

    @app.post("/api/v1/predict/xg", response_model=XGPredictionResponse)
    def _xg(payload: XGPredictionRequest) -> XGPredictionResponse:
        raise NotImplementedError

    @app.post("/api/v1/predict/wp", response_model=WPPredictionResponse)
    def _wp(payload: WPPredictionRequest) -> WPPredictionResponse:
        raise NotImplementedError

    @app.post("/api/v1/predict/draft", response_model=DraftPredictionResponse)
    def _draft(payload: DraftPredictionRequest) -> DraftPredictionResponse:
        raise NotImplementedError

    @app.post("/api/v1/simulate/match", response_model=MatchSimulationResponse)
    def _sim(payload: MatchSimulationRequest) -> MatchSimulationResponse:
        raise NotImplementedError

    @app.post("/api/v1/scouting/similar", response_model=ScoutingSimilarResponse)
    def _scout(payload: ScoutingSimilarRequest) -> ScoutingSimilarResponse:
        raise NotImplementedError

    spec = app.openapi()
    assert spec["openapi"].startswith("3.")
    assert len(spec["paths"]) == 7
    assert len(spec["components"]["schemas"]) >= 20
