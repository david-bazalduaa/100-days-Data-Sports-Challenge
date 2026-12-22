"""Pydantic v2 request and response contracts for the Unified Sports Inference API.

Defines strict boundary schemas (``extra="forbid"``) with domain bounds,
cross-field sports physics validators, OpenAPI examples, and server-side
feature expansion helpers across all five serving suites:
- Football Expected Goals (``POST /api/v1/predict/xg``)
- NFL Two-Stage Win Probability (``POST /api/v1/predict/wp``)
- NFL DraftEdge Talent Valuation (``POST /api/v1/predict/draft``)
- Football Match Simulation for Top 5 Europe + Liga MX (``POST /api/v1/simulate/match``)
- FootballScout Player Similarity (``POST /api/v1/scouting/similar``)
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

API_VERSION: str = "1.0.0"

NFLPosGroup = Literal[
    "QB",
    "RB",
    "WR",
    "TE",
    "OL",
    "DL",
    "EDGE",
    "LB",
    "DB",
    "ST",
    "UNKNOWN",
]
NFLConferenceGroup = Literal[
    "ACC",
    "Big 12",
    "Big Ten",
    "G5 / FCS / Other",
    "Notre Dame",
    "Pac-12",
    "SEC",
    "UNKNOWN",
]
NFLSchoolTier = Literal[
    "NFL Factory",
    "Mid-Tier Pipeline",
    "Developmental / Small",
    "UNKNOWN",
]
FootballLeague = Literal[
    "premier_league",
    "la_liga",
    "serie_a",
    "bundesliga",
    "ligue_1",
    "liga_mx",
    "international",
]


# ---------------------------------------------------------------------------
# Shared Base, Health & Error Contracts
# ---------------------------------------------------------------------------


class StrictBaseModel(BaseModel):
    """Shared Pydantic v2 base enforcing strict boundary validation."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


class InferenceMetadata(StrictBaseModel):
    """Standard execution telemetry attached to every prediction response."""

    model_name: str = Field(..., min_length=2, description="Canonical model suite identifier.")
    model_version: str = Field(
        ..., min_length=1, description="Semantic version of the serving artifact."
    )
    latency_ms: float = Field(
        ..., ge=0.0, description="Server-side inference runtime in milliseconds."
    )
    timestamp_utc: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="UTC timestamp when inference completed.",
    )


class ModelStatusItem(StrictBaseModel):
    """Runtime status entry for a single registered inference suite."""

    suite: Literal["football_xg", "nfl_wp", "nfl_draft", "match_simulator", "football_scout"]
    status: Literal["ready", "degraded", "unavailable"]
    version: str = Field(..., min_length=1)
    artifact_kb: float | None = Field(default=None, ge=0.0)


class HealthResponse(StrictBaseModel):
    """Service health payload returned by GET /health."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        json_schema_extra={
            "examples": [
                {
                    "status": "ok",
                    "api_version": API_VERSION,
                    "models_loaded": 5,
                    "timestamp_utc": "2026-12-15T19:00:00Z",
                }
            ]
        },
    )

    status: Literal["ok", "degraded"] = "ok"
    api_version: str = API_VERSION
    models_loaded: int = Field(..., ge=0)
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ModelsRegistryResponse(StrictBaseModel):
    """Inventory response returned by GET /api/v1/models."""

    api_version: str = API_VERSION
    total_suites: int = Field(..., ge=0)
    models: list[ModelStatusItem]


class APIErrorDetail(StrictBaseModel):
    """Granular field-level error record for structured 4xx/5xx responses."""

    field: str = Field(..., description="Dot-separated path to the offending input field.")
    reason: str = Field(..., description="Human-readable validation or domain error message.")


class APIErrorResponse(StrictBaseModel):
    """Uniform error envelope returned across all API endpoints."""

    error_code: str = Field(..., description="Stable machine-readable error code.")
    message: str = Field(..., description="Concise summary of the request or server failure.")
    details: list[APIErrorDetail] = Field(default_factory=list)
    context: dict[str, Any] | None = Field(default=None)


# ---------------------------------------------------------------------------
# Football Expected Goals (xG) Contracts
# ---------------------------------------------------------------------------


class ShotFeatures(StrictBaseModel):
    """Pre-shot spatial and contextual payload aligned with xg_model.joblib."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        json_schema_extra={
            "examples": [
                {
                    "distance_to_goal": 11.0,
                    "shot_angle_deg": 36.0,
                    "visible_angle_to_goal_deg": 29.0,
                    "is_one_on_one": 1,
                    "body_part": "right_foot",
                    "play_situation": "open_play",
                }
            ]
        },
    )

    distance_to_goal: float = Field(
        ...,
        gt=0.0,
        le=125.0,
        description="Euclidean distance from shot origin to goal center (yards).",
    )
    shot_angle_deg: float = Field(
        ..., ge=0.0, le=180.0, description="Total geometric angle between goalposts (degrees)."
    )
    visible_angle_to_goal_deg: float = Field(
        ...,
        ge=0.0,
        le=180.0,
        description="Unobstructed goal angle accounting for defenders (degrees).",
    )
    shot_eccentricity: float = Field(default=0.0, ge=0.0, le=90.0)
    defenders_in_cone_outfield: int = Field(default=1, ge=0, le=11)
    distance_to_nearest_defender: float = Field(default=2.5, ge=0.0, le=125.0)
    distance_to_goalkeeper: float = Field(default=10.0, ge=0.0, le=125.0)
    gk_depth_from_line: float = Field(default=2.0, ge=0.0, le=60.0)
    assist_pass_length: float | None = Field(default=None, ge=0.0, le=125.0)
    is_header: int = Field(default=0, ge=0, le=1)
    is_first_time: int = Field(default=0, ge=0, le=1)
    is_one_on_one: int = Field(default=0, ge=0, le=1)
    is_open_goal: int = Field(default=0, ge=0, le=1)
    under_pressure: int = Field(default=0, ge=0, le=1)
    follows_dribble: int = Field(default=0, ge=0, le=1)
    is_volley: int = Field(default=0, ge=0, le=1)
    is_assisted: int = Field(default=1, ge=0, le=1)
    assist_is_cross: int = Field(default=0, ge=0, le=1)
    assist_is_through_ball: int = Field(default=0, ge=0, le=1)
    assist_is_cutback: int = Field(default=0, ge=0, le=1)
    is_counter: int = Field(default=0, ge=0, le=1)
    is_set_piece: int = Field(default=0, ge=0, le=1)
    body_part: Literal["head", "left_foot", "right_foot", "other"] = "right_foot"
    play_situation: Literal["open_play", "counter_attack", "set_piece"] = "open_play"

    @model_validator(mode="after")
    def validate_shot_physics(self) -> ShotFeatures:
        """Enforce cross-field geometric and biomechanical shot consistency."""
        if self.visible_angle_to_goal_deg > self.shot_angle_deg + 1.0:
            raise ValueError(
                "visible_angle_to_goal_deg cannot exceed shot_angle_deg (+1.0 deg tolerance)."
            )
        if self.is_header == 1 and self.body_part != "head":
            raise ValueError("body_part must be 'head' when is_header is 1.")
        if self.body_part == "head" and self.is_header == 0:
            raise ValueError("is_header must be 1 when body_part is 'head'.")
        return self


class XGPredictionRequest(StrictBaseModel):
    """Batch request envelope for POST /api/v1/predict/xg."""

    shots: list[ShotFeatures] = Field(..., min_length=1, max_length=500)
    model_version: Literal["v1", "v2"] = Field(
        default="v1",
        description="Target xG model version (v1 geometry baseline; v2 player-adjusted challenger).",
    )


class XGShotPrediction(StrictBaseModel):
    """Single calibrated expected-goals prediction output."""

    shot_index: int = Field(..., ge=0)
    xg: float = Field(..., ge=0.0, le=1.0)
    is_big_chance: bool = Field(..., description="True when calibrated xG >= 0.30.")


class XGPredictionResponse(StrictBaseModel):
    """Response payload returned by POST /api/v1/predict/xg."""

    predictions: list[XGShotPrediction]
    total_xg: float = Field(..., ge=0.0)
    metadata: InferenceMetadata


# ---------------------------------------------------------------------------
# NFL Two-Stage Win Probability Contracts
# ---------------------------------------------------------------------------


class NFLPlayState(StrictBaseModel):
    """Raw pre-snap NFL game state; engineered ratios are computed server-side."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        json_schema_extra={
            "examples": [
                {
                    "score_differential": -3.0,
                    "game_seconds_remaining": 140.0,
                    "half_seconds_remaining": 140.0,
                    "yardline_100": 32.0,
                    "down": 3,
                    "ydstogo": 6.0,
                    "posteam_spread": -1.5,
                    "total_line": 48.5,
                    "is_dome": 1,
                }
            ]
        },
    )

    score_differential: float = Field(
        ..., ge=-70.0, le=70.0, description="Possession team score minus opponent score."
    )
    game_seconds_remaining: float = Field(..., ge=0.0, le=3600.0)
    half_seconds_remaining: float = Field(..., ge=0.0, le=1800.0)
    yardline_100: float = Field(..., ge=1.0, le=99.0, description="Yards from opponent end zone.")
    down: int = Field(
        ..., ge=0, le=4, description="Down 1-4 for scrimmage plays; 0 only for PAT/2-pt."
    )
    ydstogo: float = Field(..., ge=0.0, le=99.0)
    posteam_timeouts_remaining: int = Field(default=3, ge=0, le=3)
    defteam_timeouts_remaining: int = Field(default=3, ge=0, le=3)
    receive_2h_ko: int = Field(default=0, ge=0, le=1)
    is_home_posteam: int = Field(default=1, ge=0, le=1)
    is_pat_or_2pt: int = Field(default=0, ge=0, le=1)
    posteam_spread: float = Field(
        default=0.0,
        ge=-35.0,
        le=35.0,
        description="Pre-game point spread favoring posteam (+ favored).",
    )
    total_line: float = Field(
        default=45.5, ge=20.0, le=90.0, description="Pre-game Vegas over/under total."
    )
    div_game: int = Field(default=0, ge=0, le=1)
    is_defending_sb_champ: int = Field(default=0, ge=0, le=1)
    is_dome: int = Field(default=0, ge=0, le=1)
    is_precipitation: int = Field(default=0, ge=0, le=1)
    temp_f: float | None = Field(
        default=None, ge=-30.0, le=120.0, description="Outdoor temperature (F); null for domes."
    )
    wind_mph: float | None = Field(
        default=None, ge=0.0, le=80.0, description="Outdoor wind speed (mph); null for domes."
    )

    @model_validator(mode="after")
    def validate_nfl_physics(self) -> NFLPlayState:
        """Enforce NFL clock, down, and field-position invariants."""
        if self.half_seconds_remaining > self.game_seconds_remaining:
            raise ValueError("half_seconds_remaining cannot exceed game_seconds_remaining.")
        if self.is_pat_or_2pt == 0:
            if self.down == 0:
                raise ValueError("down must be between 1 and 4 when is_pat_or_2pt is 0.")
            if self.ydstogo < 1.0:
                raise ValueError("ydstogo must be >= 1.0 on regular scrimmage plays.")
            if self.ydstogo > self.yardline_100:
                raise ValueError("ydstogo cannot exceed yardline_100 on regular scrimmage plays.")
        return self

    def to_model_feature_dict(self) -> dict[str, float | None]:
        """Expand raw game state into the exact 29-feature schema expected by wp_model.joblib."""
        time_frac = self.game_seconds_remaining / 3600.0
        return {
            "score_differential": float(self.score_differential),
            "game_seconds_remaining": float(self.game_seconds_remaining),
            "half_seconds_remaining": float(self.half_seconds_remaining),
            "yardline_100": float(self.yardline_100),
            "down": float(self.down),
            "ydstogo": float(self.ydstogo),
            "posteam_timeouts_remaining": float(self.posteam_timeouts_remaining),
            "defteam_timeouts_remaining": float(self.defteam_timeouts_remaining),
            "receive_2h_ko": float(self.receive_2h_ko),
            "is_home_posteam": float(self.is_home_posteam),
            "is_pat_or_2pt": float(self.is_pat_or_2pt),
            "is_red_zone": float(int(self.yardline_100 <= 20.0)),
            "is_goal_to_go": float(
                int(self.is_pat_or_2pt == 0 and self.ydstogo >= self.yardline_100)
            ),
            "posteam_spread": float(self.posteam_spread),
            "time_remaining_frac": float(time_frac),
            "spread_time_decay": float(self.posteam_spread * time_frac),
            "score_diff_time_ratio": float(
                self.score_differential / math.sqrt(self.game_seconds_remaining + 10.0)
            ),
            "is_two_minute_warning": float(int(self.half_seconds_remaining <= 120.0)),
            "total_line": float(self.total_line),
            "score_diff_over_total": float(self.score_differential / max(self.total_line, 1.0)),
            "div_game": float(self.div_game),
            "is_defending_sb_champ": float(self.is_defending_sb_champ),
            "is_dome": float(self.is_dome),
            "is_precipitation": float(self.is_precipitation),
            "temp_f": self.temp_f,
            "wind_mph": self.wind_mph,
            "in_fg_range": float(int(self.yardline_100 <= 38.0)),
            "is_one_score_game": float(int(abs(self.score_differential) <= 8.0)),
            "timeout_diff": float(
                self.posteam_timeouts_remaining - self.defteam_timeouts_remaining
            ),
        }


class WPPredictionRequest(StrictBaseModel):
    """Batch request envelope for POST /api/v1/predict/wp."""

    plays: list[NFLPlayState] = Field(..., min_length=1, max_length=500)
    include_drive_outcomes: bool = Field(
        default=True, description="Include calibrated 5-class drive probabilities."
    )


class DriveOutcomeProbabilities(StrictBaseModel):
    """Calibrated 5-class NFL drive outcome distribution summing to 1.0."""

    touchdown: float = Field(..., ge=0.0, le=1.0)
    field_goal: float = Field(..., ge=0.0, le=1.0)
    punt: float = Field(..., ge=0.0, le=1.0)
    turnover_or_fail: float = Field(..., ge=0.0, le=1.0)
    end_of_half: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_drive_simplex(self) -> DriveOutcomeProbabilities:
        """Verify drive outcome probabilities sum to 1.0."""
        total = (
            self.touchdown + self.field_goal + self.punt + self.turnover_or_fail + self.end_of_half
        )
        if abs(total - 1.0) > 1e-3:
            raise ValueError(
                f"Drive outcome probabilities must sum to 1.0 (+/-1e-3), got {total:.4f}."
            )
        return self


class WPPlayPrediction(StrictBaseModel):
    """Single NFL play Win Probability and optional Drive Outcome forecast."""

    play_index: int = Field(..., ge=0)
    win_probability: float = Field(..., ge=0.0, le=1.0)
    drive_outcomes: DriveOutcomeProbabilities | None = None


class WPPredictionResponse(StrictBaseModel):
    """Response payload returned by POST /api/v1/predict/wp."""

    predictions: list[WPPlayPrediction]
    metadata: InferenceMetadata


# ---------------------------------------------------------------------------
# NFL DraftEdge Contracts
# ---------------------------------------------------------------------------


class DraftProspectInput(StrictBaseModel):
    """Prospect input payload aligned with draft_model.predict_draft_value()."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        json_schema_extra={
            "examples": [
                {
                    "pick": 15,
                    "pos_group": "WR",
                    "age_at_draft": 21.2,
                    "conference_group": "SEC",
                    "school_tier": "NFL Factory",
                    "is_power5": 1,
                    "forty_z": 1.1,
                }
            ]
        },
    )

    pick: int = Field(..., ge=1, le=300, description="Overall draft selection number.")
    round: int | None = Field(
        default=None, ge=1, le=7, description="Draft round (inferred from pick if omitted)."
    )
    pos_group: NFLPosGroup = Field(..., description="Standardized NFL positional group.")
    age_at_draft: float | None = Field(default=None, ge=18.0, le=32.0)
    team: str = Field(default="UNKNOWN", min_length=2, max_length=12)
    conference_group: NFLConferenceGroup = "UNKNOWN"
    school_tier: NFLSchoolTier = "UNKNOWN"
    is_power5: int = Field(default=0, ge=0, le=1)
    conference_strength: float = Field(default=1.0, ge=0.0, le=5.0)
    school_prior_picks_rate: float = Field(default=1.0, ge=0.0, le=20.0)
    combine_drills_completed: int | None = Field(default=None, ge=0, le=8)
    ht_inches_z: float | None = Field(default=None, ge=-8.0, le=8.0)
    wt_z: float | None = Field(default=None, ge=-8.0, le=8.0)
    forty_z: float | None = Field(default=None, ge=-8.0, le=8.0)
    vertical_z: float | None = Field(default=None, ge=-8.0, le=8.0)
    broad_jump_z: float | None = Field(default=None, ge=-8.0, le=8.0)
    bench_z: float | None = Field(default=None, ge=-8.0, le=8.0)
    cone_z: float | None = Field(default=None, ge=-8.0, le=8.0)
    shuttle_z: float | None = Field(default=None, ge=-8.0, le=8.0)
    speed_score_z: float | None = Field(default=None, ge=-8.0, le=8.0)
    explosiveness_z: float | None = Field(default=None, ge=-8.0, le=8.0)
    agility_z: float | None = Field(default=None, ge=-8.0, le=8.0)
    athletic_composite_z: float | None = Field(default=None, ge=-8.0, le=8.0)

    def to_model_feature_dict(self) -> dict[str, Any]:
        """Expand raw prospect payload into the exact feature schema expected by draft_model.joblib."""
        inferred_round = (
            self.round if self.round is not None else min(7, ((self.pick - 1) // 32) + 1)
        )
        if inferred_round == 1:
            draft_day = "Day 1 (R1)"
        elif inferred_round <= 3:
            draft_day = "Day 2 (R2-R3)"
        else:
            draft_day = "Day 3 (R4-R7)"

        age = float(self.age_at_draft) if self.age_at_draft is not None else 22.2
        raw_z_fields = (
            self.ht_inches_z,
            self.wt_z,
            self.forty_z,
            self.vertical_z,
            self.broad_jump_z,
            self.bench_z,
            self.cone_z,
            self.shuttle_z,
        )
        observed_drills = sum(1 for v in raw_z_fields if v is not None)
        drills_completed = (
            self.combine_drills_completed
            if self.combine_drills_completed is not None
            else observed_drills
        )
        has_combine = int(drills_completed > 0 or observed_drills > 0)

        return {
            "pick": float(self.pick),
            "round": float(inferred_round),
            "age_at_draft": age,
            "is_young_prospect": float(int(age <= 21.5)),
            "ht_inches_z": float(self.ht_inches_z or 0.0),
            "wt_z": float(self.wt_z or 0.0),
            "forty_z": float(self.forty_z or 0.0),
            "vertical_z": float(self.vertical_z or 0.0),
            "broad_jump_z": float(self.broad_jump_z or 0.0),
            "bench_z": float(self.bench_z or 0.0),
            "cone_z": float(self.cone_z or 0.0),
            "shuttle_z": float(self.shuttle_z or 0.0),
            "speed_score_z": float(self.speed_score_z or 0.0),
            "explosiveness_z": float(self.explosiveness_z or 0.0),
            "agility_z": float(self.agility_z or 0.0),
            "athletic_composite_z": float(self.athletic_composite_z or 0.0),
            "has_combine_data": float(has_combine),
            "combine_drills_completed": float(drills_completed),
            "is_power5": float(self.is_power5),
            "conference_strength": float(self.conference_strength),
            "school_prior_picks_rate": float(self.school_prior_picks_rate),
            "pos_group": self.pos_group,
            "conference_group": self.conference_group,
            "school_tier": self.school_tier,
            "draft_day": draft_day,
            "team": self.team,
        }


class DraftPredictionRequest(StrictBaseModel):
    """Batch request envelope for POST /api/v1/predict/draft."""

    prospects: list[DraftProspectInput] = Field(..., min_length=1, max_length=256)
    include_shap: bool = Field(
        default=False, description="Attach top SHAP feature drivers per prospect."
    )


class DraftRiskTiers(StrictBaseModel):
    """Calibrated four-class NFL career outcome probabilities summing to 1.0."""

    bust: float = Field(..., ge=0.0, le=1.0)
    backup: float = Field(..., ge=0.0, le=1.0)
    solid_starter: float = Field(..., ge=0.0, le=1.0)
    star: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_simplex_sum(self) -> DraftRiskTiers:
        """Ensure tier probabilities conserve probability mass (sum == 1.0)."""
        total = self.bust + self.backup + self.solid_starter + self.star
        if abs(total - 1.0) > 1e-3:
            raise ValueError(f"Risk tier probabilities must sum to 1.0 (+/-1e-3), got {total:.4f}.")
        return self


class DraftProspectPrediction(StrictBaseModel):
    """Calibrated DraftEdge valuation, uncertainty band, and risk profile."""

    prospect_index: int = Field(..., ge=0)
    pred_wav_per_yr: float = Field(..., ge=0.0)
    capital_baseline_wav_yr: float = Field(..., ge=0.0)
    draft_edge_delta: float
    pred_p10: float = Field(..., ge=0.0)
    pred_p90: float = Field(..., ge=0.0)
    prob_quality_starter: float = Field(..., ge=0.0, le=1.0)
    most_likely_tier: Literal["Bust", "Backup/Depth", "Solid Starter", "Star"]
    risk_tiers: DraftRiskTiers
    top_drivers: dict[str, float] | None = None

    @model_validator(mode="after")
    def validate_quantile_order(self) -> DraftProspectPrediction:
        """Prevent quantile crossing between P10 floor and P90 ceiling."""
        if self.pred_p10 > self.pred_p90 + 1e-6:
            raise ValueError(
                f"Quantile crossing detected: pred_p10 ({self.pred_p10}) > pred_p90 ({self.pred_p90})."
            )
        return self


class DraftPredictionResponse(StrictBaseModel):
    """Response payload returned by POST /api/v1/predict/draft."""

    predictions: list[DraftProspectPrediction]
    metadata: InferenceMetadata


# ---------------------------------------------------------------------------
# Football Match Simulation Contracts (Top 5 Europe + Liga MX + International)
# ---------------------------------------------------------------------------


class MatchSimulationRequest(StrictBaseModel):
    """Request payload for POST /api/v1/simulate/match supporting goal-rate or Elo mode."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        json_schema_extra={
            "examples": [
                {
                    "home_team": "Club America",
                    "away_team": "Monterrey",
                    "league": "liga_mx",
                    "home_elo": 1680.0,
                    "away_elo": 1635.0,
                    "is_neutral": False,
                    "lambda_shared": 0.20,
                    "n_simulations": 10000,
                    "seed": 42,
                }
            ]
        },
    )

    home_team: str = Field(..., min_length=2, max_length=64)
    away_team: str = Field(..., min_length=2, max_length=64)
    league: FootballLeague = Field(default="international")
    mu_home: float | None = Field(
        default=None, gt=0.05, le=6.0, description="Direct home expected goals."
    )
    mu_away: float | None = Field(
        default=None, gt=0.05, le=6.0, description="Direct away expected goals."
    )
    home_elo: float | None = Field(
        default=None, ge=800.0, le=2600.0, description="Pre-match home Elo rating."
    )
    away_elo: float | None = Field(
        default=None, ge=800.0, le=2600.0, description="Pre-match away Elo rating."
    )
    is_neutral: bool = Field(
        default=False, description="Disable home-field advantage on neutral grounds."
    )
    lambda_shared: float = Field(
        default=0.20, ge=0.0, le=0.60, description="Bivariate Poisson shared tempo covariance."
    )
    n_simulations: int = Field(
        default=10_000, ge=100, le=50_000, description="Monte Carlo trajectories."
    )
    seed: int | None = Field(default=42, ge=0, le=2_147_483_647)

    @model_validator(mode="after")
    def validate_simulation_mode(self) -> MatchSimulationRequest:
        """Enforce distinct teams and mutually exclusive complete strength inputs."""
        if self.home_team.lower() == self.away_team.lower():
            raise ValueError("home_team and away_team must be distinct teams.")
        has_mu = self.mu_home is not None or self.mu_away is not None
        has_elo = self.home_elo is not None or self.away_elo is not None
        if has_mu and has_elo:
            raise ValueError("Provide either (mu_home, mu_away) OR (home_elo, away_elo), not both.")
        if not has_mu and not has_elo:
            raise ValueError("Provide either (mu_home, mu_away) OR (home_elo, away_elo).")
        if has_mu and (self.mu_home is None or self.mu_away is None):
            raise ValueError("Both mu_home and mu_away are required in goal-rate mode.")
        if has_elo and (self.home_elo is None or self.away_elo is None):
            raise ValueError("Both home_elo and away_elo are required in Elo mode.")
        return self


class ScorelineProbability(StrictBaseModel):
    """Single exact 90-minute scoreline probability entry."""

    home_goals: int = Field(..., ge=0, le=15)
    away_goals: int = Field(..., ge=0, le=15)
    probability: float = Field(..., ge=0.0, le=1.0)


class MatchSimulationResponse(StrictBaseModel):
    """Calibrated 1/X/2, fair odds, totals, and top scorelines from MatchSimulator."""

    home_team: str
    away_team: str
    league: FootballLeague
    prob_home: float = Field(..., ge=0.0, le=1.0)
    prob_draw: float = Field(..., ge=0.0, le=1.0)
    prob_away: float = Field(..., ge=0.0, le=1.0)
    fair_odds_home: float = Field(..., gt=1.0)
    fair_odds_draw: float = Field(..., gt=1.0)
    fair_odds_away: float = Field(..., gt=1.0)
    expected_home_goals: float = Field(..., ge=0.0)
    expected_away_goals: float = Field(..., ge=0.0)
    prob_over_25: float = Field(..., ge=0.0, le=1.0)
    prob_btts: float = Field(..., ge=0.0, le=1.0)
    top_scorelines: list[ScorelineProbability] = Field(..., min_length=1, max_length=10)
    metadata: InferenceMetadata

    @model_validator(mode="after")
    def validate_1x2_simplex(self) -> MatchSimulationResponse:
        """Verify 1/X/2 outcome probabilities sum to 1.0."""
        total = self.prob_home + self.prob_draw + self.prob_away
        if abs(total - 1.0) > 1e-3:
            raise ValueError(f"1/X/2 probabilities must sum to 1.0 (+/-1e-3), got {total:.4f}.")
        return self


# ---------------------------------------------------------------------------
# FootballScout Player Similarity Contracts (Upgraded for Day 71 Backend)
# ---------------------------------------------------------------------------


class ScoutingSimilarRequest(StrictBaseModel):
    """Request payload for POST /api/v1/scouting/similar."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        json_schema_extra={
            "examples": [
                {
                    "player_name": "Luka Modric",
                    "top_n": 5,
                    "same_position": True,
                    "min_minutes": 200.0,
                    "max_age": 25,
                    "distance_metric": "cosine",
                    "metric_profile": "progression",
                    "include_value_metrics": True,
                }
            ]
        },
    )

    player_name: str = Field(..., min_length=2, max_length=80)
    top_n: int = Field(default=5, ge=1, le=25)
    same_position: bool = Field(default=True)
    min_minutes: float = Field(default=200.0, ge=0.0, le=4500.0)
    max_age: int | None = Field(
        default=None, ge=16, le=45, description="Optional recruitment age ceiling."
    )
    scaler_type: Literal["standard", "robust"] = "standard"
    distance_metric: Literal["cosine", "euclidean"] = Field(
        default="cosine",
        description="Cosine matches stylistic direction; euclidean penalizes volume magnitude gaps.",
    )
    metric_profile: Literal["balanced", "progression", "finishing", "pressing"] = Field(
        default="balanced",
        description="Tactical weighting preset applied to style vectors in the Day 71 backend.",
    )
    metric_weights: dict[str, float] | None = Field(
        default=None,
        description="Optional custom non-negative per-metric weights overriding metric_profile.",
    )
    include_value_metrics: bool = Field(
        default=True,
        description="Include Phase 3 possession-value metrics (VAEP/xG Buildup) when available.",
    )

    @model_validator(mode="after")
    def validate_metric_weights(self) -> ScoutingSimilarRequest:
        """Ensure custom metric weights are finite and non-negative with positive sum."""
        if self.metric_weights is not None:
            if not self.metric_weights:
                raise ValueError("metric_weights cannot be an empty mapping when provided.")
            if any(w < 0.0 for w in self.metric_weights.values()):
                raise ValueError("All metric_weights values must be non-negative.")
            if sum(self.metric_weights.values()) <= 0.0:
                raise ValueError("Sum of metric_weights must be strictly positive.")
        return self


class SimilarPlayerMatch(StrictBaseModel):
    """Single tactical replacement candidate returned by FootballScout."""

    rank: int = Field(..., ge=1)
    player_name: str
    team_name: str
    primary_position: str
    position_group: str
    age: int | None = Field(default=None, ge=16, le=45)
    total_minutes_played: float = Field(..., ge=0.0)
    similarity_score: float = Field(..., ge=-100.0, le=100.0)
    vaep_p90: float | None = None
    xg_buildup_p90: float | None = None
    top_matching_traits: list[str] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)


class ScoutingSimilarResponse(StrictBaseModel):
    """Response payload returned by POST /api/v1/scouting/similar."""

    target_player: str
    target_team: str
    metric_profile: str
    distance_metric: str
    matches: list[SimilarPlayerMatch]
    metadata: InferenceMetadata
