"""Unified Model Evaluation Harness & CI/CD Quality-Gate Pytest Suite.

Verifies shared inference contracts, probability bounds, simplex conservation,
domain-specific physical invariants, defensive schema validation, and
calibration regression quality gates across all seven Phase 3 model suites:
1. Football Expected Goals (``src/models/xg_inference.py``)
2. NFL Two-Stage Win Probability (``src/models/wp_inference.py``)
3. NFL DraftEdge Value & Risk Tiers (``src/models/draft_model.py``)
4. Dynamic Elo Rating Engine (``src/models/elo.py``)
5. Bivariate Poisson Monte Carlo Simulator (``src/models/simulator.py``)
6. Football Simplified VAEP Action Valuation (``src/models/vaep.py``)
7. MatchOracle Temporal Stacking Forecaster (``src/models/match_forecaster.py``)
"""

from __future__ import annotations

from pathlib import Path

import lightgbm  # noqa: F401  # Load native runtime cleanly before pyarrow on Windows
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, root_mean_squared_error

from src.models import (
    draft_model,
    elo,
    match_forecaster,
    simulator,
    vaep,
    wp_inference,
    xg_inference,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_FB = REPO_ROOT / "models" / "football"
MODELS_NFL = REPO_ROOT / "models" / "nfl"
DATA_DIR = REPO_ROOT / "data"

ARTIFACT_SPECS: list[tuple[str, Path, float]] = [
    ("football_xg", MODELS_FB / "xg_model.joblib", 25.0),
    ("nfl_wp", MODELS_NFL / "wp_model.joblib", 25.0),
    ("nfl_draft", MODELS_NFL / "draft_model.joblib", 25.0),
    ("football_vaep", MODELS_FB / "vaep_model.joblib", 25.0),
    ("football_match_forecaster", MODELS_FB / "match_forecaster.joblib", 25.0),
]


# ---------------------------------------------------------------------------
# Shared Module-Scoped Fixtures (Loaded Once per Pytest Run for Fast CI)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def xg_sample_df() -> pd.DataFrame:
    """Load Football xG evaluation dataset (StatsBomb World Cup 2022 shots)."""
    return pd.read_parquet(DATA_DIR / "processed" / "football" / "xg_features_sb_43_106.parquet")


@pytest.fixture(scope="module")
def wp_sample_df() -> pd.DataFrame:
    """Load deterministic 2023 NFL WP feature slice for fast contract verification."""
    df = pd.read_parquet(DATA_DIR / "features" / "nfl" / "wp_features_2023.parquet")
    return df.head(250).copy()


@pytest.fixture(scope="module")
def draft_sample_df() -> pd.DataFrame:
    """Load NFL DraftEdge evaluation sample."""
    return pd.read_parquet(DATA_DIR / "features" / "nfl" / "draft_features.parquet")


@pytest.fixture(scope="module")
def vaep_bundle() -> tuple[vaep.SimplifiedVAEPModel, pd.DataFrame, pd.DataFrame]:
    """Load persisted VAEP model and a 3-match SPADL action sample."""
    model = vaep.SimplifiedVAEPModel.load(MODELS_FB / "vaep_model.joblib")
    events = pd.read_parquet(DATA_DIR / "raw" / "statsbomb" / "sb_events_43_106.parquet")
    sample_matches = events["match_id"].dropna().unique()[:3]
    spadl = vaep.convert_events_to_spadl(events[events["match_id"].isin(sample_matches)])
    feats = vaep.build_vaep_features(spadl)
    return model, spadl, feats


@pytest.fixture(scope="module")
def match_forecaster_bundle() -> tuple[match_forecaster.MatchForecaster, pd.DataFrame]:
    """Load persisted MatchForecaster bundle and causal WC2022 match dataset."""
    model = match_forecaster.MatchForecaster.load(MODELS_FB / "match_forecaster.joblib")
    df = match_forecaster.load_match_stacking_dataset(
        DATA_DIR / "features" / "football" / "match_result_features.parquet",
        DATA_DIR / "features" / "football" / "elo_ratings_prematch.parquet",
    )
    return model, df


# ---------------------------------------------------------------------------
# 1. Artifact Integrity & Footprint Contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("suite_name,artifact_path,max_mb", ARTIFACT_SPECS)
def test_persisted_artifact_exists_and_compact(
    suite_name: str,
    artifact_path: Path,
    max_mb: float,
) -> None:
    """Every serialized Phase 3 model bundle must exist and stay under its CI size budget."""
    assert artifact_path.exists(), f"[{suite_name}] Missing artifact: {artifact_path}"
    size_mb = artifact_path.stat().st_size / (1024.0 * 1024.0)
    assert 0.0 < size_mb <= max_mb, f"[{suite_name}] Unexpected size: {size_mb:.2f} MB"


# ---------------------------------------------------------------------------
# 2. Strict Probability Bounds & Simplex Conservation Across All 7 Suites
# ---------------------------------------------------------------------------


def test_xg_probability_bounds_and_determinism(xg_sample_df: pd.DataFrame) -> None:
    """Football xG predictions must be finite, bounded in [0, 1], and deterministic."""
    sub = xg_sample_df.head(100)
    p1 = xg_inference.predict_xg(sub)
    p2 = xg_inference.predict_xg(sub)
    assert p1.shape == (100,)
    assert np.isfinite(p1).all()
    assert np.all((p1 >= 0.0) & (p1 <= 1.0))
    np.testing.assert_allclose(p1, p2, rtol=0.0, atol=1e-12)


def test_wp_probability_bounds_and_drive_simplex(wp_sample_df: pd.DataFrame) -> None:
    """NFL WP must lie in [0, 1] and live-drive 5-class probabilities must sum to 1."""
    wp_probs = wp_inference.predict_wp(wp_sample_df)
    assert wp_probs.shape == (len(wp_sample_df),)
    assert np.isfinite(wp_probs).all()
    assert np.all((wp_probs >= 0.0) & (wp_probs <= 1.0))

    drive_df = wp_inference.predict_drive_outcomes(wp_sample_df)
    live_mask = wp_sample_df["is_pat_or_2pt"].to_numpy() == 0
    live_probs = drive_df.loc[live_mask].to_numpy(dtype=np.float64)
    assert np.isfinite(live_probs).all()
    assert np.all((live_probs >= 0.0) & (live_probs <= 1.0))
    np.testing.assert_allclose(live_probs.sum(axis=1), 1.0, atol=1e-6)


def test_draft_edge_bounds_quantiles_and_tier_simplex(draft_sample_df: pd.DataFrame) -> None:
    """DraftEdge outputs must satisfy quantile order (P10 <= P90) and 4-tier simplex sums."""
    preds = draft_model.predict_draft_value(draft_sample_df.head(120))
    assert np.isfinite(preds["pred_wav_per_yr"]).all()
    assert (preds["pred_wav_per_yr"] >= 0.0).all()
    assert (preds["pred_p10"] <= preds["pred_p90"] + 1e-6).all()
    assert preds["prob_quality_starter"].between(0.0, 1.0).all()

    tier_cols = ["prob_bust", "prob_backup", "prob_solid_starter", "prob_star"]
    tier_mat = preds[tier_cols].to_numpy(dtype=np.float64)
    assert np.isfinite(tier_mat).all()
    assert np.all((tier_mat >= 0.0) & (tier_mat <= 1.0))
    np.testing.assert_allclose(tier_mat.sum(axis=1), 1.0, atol=1e-6)


def test_elo_probability_bounds_symmetry_and_zero_sum() -> None:
    """DynamicEloRating must satisfy neutral symmetry and zero-sum rating updates."""
    engine = elo.DynamicEloRating(k_factor=32.0, home_advantage=65.0)
    p_ab = engine.expected_score(1650.0, 1450.0, is_neutral=True)
    p_ba = engine.expected_score(1450.0, 1650.0, is_neutral=True)
    assert 0.5 < p_ab < 1.0
    assert np.isclose(p_ab + p_ba, 1.0, atol=1e-12)

    mini_games = pd.DataFrame(
        [
            {
                "match_date": "2024-06-14",
                "home_team": "TeamA",
                "away_team": "TeamB",
                "home_score": 2,
                "away_score": 0,
                "is_neutral": True,
            },
            {
                "match_date": "2024-06-18",
                "home_team": "TeamB",
                "away_team": "TeamC",
                "home_score": 1,
                "away_score": 1,
                "is_neutral": True,
            },
        ]
    )
    out = engine.fit_transform(mini_games)
    total_rating = sum(engine.get_rating(t) for t in ("TeamA", "TeamB", "TeamC"))
    assert np.isclose(total_rating, 3.0 * engine.base_rating, atol=1e-6)
    assert out["elo_prob_home"].between(0.0, 1.0).all()


def test_simulator_simplex_score_matrix_and_reproducibility() -> None:
    """MatchSimulator must conserve 1/X/2 and score-matrix mass and remain deterministic."""
    sim_a = simulator.MatchSimulator(n_simulations=15_000, seed=42)
    sim_b = simulator.MatchSimulator(n_simulations=15_000, seed=42)
    res_a = sim_a.simulate_from_elo(1700.0, 1500.0, lambda_shared=0.20, is_neutral=True)
    res_b = sim_b.simulate_from_elo(1700.0, 1500.0, lambda_shared=0.20, is_neutral=True)

    assert np.isclose(res_a.prob_home + res_a.prob_draw + res_a.prob_away, 1.0, atol=1e-12)
    assert np.isclose(res_a.score_matrix.sum(), 1.0, atol=1e-12)
    assert np.isclose(res_a.prob_home, res_b.prob_home, atol=1e-12)
    assert 0.0 <= res_a.prob_over_25 <= 1.0
    assert 0.0 <= res_a.prob_btts <= 1.0


def test_vaep_probability_bounds_and_action_value_range(
    vaep_bundle: tuple[vaep.SimplifiedVAEPModel, pd.DataFrame, pd.DataFrame],
) -> None:
    """VAEP probabilities must lie in [0, 1] and action deltas must remain bounded in [-2, 2]."""
    model, spadl, feats = vaep_bundle
    p_scores, p_concedes = model.predict_probabilities(feats)
    assert np.isfinite(p_scores).all() and np.isfinite(p_concedes).all()
    assert np.all((p_scores >= 0.0) & (p_scores <= 1.0))
    assert np.all((p_concedes >= 0.0) & (p_concedes <= 1.0))

    valued = model.value_actions(spadl, X=feats)
    assert np.isfinite(valued["vaep_value"]).all()
    assert valued["vaep_value"].between(-2.0, 2.0).all()
    np.testing.assert_allclose(
        valued["vaep_value"].to_numpy(),
        (valued["offensive_value"] + valued["defensive_value"]).to_numpy(),
        atol=1e-10,
    )


def test_match_forecaster_simplex_and_determinism(
    match_forecaster_bundle: tuple[match_forecaster.MatchForecaster, pd.DataFrame],
) -> None:
    """MatchForecaster must output deterministic, finite 1/X/2 probabilities summing to 1."""
    model, df = match_forecaster_bundle
    sub = df.tail(12)
    p1 = model.predict_proba(sub)
    p2 = model.predict_proba(sub)
    assert p1.shape == (12, 3)
    assert np.isfinite(p1).all()
    assert np.all((p1 >= 0.0) & (p1 <= 1.0))
    np.testing.assert_allclose(p1.sum(axis=1), 1.0, atol=1e-10)
    np.testing.assert_allclose(p1, p2, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. Domain-Specific Physical & Sports Monotonicity Invariants
# ---------------------------------------------------------------------------


def test_xg_physical_distance_monotonicity(xg_sample_df: pd.DataFrame) -> None:
    """A central 6-yard shot must strictly outscore a 30-yard wide shot."""
    base_row = xg_sample_df.iloc[0].copy()
    close_central = base_row.copy()
    close_central["distance_to_goal"] = 6.0
    close_central["visible_angle_to_goal"] = 0.85
    close_central["shot_x"] = 114.0
    close_central["shot_y"] = 40.0

    far_wide = base_row.copy()
    far_wide["distance_to_goal"] = 30.0
    far_wide["visible_angle_to_goal"] = 0.14
    far_wide["shot_x"] = 92.0
    far_wide["shot_y"] = 18.0

    preds = xg_inference.predict_xg(pd.DataFrame([close_central, far_wide]))
    assert preds[0] > preds[1], (
        f"Expected close central xG ({preds[0]:.3f}) > far wide xG ({preds[1]:.3f})"
    )


def test_wp_score_and_clock_monotonicity() -> None:
    """Leading +14 must beat tied > -14, and a +7 Q4 lead grows as the clock winds down."""

    def _play(score_diff: float, sec_rem: float) -> dict[str, float | int]:
        return {
            "score_differential": score_diff,
            "game_seconds_remaining": sec_rem,
            "half_seconds_remaining": min(sec_rem, 1800.0),
            "yardline_100": 50.0,
            "down": 1,
            "ydstogo": 10.0,
            "posteam_timeouts_remaining": 3,
            "defteam_timeouts_remaining": 3,
            "receive_2h_ko": 0,
            "is_home_posteam": 1,
            "is_pat_or_2pt": 0,
            "is_red_zone": 0,
            "is_goal_to_go": 0,
            "posteam_spread": 0.0,
            "time_remaining_frac": sec_rem / 3600.0,
            "spread_time_decay": 0.0,
            "score_diff_time_ratio": score_diff / np.sqrt(sec_rem + 1.0),
            "is_two_minute_warning": int(sec_rem <= 120.0),
            "total_line": 45.0,
            "score_diff_over_total": score_diff / 45.0,
            "div_game": 0,
            "is_defending_sb_champ": 0,
            "is_dome": 1,
            "is_precipitation": 0,
            "temp_f": 70.0,
            "wind_mph": 0.0,
            "in_fg_range": 0,
            "is_one_score_game": int(abs(score_diff) <= 8.0),
            "timeout_diff": 0,
        }

    p_score = wp_inference.predict_wp([_play(14.0, 120.0), _play(0.0, 120.0), _play(-14.0, 120.0)])
    assert p_score[0] > p_score[1] > p_score[2]

    p_clock = wp_inference.predict_wp([_play(7.0, 60.0), _play(7.0, 600.0)])
    assert p_clock[0] > p_clock[1]


def test_draft_edge_pick_capital_monotonicity(draft_sample_df: pd.DataFrame) -> None:
    """Early first-round picks must project strictly higher AV and lower bust risk than Round 7."""
    top_pick = draft_sample_df[draft_sample_df["pick"] <= 5].head(10)
    late_pick = draft_sample_df[draft_sample_df["pick"] >= 220].head(10)
    p_top = draft_model.predict_draft_value(top_pick)
    p_late = draft_model.predict_draft_value(late_pick)
    assert p_top["pred_wav_per_yr"].mean() > p_late["pred_wav_per_yr"].mean()
    assert p_top["prob_bust"].mean() < p_late["prob_bust"].mean()


def test_simulator_elo_and_draw_covariance_monotonicity() -> None:
    """Higher Elo diff must raise home win prob; higher lambda_shared must raise draw prob."""
    sim = simulator.MatchSimulator(n_simulations=30_000, seed=42)
    strong = sim.simulate_from_elo(1750.0, 1500.0, lambda_shared=0.20, is_neutral=True)
    weak = sim.simulate_from_elo(1500.0, 1750.0, lambda_shared=0.20, is_neutral=True)
    assert strong.prob_home > weak.prob_home

    sim_indep = simulator.MatchSimulator(n_simulations=30_000, seed=42)
    sim_cov = simulator.MatchSimulator(n_simulations=30_000, seed=42)
    r_indep = sim_indep.simulate_bivariate_poisson(1.25, 1.25, lambda_shared=0.0)
    r_cov = sim_cov.simulate_bivariate_poisson(1.25, 1.25, lambda_shared=0.35)
    assert r_cov.prob_draw > r_indep.prob_draw


# ---------------------------------------------------------------------------
# 4. Defensive Validation Against Missing Columns & Corrupt Inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "suite_name,drop_col",
    [
        ("xg", "distance_to_goal"),
        ("wp", "yardline_100"),
        ("draft", "pick"),
    ],
)
def test_defensive_missing_column_rejected(
    suite_name: str,
    drop_col: str,
    xg_sample_df: pd.DataFrame,
    wp_sample_df: pd.DataFrame,
    draft_sample_df: pd.DataFrame,
) -> None:
    """Inference pipelines must explicitly raise ValueError/KeyError when required columns vanish."""
    with pytest.raises((ValueError, KeyError)):
        if suite_name == "xg":
            xg_inference.predict_xg(xg_sample_df.head(5).drop(columns=[drop_col]))
        elif suite_name == "wp":
            wp_inference.predict_wp(wp_sample_df.head(5).drop(columns=[drop_col]))
        else:
            draft_model.predict_draft_value(draft_sample_df.head(5).drop(columns=[drop_col]))


def test_defensive_empty_and_out_of_range_inputs_rejected(
    xg_sample_df: pd.DataFrame,
    wp_sample_df: pd.DataFrame,
) -> None:
    """Empty inputs and physically impossible NFL states must be rejected cleanly."""
    with pytest.raises(ValueError):
        xg_inference.predict_xg(xg_sample_df.iloc[:0])
    with pytest.raises(ValueError):
        wp_inference.predict_wp(wp_sample_df.iloc[:0])

    bad_wp = wp_sample_df.head(1).copy()
    bad_wp["yardline_100"] = 125.0
    with pytest.raises(ValueError):
        wp_inference.predict_wp(bad_wp)

    with pytest.raises(ValueError):
        simulator.MatchSimulator(n_simulations=100, seed=42).simulate_bivariate_poisson(-1.0, 1.2)


# ---------------------------------------------------------------------------
# 5. Calibration & Performance Regression Quality Gates (CI/CD Release Guards)
# ---------------------------------------------------------------------------


def _binary_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute equal-width Expected Calibration Error for binary probability suites."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bids = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        m = bids == b
        if np.any(m):
            ece += (m.sum() / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


@pytest.fixture(scope="module")
def elo_2024_oos_df() -> pd.DataFrame:
    """Load strictly unseen 2024 international tournament fixtures (AFCON23+Euro24+Copa24, n=135)."""
    df = pd.read_parquet(DATA_DIR / "features" / "football" / "elo_ratings_prematch.parquet")
    sub = df[df["cycle_year"] >= 2023].copy().reset_index(drop=True)
    sub["target"] = np.where(
        sub["home_score"] > sub["away_score"],
        0,
        np.where(sub["home_score"] == sub["away_score"], 1, 2),
    ).astype(np.int64)
    return sub


def test_quality_gate_xg_calibration_and_brier(xg_sample_df: pd.DataFrame) -> None:
    """Football xG must strictly beat constant base-rate dummy Brier and hold tight ECE."""
    y = xg_sample_df["is_goal"].astype(int).to_numpy()
    p = xg_inference.predict_xg(xg_sample_df)
    dummy_brier = float(brier_score_loss(y, np.full_like(p, y.mean(), dtype=np.float64)))
    brier = float(brier_score_loss(y, p))
    ll = float(log_loss(y, np.clip(p, 1e-6, 1.0 - 1e-6)))
    auc = float(roc_auc_score(y, p))
    ece = _binary_ece(y, p, n_bins=10)

    assert brier < dummy_brier, f"xG Brier ({brier:.4f}) failed to beat dummy ({dummy_brier:.4f})"
    assert brier <= 0.100, f"xG Brier regression: {brier:.4f} > 0.100"
    assert ll <= 0.330, f"xG Log-Loss regression: {ll:.4f} > 0.330"
    assert auc >= 0.800, f"xG ROC-AUC regression: {auc:.4f} < 0.800"
    assert ece <= 0.060, f"xG ECE regression: {ece:.4f} > 0.060"


def test_quality_gate_wp_calibration_and_scoring() -> None:
    """NFL Win Probability must satisfy Brier, Log-Loss, AUC, and ECE quality gates."""
    df = pd.read_parquet(DATA_DIR / "features" / "nfl" / "wp_features_2023.parquet").sample(
        n=2000, random_state=42
    )
    y = df["posteam_win"].to_numpy(dtype=np.int64)
    p = wp_inference.predict_wp(df)
    brier = float(brier_score_loss(y, p))
    ll = float(log_loss(y, np.clip(p, 1e-6, 1.0 - 1e-6)))
    auc = float(roc_auc_score(y, p))
    ece = _binary_ece(y, p, n_bins=10)

    assert brier <= 0.175, f"WP Brier regression: {brier:.4f} > 0.175"
    assert ll <= 0.520, f"WP Log-Loss regression: {ll:.4f} > 0.520"
    assert auc >= 0.830, f"WP ROC-AUC regression: {auc:.4f} < 0.830"
    assert ece <= 0.055, f"WP ECE regression: {ece:.4f} > 0.055"


def test_quality_gate_draft_edge_accuracy_and_calibration(draft_sample_df: pd.DataFrame) -> None:
    """DraftEdge must maintain AV RMSE, Starter Hit Brier/AUC, and ECE gates."""
    preds = draft_model.predict_draft_value(draft_sample_df)
    y_av = draft_sample_df["target_wav_per_yr"].to_numpy(dtype=np.float64)
    y_hit = (y_av >= 3.0).astype(np.int64)

    rmse = float(root_mean_squared_error(y_av, preds["pred_wav_per_yr"]))
    hit_brier = float(brier_score_loss(y_hit, preds["prob_quality_starter"]))
    hit_auc = float(roc_auc_score(y_hit, preds["prob_quality_starter"]))
    hit_ece = _binary_ece(y_hit, preds["prob_quality_starter"].to_numpy(), n_bins=10)

    assert rmse <= 1.90, f"DraftEdge RMSE regression: {rmse:.4f} > 1.90"
    assert hit_brier <= 0.160, f"DraftEdge Hit Brier regression: {hit_brier:.4f} > 0.160"
    assert hit_auc >= 0.790, f"DraftEdge Hit AUC regression: {hit_auc:.4f} < 0.790"
    assert hit_ece <= 0.040, f"DraftEdge Hit ECE regression: {hit_ece:.4f} > 0.040"


def test_quality_gate_vaep_scoring_and_calibration(
    vaep_bundle: tuple[vaep.SimplifiedVAEPModel, pd.DataFrame, pd.DataFrame],
) -> None:
    """VAEP P_scores and P_concedes must beat base-rate Brier and stay tightly calibrated."""
    model, spadl, feats = vaep_bundle
    labels = vaep.create_vaep_labels(spadl, k=model.k)
    p_s, p_c = model.predict_probabilities(feats)

    y_s = labels["scores"].to_numpy(dtype=np.int64)
    y_c = labels["concedes"].to_numpy(dtype=np.int64)
    brier_s = float(brier_score_loss(y_s, p_s))
    brier_c = float(brier_score_loss(y_c, p_c))
    ece_s = _binary_ece(y_s, p_s, n_bins=10)
    ece_c = _binary_ece(y_c, p_c, n_bins=10)

    assert brier_s <= 0.025, f"VAEP P_scores Brier regression: {brier_s:.4f} > 0.025"
    assert brier_c <= 0.015, f"VAEP P_concedes Brier regression: {brier_c:.4f} > 0.015"
    assert ece_s <= 0.015, f"VAEP P_scores ECE regression: {ece_s:.4f} > 0.015"
    assert ece_c <= 0.010, f"VAEP P_concedes ECE regression: {ece_c:.4f} > 0.010"


def test_quality_gate_elo_2024_oos_rps_and_logloss(elo_2024_oos_df: pd.DataFrame) -> None:
    """Dynamic Elo must strictly outperform Uniform 1/3 null on 135 unseen 2024 matches."""
    y = elo_2024_oos_df["target"].to_numpy()
    probs = elo_2024_oos_df[["elo_prob_1", "elo_prob_x", "elo_prob_2"]].to_numpy(dtype=np.float64)
    metrics = match_forecaster.evaluate_1x2_predictions(y, probs, "elo_2024")

    assert metrics["rps"] <= 0.218, f"Elo 2024 RPS regression: {metrics['rps']:.4f} > 0.218"
    assert metrics["log_loss"] <= 1.095, (
        f"Elo 2024 Log-Loss regression: {metrics['log_loss']:.4f} > 1.095"
    )


def test_quality_gate_simulator_2024_oos_rps_and_logloss(elo_2024_oos_df: pd.DataFrame) -> None:
    """Bivariate Poisson Monte Carlo must beat Uniform 1/3 and stay under tight 2024 RPS/LL gates."""
    y = elo_2024_oos_df["target"].to_numpy()
    sim = simulator.MatchSimulator(n_simulations=20_000, seed=42)
    mc_df = sim.simulate_elo_batch(
        elo_2024_oos_df["elo_diff_pre"].to_numpy(dtype=np.float64), lambda_shared=0.20
    )
    probs = mc_df[["prob_home", "prob_draw", "prob_away"]].to_numpy(dtype=np.float64)
    metrics = match_forecaster.evaluate_1x2_predictions(y, probs, "mc_2024")

    assert metrics["rps"] <= 0.218, f"Monte Carlo 2024 RPS regression: {metrics['rps']:.4f} > 0.218"
    assert metrics["log_loss"] <= 1.088, (
        f"Monte Carlo 2024 Log-Loss regression: {metrics['log_loss']:.4f} > 1.088"
    )


def test_quality_gate_match_forecaster_rps_and_logloss(
    match_forecaster_bundle: tuple[match_forecaster.MatchForecaster, pd.DataFrame],
) -> None:
    """MatchOracle Forecaster must satisfy strict RPS, Log-Loss, and Brier regression gates."""
    model, df = match_forecaster_bundle
    probs = model.predict_proba(df)
    metrics = match_forecaster.evaluate_1x2_predictions(
        df["target"].to_numpy(), probs, "match_forecaster"
    )

    assert metrics["rps"] <= 0.220, f"MatchForecaster RPS regression: {metrics['rps']:.4f} > 0.220"
    assert metrics["log_loss"] <= 1.050, (
        f"MatchForecaster Log-Loss regression: {metrics['log_loss']:.4f} > 1.050"
    )
    assert metrics["brier"] <= 0.620, (
        f"MatchForecaster Brier regression: {metrics['brier']:.4f} > 0.620"
    )


# ---------------------------------------------------------------------------
# 5. Package-Level Interface Consistency & Similarity Engine Contracts (Day 62)
# ---------------------------------------------------------------------------


def test_models_package_lazy_exports_and_default_loaders() -> None:
    """Top-level ``src.models`` exports and default-path loaders must stay consistent."""
    import src.models as models_pkg

    expected_exports = (
        "DynamicEloRating",
        "MatchForecaster",
        "MatchSimulator",
        "PlayerSimilarityEngine",
        "SimplifiedVAEPModel",
        "SimulationResult",
        "predict_draft_value",
        "predict_wp",
        "predict_xg",
    )
    for name in expected_exports:
        assert hasattr(models_pkg, name), f"Missing public export in src.models: {name}"

    assert isinstance(vaep.SimplifiedVAEPModel.load(), vaep.SimplifiedVAEPModel)
    assert isinstance(match_forecaster.MatchForecaster.load(), match_forecaster.MatchForecaster)
    assert vaep.DEFAULT_MODEL_PATH.exists()
    assert match_forecaster.DEFAULT_MODEL_PATH.exists()


def test_player_similarity_engine_contract_and_defensive_checks() -> None:
    """PlayerSimilarityEngine must enforce input validation and bounded similarity scores."""
    from src.models import PlayerSimilarityEngine, player_similarity

    synthetic_df = pd.DataFrame(
        {
            "player_id": [1, 2, 3],
            "player_name": ["Luka Modric", "Toni Kroos", "Pedri Gonzalez"],
            "team_name": ["Croatia", "Germany", "Spain"],
            "primary_position": ["CM", "CM", "CM"],
            "position_group": ["Midfielder", "Midfielder", "Midfielder"],
            "total_minutes_played": [540.0, 480.0, 390.0],
            "passes_completed_p90": [65.0, 72.0, 62.0],
            "progressive_passes_p90": [8.1, 8.8, 7.5],
            "key_passes_p90": [1.8, 2.0, 1.9],
            "shots_p90": [1.2, 1.1, 0.9],
            "xg_p90": [0.10, 0.08, 0.11],
            "dribbles_completed_p90": [1.6, 0.9, 2.1],
            "ball_recoveries_p90": [6.5, 5.8, 6.2],
            "interceptions_p90": [1.3, 1.1, 1.0],
            "pressures_p90": [15.0, 12.5, 16.2],
        }
    )

    engine = PlayerSimilarityEngine(scaler_type="standard").fit(synthetic_df)
    sim_df = engine.find_similar("Modric", top_n=2, same_position=True, min_minutes=200.0)
    assert len(sim_df) == 2
    assert np.isfinite(sim_df["similarity_score"].to_numpy()).all()
    assert (sim_df["similarity_score"] >= -100.0).all() and (
        sim_df["similarity_score"] <= 100.0
    ).all()

    with pytest.raises(ValueError, match="Unsupported scaler_type"):
        PlayerSimilarityEngine(scaler_type="invalid")
    with pytest.raises(ValueError, match="empty"):
        PlayerSimilarityEngine().fit(synthetic_df.iloc[0:0])
    with pytest.raises(ValueError, match="top_n"):
        engine.find_similar("Modric", top_n=0)
    with pytest.raises(ValueError, match="Unsupported distance_metric"):
        engine.find_similar("Modric", distance_metric="manhattan")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported metric_profile"):
        engine.find_similar("Modric", metric_profile="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Age metadata"):
        engine.find_similar("Modric", max_age=23)

    # v2 contract on enriched production Parquet (VAEP/90, xG Buildup/90, real age)
    prod_engine = PlayerSimilarityEngine(
        scaler_type="robust", data_path=player_similarity.DEFAULT_DATA_PATH
    )
    u25_df = prod_engine.find_similar(
        "Modri",
        top_n=4,
        same_position=True,
        max_age=25,
        metric_profile="progression",
        distance_metric="euclidean",
    )
    assert len(u25_df) == 4
    assert (u25_df["age"] <= 25).all()
    assert (u25_df["similarity_score"] >= 0.0).all() and (u25_df["similarity_score"] <= 100.0).all()
    assert all(len(traits) == 3 for traits in u25_df["top_matching_traits"])
