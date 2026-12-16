"""Integration tests for modular FastAPI routers: DraftEdge, Simulation, and Scouting."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.app.main import create_app


@pytest.fixture(scope="module")
def api_client() -> TestClient:
    """Provide a module-scoped TestClient with all five suites preloaded in lifespan."""
    with TestClient(create_app()) as client:
        yield client


def test_draft_router_batch_monotonicity_and_opt_in_shap(api_client: TestClient) -> None:
    """POST /predict/draft must enforce pick capital monotonicity and optional SHAP drivers."""
    payload = {
        "include_shap": False,
        "prospects": [
            {
                "pick": 3,
                "pos_group": "QB",
                "age_at_draft": 21.0,
                "conference_group": "SEC",
                "school_tier": "NFL Factory",
                "is_power5": 1,
            },
            {
                "pick": 195,
                "pos_group": "QB",
                "age_at_draft": 23.5,
                "conference_group": "G5 / FCS / Other",
                "school_tier": "Developmental / Small",
                "is_power5": 0,
            },
        ],
    }
    resp = api_client.post("/predict/draft", json=payload)
    assert resp.status_code == 200
    preds = resp.json()["predictions"]
    assert len(preds) == 2
    assert preds[0]["pred_wav_per_yr"] > preds[1]["pred_wav_per_yr"]
    assert preds[0]["top_drivers"] is None
    assert sum(preds[0]["risk_tiers"].values()) == pytest.approx(1.0, abs=1e-3)

    # Opt-in SHAP populates top_drivers cleanly
    shap_resp = api_client.post(
        "/api/v1/predict/draft",
        json={"include_shap": True, "prospects": [payload["prospects"][0]]},
    )
    assert shap_resp.status_code == 200
    drivers = shap_resp.json()["predictions"][0]["top_drivers"]
    assert isinstance(drivers, dict) and len(drivers) > 0

    # Out-of-range pick rejected with uniform 422 envelope
    bad = api_client.post("/predict/draft", json={"prospects": [{"pick": 450, "pos_group": "WR"}]})
    assert bad.status_code == 422
    assert bad.json()["error_code"] == "VALIDATION_ERROR"


def test_simulation_router_elo_and_goal_rate_modes(api_client: TestClient) -> None:
    """POST /simulate/match must support Liga MX Elo and Premier League goal-rate modes."""
    liga_mx_payload = {
        "home_team": "Club America",
        "away_team": "Monterrey",
        "league": "liga_mx",
        "home_elo": 1690.0,
        "away_elo": 1620.0,
        "is_neutral": False,
        "lambda_shared": 0.20,
        "n_simulations": 10_000,
        "seed": 42,
    }
    r1 = api_client.post("/simulate/match", json=liga_mx_payload)
    r2 = api_client.post("/api/v1/simulate/match", json=liga_mx_payload)
    assert r1.status_code == 200 and r2.status_code == 200
    b1, b2 = r1.json(), r2.json()
    assert b1["prob_home"] == b2["prob_home"]
    assert b1["prob_home"] + b1["prob_draw"] + b1["prob_away"] == pytest.approx(1.0, abs=1e-3)
    assert len(b1["top_scorelines"]) == 5
    probs_top = [s["probability"] for s in b1["top_scorelines"]]
    assert probs_top == sorted(probs_top, reverse=True)

    # Direct goal-rate mode (Premier League)
    epl_resp = api_client.post(
        "/simulate/match",
        json={
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "league": "premier_league",
            "mu_home": 1.85,
            "mu_away": 1.15,
            "lambda_shared": 0.20,
            "n_simulations": 5_000,
            "seed": 7,
        },
    )
    assert epl_resp.status_code == 200
    assert epl_resp.json()["prob_home"] > epl_resp.json()["prob_away"]

    # Same team vs itself rejected with 422
    bad_sim = api_client.post(
        "/simulate/match",
        json={"home_team": "Tigres", "away_team": "tigres", "home_elo": 1650, "away_elo": 1650},
    )
    assert bad_sim.status_code == 422


def test_scouting_router_similarity_robust_scaler_and_404(api_client: TestClient) -> None:
    """POST /scout/similar must return ranked replacements and 404 on unknown players."""
    resp = api_client.post(
        "/scout/similar",
        json={
            "player_name": "Modri",
            "top_n": 5,
            "same_position": True,
            "min_minutes": 200.0,
            "scaler_type": "standard",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["matches"]) == 5
    scores = [m["similarity_score"] for m in body["matches"]]
    assert scores == sorted(scores, reverse=True)
    assert all(len(m["top_matching_traits"]) == 3 for m in body["matches"])

    # Robust scaler via canonical v1 route
    robust_resp = api_client.post(
        "/api/v1/scouting/similar",
        json={"player_name": "Modri", "top_n": 3, "scaler_type": "robust"},
    )
    assert robust_resp.status_code == 200
    assert len(robust_resp.json()["matches"]) == 3

    # Unknown player returns clean 404 Not Found (never 500)
    missing = api_client.post(
        "/scout/similar",
        json={"player_name": "Nonexistent Player 999", "top_n": 5},
    )
    assert missing.status_code == 404
    assert missing.json()["error_code"] == "HTTP_404"
