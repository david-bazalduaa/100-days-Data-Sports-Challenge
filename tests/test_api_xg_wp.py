"""Integration tests for FastAPI endpoints /health, /predict/xg, and /predict/nfl-wp."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.app.main import create_app


@pytest.fixture(scope="module")
def api_client() -> TestClient:
    """Provide a module-scoped TestClient with FastAPI lifespan preloading active."""
    with TestClient(create_app()) as client:
        yield client


def test_health_and_models_endpoints(api_client: TestClient) -> None:
    """GET /, GET /health, CORS headers, and GET /api/v1/models must report ready artifacts."""
    root = api_client.get("/", headers={"Origin": "https://david-bazalduaa.github.io"})
    assert root.status_code == 200
    r_body = root.json()
    assert r_body["status"] == "ok"
    assert r_body["models_loaded"] == 5
    assert r_body["docs_url"] == "/docs"
    assert root.headers.get("access-control-allow-origin") == "*"

    health = api_client.get("/health")
    assert health.status_code == 200
    h_body = health.json()
    assert h_body["status"] == "ok"
    assert h_body["models_loaded"] == 5

    models = api_client.get("/api/v1/models")
    assert models.status_code == 200
    m_body = models.json()
    assert m_body["total_suites"] == 5
    assert {"football_xg", "nfl_wp", "nfl_draft", "match_simulator", "football_scout"} == {
        item["suite"] for item in m_body["models"]
    }
    assert all(item["status"] == "ready" for item in m_body["models"])


def test_predict_xg_happy_path_monotonicity_and_guards(api_client: TestClient) -> None:
    """POST /predict/xg must preserve shot monotonicity and enforce 501/422 guards."""
    payload = {
        "model_version": "v1",
        "shots": [
            {
                "distance_to_goal": 7.0,
                "shot_angle_deg": 50.0,
                "visible_angle_to_goal_deg": 45.0,
                "is_one_on_one": 1,
                "body_part": "right_foot",
                "play_situation": "open_play",
            },
            {
                "distance_to_goal": 27.0,
                "shot_angle_deg": 12.0,
                "visible_angle_to_goal_deg": 8.0,
                "under_pressure": 1,
                "body_part": "left_foot",
                "play_situation": "open_play",
            },
        ],
    }
    resp = api_client.post("/predict/xg", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["predictions"]) == 2
    assert body["predictions"][0]["xg"] > body["predictions"][1]["xg"]
    assert body["metadata"]["latency_ms"] >= 0.0

    # Canonical v1 alias must match identically
    alias_resp = api_client.post("/api/v1/predict/xg", json=payload)
    assert alias_resp.status_code == 200
    assert alias_resp.json()["total_xg"] == pytest.approx(body["total_xg"], abs=1e-6)

    # Unimplemented v2 returns HTTP 501
    v2_resp = api_client.post("/predict/xg", json={**payload, "model_version": "v2"})
    assert v2_resp.status_code == 501
    assert v2_resp.json()["error_code"] == "HTTP_501"

    # Impossible shot angle returns uniform 422 envelope
    bad_resp = api_client.post(
        "/predict/xg",
        json={
            "shots": [
                {
                    "distance_to_goal": 10.0,
                    "shot_angle_deg": 18.0,
                    "visible_angle_to_goal_deg": 35.0,
                }
            ]
        },
    )
    assert bad_resp.status_code == 422
    assert bad_resp.json()["error_code"] == "VALIDATION_ERROR"


def test_predict_nfl_wp_batch_pat_null_and_monotonicity(api_client: TestClient) -> None:
    """POST /predict/nfl-wp must satisfy score monotonicity and return null drives on PAT plays."""
    payload = {
        "include_drive_outcomes": True,
        "plays": [
            {
                "score_differential": 14.0,
                "game_seconds_remaining": 180.0,
                "half_seconds_remaining": 180.0,
                "yardline_100": 45.0,
                "down": 1,
                "ydstogo": 10.0,
                "is_dome": 1,
            },
            {
                "score_differential": 0.0,
                "game_seconds_remaining": 180.0,
                "half_seconds_remaining": 180.0,
                "yardline_100": 45.0,
                "down": 1,
                "ydstogo": 10.0,
                "is_dome": 1,
            },
            {
                "score_differential": -14.0,
                "game_seconds_remaining": 180.0,
                "half_seconds_remaining": 180.0,
                "yardline_100": 45.0,
                "down": 1,
                "ydstogo": 10.0,
                "is_dome": 1,
            },
            {
                "score_differential": 0.0,
                "game_seconds_remaining": 600.0,
                "half_seconds_remaining": 600.0,
                "yardline_100": 15.0,
                "down": 0,
                "ydstogo": 0.0,
                "is_pat_or_2pt": 1,
                "is_dome": 1,
            },
        ],
    }
    resp = api_client.post("/predict/nfl-wp", json=payload)
    assert resp.status_code == 200
    preds = resp.json()["predictions"]
    assert len(preds) == 4
    assert preds[0]["win_probability"] > preds[1]["win_probability"] > preds[2]["win_probability"]

    # Live scrimmage plays include valid simplex drive_outcomes; PAT play returns None
    for idx in (0, 1, 2):
        drives = preds[idx]["drive_outcomes"]
        assert drives is not None
        assert sum(drives.values()) == pytest.approx(1.0, abs=1e-3)
    assert preds[3]["drive_outcomes"] is None

    # Disabling drive outcomes returns None across all plays
    no_drive_resp = api_client.post(
        "/api/v1/predict/nfl-wp", json={**payload, "include_drive_outcomes": False}
    )
    assert no_drive_resp.status_code == 200
    assert all(p["drive_outcomes"] is None for p in no_drive_resp.json()["predictions"])


def test_predict_nfl_wp_rejects_impossible_clock_and_degraded_503() -> None:
    """Invalid NFL clock must return 422, and unloaded artifacts must return 503."""
    application = create_app()
    with TestClient(application) as client:
        bad_clock = client.post(
            "/predict/nfl-wp",
            json={
                "plays": [
                    {
                        "score_differential": 0.0,
                        "game_seconds_remaining": 100.0,
                        "half_seconds_remaining": 500.0,
                        "yardline_100": 50.0,
                        "down": 1,
                        "ydstogo": 10.0,
                    }
                ]
            },
        )
        assert bad_clock.status_code == 422
        assert bad_clock.json()["error_code"] == "VALIDATION_ERROR"

        # Simulate degraded artifact state
        application.state.registry.wp_artifact = None
        degraded_health = client.get("/health")
        assert degraded_health.status_code == 200
        assert degraded_health.json()["status"] == "degraded"

        unavail = client.post(
            "/predict/nfl-wp",
            json={
                "plays": [
                    {
                        "score_differential": 0.0,
                        "game_seconds_remaining": 600.0,
                        "half_seconds_remaining": 600.0,
                        "yardline_100": 50.0,
                        "down": 1,
                        "ydstogo": 10.0,
                    }
                ]
            },
        )
        assert unavail.status_code == 503
        assert unavail.json()["error_code"] == "HTTP_503"
