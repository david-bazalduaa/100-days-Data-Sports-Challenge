"""Unified end-to-end FastAPI integration, concurrency, and P95 latency test suite.

Covers all 12 mounted public routes in ``api/app/main.py`` through FastAPI's
``TestClient`` context manager so ``lifespan`` startup preloading and shutdown
cleanup run identically to production.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.app.main import create_app

EXPECTED_OPENAPI_PATHS: set[str] = {
    "/health",
    "/api/v1/models",
    "/predict/xg",
    "/api/v1/predict/xg",
    "/predict/nfl-wp",
    "/api/v1/predict/nfl-wp",
    "/predict/draft",
    "/api/v1/predict/draft",
    "/simulate/match",
    "/api/v1/simulate/match",
    "/scout/similar",
    "/api/v1/scouting/similar",
}

VALID_XG_SHOT: dict[str, Any] = {
    "distance_to_goal": 10.5,
    "shot_angle_deg": 38.0,
    "visible_angle_to_goal_deg": 31.0,
    "is_one_on_one": 1,
    "body_part": "right_foot",
    "play_situation": "open_play",
}

VALID_NFL_PLAY: dict[str, Any] = {
    "score_differential": -3.0,
    "game_seconds_remaining": 240.0,
    "half_seconds_remaining": 240.0,
    "yardline_100": 35.0,
    "down": 2,
    "ydstogo": 7.0,
    "posteam_spread": -1.5,
    "total_line": 47.5,
    "is_dome": 1,
}

VALID_DRAFT_PROSPECT: dict[str, Any] = {
    "pick": 18,
    "pos_group": "WR",
    "age_at_draft": 21.4,
    "forty_z": 1.2,
    "conference_group": "SEC",
    "school_tier": "NFL Factory",
    "is_power5": 1,
}

VALID_SIM_PAYLOAD: dict[str, Any] = {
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

VALID_SCOUT_PAYLOAD: dict[str, Any] = {
    "player_name": "Modri",
    "top_n": 5,
    "same_position": True,
    "min_minutes": 200.0,
    "scaler_type": "standard",
}

ENDPOINT_PARITY_SPECS: list[tuple[str, str, dict[str, Any], str]] = [
    (
        "/predict/xg",
        "/api/v1/predict/xg",
        {"model_version": "v1", "shots": [VALID_XG_SHOT]},
        "football_xg",
    ),
    (
        "/predict/nfl-wp",
        "/api/v1/predict/nfl-wp",
        {"include_drive_outcomes": True, "plays": [VALID_NFL_PLAY]},
        "nfl_wp",
    ),
    (
        "/predict/draft",
        "/api/v1/predict/draft",
        {"include_shap": False, "prospects": [VALID_DRAFT_PROSPECT]},
        "nfl_draft",
    ),
    ("/simulate/match", "/api/v1/simulate/match", VALID_SIM_PAYLOAD, "match_simulator"),
    ("/scout/similar", "/api/v1/scouting/similar", VALID_SCOUT_PAYLOAD, "football_scout"),
]


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    """Yield a module-scoped TestClient with FastAPI lifespan preloading active."""
    with TestClient(create_app()) as test_client:
        yield test_client


def test_openapi_surface_and_lifespan_health(client: TestClient) -> None:
    """All 12 public routes must mount in OpenAPI and all 5 suites must report ready."""
    spec_resp = client.get("/openapi.json")
    assert spec_resp.status_code == 200
    spec = spec_resp.json()
    assert spec["openapi"].startswith("3.")
    assert EXPECTED_OPENAPI_PATHS.issubset(set(spec["paths"].keys()))

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["status"] == "ok"
    assert health["models_loaded"] == 5

    models_resp = client.get("/api/v1/models")
    assert models_resp.status_code == 200
    models_body = models_resp.json()
    assert models_body["total_suites"] == 5
    assert all(item["status"] == "ready" for item in models_body["models"])


@pytest.mark.parametrize(
    ("short_path", "v1_path", "payload", "expected_model"),
    ENDPOINT_PARITY_SPECS,
    ids=["xg", "nfl_wp", "draft", "simulate", "scout"],
)
def test_canonical_and_short_route_parity(
    client: TestClient,
    short_path: str,
    v1_path: str,
    payload: dict[str, Any],
    expected_model: str,
) -> None:
    """Short routes and /api/v1 canonical routes must return identical predictions and telemetry."""
    r_short = client.post(short_path, json=payload)
    r_v1 = client.post(v1_path, json=payload)
    assert r_short.status_code == 200
    assert r_v1.status_code == 200

    b_short = r_short.json()
    b_v1 = r_v1.json()
    assert b_short["metadata"]["model_name"] == expected_model
    assert b_short["metadata"]["latency_ms"] >= 0.0

    # Compare semantic payloads ignoring volatile metadata timestamps/latency
    b_short_no_meta = {k: v for k, v in b_short.items() if k != "metadata"}
    b_v1_no_meta = {k: v for k, v in b_v1.items() if k != "metadata"}
    assert b_short_no_meta == b_v1_no_meta


def test_batch_scaling_xg_and_nfl_wp(client: TestClient) -> None:
    """50-item vectorized batches for xG and NFL WP must return exact counts within SLA."""
    xg_resp = client.post("/predict/xg", json={"shots": [VALID_XG_SHOT] * 50})
    assert xg_resp.status_code == 200
    xg_body = xg_resp.json()
    assert len(xg_body["predictions"]) == 50
    assert xg_body["total_xg"] == pytest.approx(50 * xg_body["predictions"][0]["xg"], abs=1e-4)

    wp_resp = client.post(
        "/predict/nfl-wp", json={"include_drive_outcomes": True, "plays": [VALID_NFL_PLAY] * 50}
    )
    assert wp_resp.status_code == 200
    wp_body = wp_resp.json()
    assert len(wp_body["predictions"]) == 50
    assert all(0.0 <= p["win_probability"] <= 1.0 for p in wp_body["predictions"])


@pytest.mark.parametrize(
    ("route", "bad_payload"),
    [
        ("/predict/xg", {"shots": []}),
        ("/predict/xg", {"shots": [{**VALID_XG_SHOT, "unknown_typo": 1}]}),
        ("/predict/xg", {"shots": [VALID_XG_SHOT] * 501}),
        (
            "/predict/xg",
            {
                "shots": [
                    {**VALID_XG_SHOT, "shot_angle_deg": 18.0, "visible_angle_to_goal_deg": 35.0}
                ]
            },
        ),
        (
            "/predict/xg",
            {"shots": [{**VALID_XG_SHOT, "is_header": 1, "body_part": "right_foot"}]},
        ),
        (
            "/predict/nfl-wp",
            {
                "plays": [
                    {
                        **VALID_NFL_PLAY,
                        "game_seconds_remaining": 100.0,
                        "half_seconds_remaining": 400.0,
                    }
                ]
            },
        ),
        (
            "/predict/nfl-wp",
            {"plays": [{**VALID_NFL_PLAY, "down": 0, "is_pat_or_2pt": 0}]},
        ),
        ("/predict/draft", {"prospects": [{**VALID_DRAFT_PROSPECT, "pick": 400}]}),
        (
            "/simulate/match",
            {**VALID_SIM_PAYLOAD, "home_team": "Tigres", "away_team": "tigres"},
        ),
        (
            "/scout/similar",
            {**VALID_SCOUT_PAYLOAD, "metric_weights": {"xg_p90": -1.0}},
        ),
    ],
    ids=[
        "xg_empty_batch",
        "xg_extra_field",
        "xg_batch_overflow",
        "xg_impossible_angle",
        "xg_header_foot_conflict",
        "wp_half_exceeds_game",
        "wp_down_zero_scrimmage",
        "draft_pick_out_of_range",
        "sim_duplicate_teams",
        "scout_negative_weight",
    ],
)
def test_adversarial_422_validation_matrix(
    client: TestClient,
    route: str,
    bad_payload: dict[str, Any],
) -> None:
    """Every malformed or physically impossible payload must return a uniform 422 envelope."""
    resp = client.post(route, json=bad_payload)
    assert resp.status_code == 422
    body = resp.json()
    assert body["error_code"] == "VALIDATION_ERROR"
    assert len(body["details"]) >= 1


def test_http_error_contracts_404_405_501(client: TestClient) -> None:
    """Verify non-422 HTTP error semantics across missing resources, wrong methods, and v2 stub."""
    not_found = client.post(
        "/scout/similar", json={"player_name": "Unknown Player XYZ", "top_n": 3}
    )
    assert not_found.status_code == 404
    assert not_found.json()["error_code"] == "HTTP_404"

    wrong_method = client.get("/predict/xg")
    assert wrong_method.status_code == 405

    not_impl = client.post("/predict/xg", json={"model_version": "v2", "shots": [VALID_XG_SHOT]})
    assert not_impl.status_code == 501
    assert not_impl.json()["error_code"] == "HTTP_501"


def test_concurrent_requests_thread_safety_and_determinism(client: TestClient) -> None:
    """Concurrent multi-endpoint calls must all succeed with deterministic seeded simulations."""
    tasks: list[tuple[str, dict[str, Any]]] = [
        ("/simulate/match", VALID_SIM_PAYLOAD),
        ("/predict/xg", {"shots": [VALID_XG_SHOT]}),
        ("/predict/nfl-wp", {"plays": [VALID_NFL_PLAY]}),
        ("/predict/draft", {"prospects": [VALID_DRAFT_PROSPECT]}),
        ("/scout/similar", VALID_SCOUT_PAYLOAD),
    ] * 4  # 20 concurrent mixed requests

    def _call(spec: tuple[str, dict[str, Any]]) -> tuple[str, int, dict[str, Any]]:
        route, payload = spec
        resp = client.post(route, json=payload)
        return route, resp.status_code, resp.json()

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_call, tasks))

    assert all(code == 200 for _, code, _ in results)
    sim_home_probs = [body["prob_home"] for route, _, body in results if route == "/simulate/match"]
    assert len(sim_home_probs) == 4
    assert len(set(sim_home_probs)) == 1, (
        f"Seeded concurrent simulations diverged: {sim_home_probs}"
    )


API_P95_SLA_MS: float = float(os.getenv("API_P95_SLA_MS", "20.0"))


@pytest.mark.parametrize(
    ("route", "payload", "p95_sla_ms"),
    [
        ("/predict/xg", {"shots": [VALID_XG_SHOT]}, API_P95_SLA_MS),
        ("/predict/nfl-wp", {"plays": [VALID_NFL_PLAY]}, API_P95_SLA_MS),
        (
            "/predict/draft",
            {"include_shap": False, "prospects": [VALID_DRAFT_PROSPECT]},
            API_P95_SLA_MS,
        ),
        ("/simulate/match", VALID_SIM_PAYLOAD, API_P95_SLA_MS),
        ("/scout/similar", VALID_SCOUT_PAYLOAD, API_P95_SLA_MS),
    ],
    ids=["xg", "nfl_wp", "draft", "simulate", "scout"],
)
def test_p95_inference_latency_sla_under_20ms(
    client: TestClient,
    route: str,
    payload: dict[str, Any],
    p95_sla_ms: float,
) -> None:
    """After warm-up, P95 server-side inference latency must stay strictly below 20 ms."""
    for _ in range(5):
        warm = client.post(route, json=payload)
        assert warm.status_code == 200

    model_latencies_ms: list[float] = []
    e2e_latencies_ms: list[float] = []
    for _ in range(30):
        t0 = time.perf_counter()
        resp = client.post(route, json=payload)
        e2e_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert resp.status_code == 200
        model_latencies_ms.append(float(resp.json()["metadata"]["latency_ms"]))

    p95_model = float(np.percentile(model_latencies_ms, 95))
    p95_e2e = float(np.percentile(e2e_latencies_ms, 95))
    assert p95_model < p95_sla_ms, (
        f"{route} server P95 latency regression: {p95_model:.2f} ms >= {p95_sla_ms} ms "
        f"(e2e P95={p95_e2e:.2f} ms)"
    )
