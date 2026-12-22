"""Automated hardening and configuration audit tests for Docker packaging."""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = REPO_ROOT / "api" / "Dockerfile"
DOCKERIGNORE = REPO_ROOT / ".dockerignore"
COMPOSE_FILE = REPO_ROOT / "docker-compose.yml"
API_REQUIREMENTS = REPO_ROOT / "api" / "requirements.txt"


def test_docker_files_exist_and_are_non_empty() -> None:
    """Core containerization files must exist and be non-empty."""
    for path in (DOCKERFILE, DOCKERIGNORE, COMPOSE_FILE, API_REQUIREMENTS):
        assert path.exists(), f"Missing containerization file: {path}"
        assert path.stat().st_size > 0, f"Empty containerization file: {path}"


def test_dockerfile_multi_stage_non_root_and_healthcheck() -> None:
    """api/Dockerfile must enforce multi-stage build, layer caching, non-root user, and /health."""
    text = DOCKERFILE.read_text(encoding="utf-8")

    assert "FROM python:3.11-slim AS builder" in text
    assert "FROM python:3.11-slim AS runtime" in text
    assert "COPY --from=builder /opt/venv /opt/venv" in text
    assert text.index("COPY api/requirements.txt") < text.index(
        "COPY --chown=appuser:appgroup api/"
    )
    assert "libgomp1" in text and "rm -rf /var/lib/apt/lists/*" in text
    assert "USER appuser" in text
    assert "EXPOSE 8000" in text
    assert "HEALTHCHECK" in text and "/health" in text and "os.environ.get('PORT'" in text
    assert "curl" not in text
    assert "exec uvicorn" in text and "api.app.main:app" in text and "${PORT:-8000}" in text


def test_dockerignore_blocks_secrets_and_raw_data_while_whitelisting_scouting_parquet() -> None:
    """Build context must exclude secrets and raw data while retaining the scouting Parquet."""
    text = DOCKERIGNORE.read_text(encoding="utf-8")
    for required_rule in (
        ".git/",
        ".env",
        "*.key",
        "notebooks/",
        "mlruns/",
        "mlflow.db",
        "data/",
        "!data/processed/football/player_per90_metrics.parquet",
    ):
        assert required_rule in text, f"Missing .dockerignore rule: {required_rule}"


def test_docker_compose_valid_yaml_read_only_volumes_and_security_hardening() -> None:
    """docker-compose.yml must parse cleanly with read-only mounts, limits, and healthcheck."""
    cfg = yaml.safe_load(COMPOSE_FILE.read_text(encoding="utf-8"))
    assert "services" in cfg and "sports-api" in cfg["services"]

    svc = cfg["services"]["sports-api"]
    assert svc["build"]["context"] == "."
    assert svc["build"]["dockerfile"] == "api/Dockerfile"
    assert svc["build"]["target"] == "runtime"
    assert any(str(p).endswith(":8000") for p in svc["ports"])

    volumes = [str(v) for v in svc.get("volumes", [])]
    assert len(volumes) >= 2
    assert all(v.endswith(":ro") for v in volumes), f"All mounts must be read-only (:ro): {volumes}"

    assert "no-new-privileges:true" in svc.get("security_opt", [])
    assert "healthcheck" in svc
    hc_cmd = " ".join(svc["healthcheck"]["test"])
    assert "http://127.0.0.1:8000/health" in hc_cmd


def test_api_requirements_excludes_heavy_eda_and_dev_bloat() -> None:
    """Production API requirements must include serving libs and omit EDA/notebook bloat."""
    pkgs = {
        line.strip().split(">=")[0].split("==")[0].split("[")[0].lower()
        for line in API_REQUIREMENTS.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required in (
        "fastapi",
        "uvicorn",
        "pydantic",
        "xgboost",
        "lightgbm",
        "scikit-learn",
        "pyarrow",
    ):
        assert required in pkgs, f"Missing required inference package: {required}"
    for excluded in (
        "matplotlib",
        "seaborn",
        "plotly",
        "optuna",
        "ydata-profiling",
        "streamlit",
        "pytest",
    ):
        assert excluded not in pkgs, (
            f"Unexpected non-runtime package in api/requirements.txt: {excluded}"
        )
