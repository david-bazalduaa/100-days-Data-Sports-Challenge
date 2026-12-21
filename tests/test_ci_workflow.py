"""Automated schema and hardening verification for ``.github/workflows/ci.yml``."""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"


def _load_ci_yaml() -> dict:
    """Parse .github/workflows/ci.yml cleanly via PyYAML."""
    assert CI_WORKFLOW.exists(), f"Missing CI workflow file: {CI_WORKFLOW}"
    data = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_ci_workflow_triggers_permissions_and_concurrency() -> None:
    """CI workflow must trigger on push/PR, use read-only permissions, and cancel stale runs."""
    wf = _load_ci_yaml()
    # PyYAML 1.1 parses bare `on` as boolean True unless quoted
    triggers = wf.get("on", wf.get(True))
    assert isinstance(triggers, dict)
    assert "push" in triggers and "pull_request" in triggers and "workflow_dispatch" in triggers

    assert wf.get("permissions") == {"contents": "read"}
    assert wf.get("concurrency", {}).get("cancel-in-progress") is True


def test_ci_workflow_job_dag_and_fail_fast_dependencies() -> None:
    """Jobs must follow the fail-fast DAG: lint -> test -> docker-build."""
    wf = _load_ci_yaml()
    jobs = wf["jobs"]
    assert {"lint", "test", "docker-build"}.issubset(set(jobs.keys()))
    assert jobs["test"]["needs"] == ["lint"]
    assert jobs["docker-build"]["needs"] == ["lint", "test"]


def test_ci_workflow_caching_and_live_container_smoke_test() -> None:
    """Test job must cache pip dependencies and docker-build must use Buildx GHA cache + /health."""
    raw = CI_WORKFLOW.read_text(encoding="utf-8")
    wf = _load_ci_yaml()

    test_steps = wf["jobs"]["test"]["steps"]
    setup_py = next(
        s for s in test_steps if str(s.get("uses", "")).startswith("actions/setup-python@")
    )
    assert setup_py["with"]["python-version"] == "3.11"
    assert setup_py["with"]["cache"] == "pip"

    docker_steps = wf["jobs"]["docker-build"]["steps"]
    build_step = next(
        s for s in docker_steps if str(s.get("uses", "")).startswith("docker/build-push-action@")
    )
    assert build_step["with"]["file"] == "api/Dockerfile"
    assert build_step["with"]["cache-from"] == "type=gha"
    assert build_step["with"]["cache-to"] == "type=gha,mode=max"
    assert build_step["with"]["load"] is True
    assert build_step["with"]["push"] is False

    assert "http://127.0.0.1:8000/health" in raw
    assert "http://127.0.0.1:8000/predict/xg" in raw
    assert "\u2014" not in raw
