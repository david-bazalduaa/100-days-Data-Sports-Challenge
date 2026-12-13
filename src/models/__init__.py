"""Model training, calibration, simulation, and inference suite for sports analytics.

Exposes the core Phase 2/3 model classes and inference helpers lazily (PEP 562)
so lightweight sub-modules such as ``elo`` or ``simulator`` can be imported
without eagerly pulling in heavy gradient-boosting or plotting runtimes.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "DynamicEloRating",
    "MatchForecaster",
    "MatchSimulator",
    "PlayerSimilarityEngine",
    "SimplifiedVAEPModel",
    "SimulationResult",
    "draft_model",
    "elo",
    "match_forecaster",
    "player_similarity",
    "predict_draft_value",
    "predict_wp",
    "predict_xg",
    "simulator",
    "vaep",
    "wp_inference",
    "xg_inference",
]

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "draft_model",
        "elo",
        "match_forecaster",
        "player_similarity",
        "simulator",
        "vaep",
        "wp_inference",
        "xg_inference",
    }
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DynamicEloRating": ("src.models.elo", "DynamicEloRating"),
    "MatchForecaster": ("src.models.match_forecaster", "MatchForecaster"),
    "MatchSimulator": ("src.models.simulator", "MatchSimulator"),
    "PlayerSimilarityEngine": ("src.models.player_similarity", "PlayerSimilarityEngine"),
    "SimplifiedVAEPModel": ("src.models.vaep", "SimplifiedVAEPModel"),
    "SimulationResult": ("src.models.simulator", "SimulationResult"),
    "predict_draft_value": ("src.models.draft_model", "predict_draft_value"),
    "predict_wp": ("src.models.wp_inference", "predict_wp"),
    "predict_xg": ("src.models.xg_inference", "predict_xg"),
}


def __getattr__(name: str) -> Any:
    """Resolve package-level model exports lazily on first attribute access."""
    if name in _LAZY_SUBMODULES:
        return import_module(f"src.models.{name}")
    if name in _LAZY_EXPORTS:
        module_path, attr_name = _LAZY_EXPORTS[name]
        return getattr(import_module(module_path), attr_name)
    raise AttributeError(f"module 'src.models' has no attribute {name!r}")
